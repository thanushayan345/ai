use crate::error::{MjBurnError, Result};
use crate::language_model::causal_language_model_loss;
use crate::tokenizer::{
    identity_from_artifact, LanguageModelTokenizer, TokenizerFingerprint, TokenizerIdentity,
};
use crate::training::{load_model, save_model};
use crate::transformer::{Transformer, TransformerConfig};
use burn::grad_clipping::GradientClippingConfig;
use burn::optim::{AdamConfig, GradientsParams, ModuleOptimizer};
use burn::prelude::*;
use mj_dataset::{
    Dataset, DatasetConfig, DatasetTokenizer, NextTokenBatch, TextDocument, TokenizerKind,
};
use mj_tokenizer::{LoadedTokenizer, SpecialTokens, TokenizerArtifact, TOKENIZER_ARTIFACT_FILE};
use std::path::{Path, PathBuf};
use tracing::{debug, info, warn};

/// Current checkpoint format. Version 2 records the tokenizer identity.
pub const LANGUAGE_MODEL_CHECKPOINT_VERSION: u32 = 2;
/// Legacy checkpoint format written by MiniJarvis Parts 5C and 6C.
///
/// Version 1 metadata has no tokenizer section and must be loaded through
/// [`LanguageModelTrainer::load_legacy_checkpoint`].
pub const LANGUAGE_MODEL_LEGACY_CHECKPOINT_VERSION: u32 = 1;
pub const LANGUAGE_MODEL_MODEL_FILE: &str = "model.bpk";
pub const LANGUAGE_MODEL_OPTIMIZER_FILE: &str = "optimizer.bpk";
pub const LANGUAGE_MODEL_METADATA_FILE: &str = "metadata.txt";
pub const LANGUAGE_MODEL_TOKENIZER_DIR: &str = "tokenizer";
pub const LANGUAGE_MODEL_TOKENIZER_ARTIFACT_FILE: &str = TOKENIZER_ARTIFACT_FILE;
const LANGUAGE_MODEL_CHECKPOINT_HEADER: &str = "minijarvis-lm-checkpoint";

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LanguageModelTrainerConfig {
    pub epochs: usize,
    pub learning_rate: f64,
    pub grad_clip_norm: Option<f64>,
    pub batch_size: usize,
}

impl LanguageModelTrainerConfig {
    pub fn new(epochs: usize, learning_rate: f64) -> Self {
        Self {
            epochs,
            learning_rate,
            grad_clip_norm: None,
            batch_size: 2,
        }
    }

    pub fn with_grad_clip_norm(mut self, max_norm: f64) -> Self {
        self.grad_clip_norm = Some(max_norm);
        self
    }

    pub fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size;
        self
    }

    pub fn validate(&self) -> Result<()> {
        if self.epochs == 0 {
            return Err(MjBurnError::InvalidConfig(
                "language-model training epochs must be greater than zero".into(),
            ));
        }
        if !self.learning_rate.is_finite() || self.learning_rate <= 0.0 {
            return Err(MjBurnError::InvalidConfig(
                "language-model learning rate must be finite and greater than zero".into(),
            ));
        }
        if let Some(max_norm) = self.grad_clip_norm {
            if !max_norm.is_finite() || max_norm <= 0.0 {
                return Err(MjBurnError::InvalidConfig(
                    "language-model gradient clipping norm must be finite and greater than zero"
                        .into(),
                ));
            }
        }
        if self.batch_size == 0 {
            return Err(MjBurnError::InvalidConfig(
                "language-model batch size must be greater than zero".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct LanguageModelTrainingReport {
    pub epochs: usize,
    pub steps: usize,
    pub train_tokens: usize,
    pub initial_loss: f64,
    pub final_loss: f64,
    pub initial_validation_loss: Option<f64>,
    pub final_validation_loss: Option<f64>,
    pub epoch_losses: Vec<f64>,
    pub validation_losses: Vec<f64>,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LanguageModelCheckpointInfo {
    pub steps: usize,
    pub model_bytes: u64,
    pub optimizer_bytes: u64,
    pub metadata_bytes: u64,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LanguageModelCheckpointMetadata {
    pub format_version: u32,
    pub steps: usize,
    pub config: LanguageModelTrainerConfig,
    pub model: TransformerConfig,
    /// `None` for legacy v1 checkpoints and for v2 checkpoints saved by a
    /// trainer that was never bound to a tokenizer. `None` is explicit: it is
    /// never interpreted as a tokenizer identity.
    pub tokenizer: Option<TokenizerIdentity>,
}

impl LanguageModelCheckpointMetadata {
    fn render(&self) -> String {
        let grad_clip_norm = self
            .config
            .grad_clip_norm
            .map(|value| value.to_string())
            .unwrap_or_else(|| "none".to_string());
        let mut metadata = format!(
            "{LANGUAGE_MODEL_CHECKPOINT_HEADER} {}\nsteps {}\nepochs {}\nlearning_rate {}\ngrad_clip_norm {}\nbatch_size {}\nmodel_vocab_size {}\nmodel_d_model {}\nmodel_n_layers {}\nmodel_n_heads {}\nmodel_d_ff {}\nmodel_max_seq_len {}\nmodel_dropout {}\n",
            self.format_version,
            self.steps,
            self.config.epochs,
            self.config.learning_rate,
            grad_clip_norm,
            self.config.batch_size,
            self.model.vocab_size,
            self.model.d_model,
            self.model.n_layers,
            self.model.n_heads,
            self.model.d_ff,
            self.model.max_seq_len,
            self.model.dropout,
        );
        match self.tokenizer {
            Some(tokenizer) => metadata.push_str(&format!(
                "tokenizer_kind {}\ntokenizer_vocab_size {}\ntokenizer_fingerprint {}\n",
                tokenizer.kind.as_str(),
                tokenizer.vocab_size,
                tokenizer.fingerprint,
            )),
            None => metadata.push_str("tokenizer_kind none\n"),
        }
        metadata
    }
}

struct PreparedBatch {
    input: Tensor<2, Int>,
    target: Tensor<2, Int>,
    token_count: usize,
}

/// Adapts the Burn-side tokenizer contract to the dataset-side contract.
struct DatasetTokenizerAdapter<'a> {
    tokenizer: &'a dyn LanguageModelTokenizer,
}

impl DatasetTokenizer for DatasetTokenizerAdapter<'_> {
    fn kind(&self) -> TokenizerKind {
        self.tokenizer.kind()
    }

    fn vocab_size(&self) -> usize {
        self.tokenizer.vocab_size()
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        self.tokenizer.encode(text)
    }

    fn special_tokens(&self) -> SpecialTokens {
        self.tokenizer.special_tokens()
    }

    fn add_bos(&self) -> bool {
        self.tokenizer.add_bos()
    }

    fn add_eos(&self) -> bool {
        self.tokenizer.add_eos()
    }
}

pub struct LanguageModelTrainer {
    model: Transformer,
    optimizer: ModuleOptimizer,
    config: LanguageModelTrainerConfig,
    steps: usize,
    tokenizer: Option<TokenizerIdentity>,
    tokenizer_artifact: Option<TokenizerArtifact>,
}

/// Builds a [`Dataset`] from documents using a [`LanguageModelTokenizer`].
///
/// This is the dataset-building half of
/// [`LanguageModelTrainer::fit_tokenized`], exposed for callers that need the
/// token ids (statistics, custom batching) before training.
pub fn build_tokenized_dataset(
    tokenizer: &dyn LanguageModelTokenizer,
    documents: &[TextDocument],
    config: &DatasetConfig,
) -> Result<Dataset> {
    let adapter = DatasetTokenizerAdapter { tokenizer };
    let dataset =
        Dataset::from_documents_with_tokenizer(documents.iter().cloned(), &adapter, config)?;
    let metadata = dataset.metadata();

    if metadata.tokenizer_kind != tokenizer.kind()
        || metadata.tokenizer_vocab_size != tokenizer.vocab_size()
    {
        return Err(MjBurnError::InvalidConfig(format!(
            "dataset tokenizer {} (vocabulary {}) does not match tokenizer {} (vocabulary {})",
            metadata.tokenizer_kind.as_str(),
            metadata.tokenizer_vocab_size,
            tokenizer.kind().as_str(),
            tokenizer.vocab_size()
        )));
    }
    if metadata.add_bos != tokenizer.add_bos() || metadata.add_eos != tokenizer.add_eos() {
        return Err(MjBurnError::InvalidConfig(
            "dataset boundary configuration does not match tokenizer configuration".into(),
        ));
    }

    Ok(dataset)
}

impl LanguageModelTrainer {
    pub fn new(model: Transformer, config: LanguageModelTrainerConfig) -> Result<Self> {
        config.validate()?;
        let devices = model.devices();
        if devices.is_empty() || devices.iter().any(|device| !device.is_autodiff()) {
            return Err(MjBurnError::InvalidConfig(
                "language-model parameters must be initialized on an autodiff device".into(),
            ));
        }

        let mut adam = AdamConfig::new();
        if let Some(max_norm) = config.grad_clip_norm {
            adam = adam.with_grad_clipping(Some(GradientClippingConfig::Norm(max_norm as f32)));
        }

        Ok(Self {
            model,
            optimizer: adam.init(),
            config,
            steps: 0,
            tokenizer: None,
            tokenizer_artifact: None,
        })
    }

    /// Binds a tokenizer to this trainer so checkpoints can record its identity.
    ///
    /// The tokenizer vocabulary must match the model vocabulary. Binding does
    /// not train or mutate the tokenizer.
    pub fn with_tokenizer(mut self, tokenizer: &dyn LanguageModelTokenizer) -> Result<Self> {
        self.bind_tokenizer(tokenizer)?;
        Ok(self)
    }

    /// Records the tokenizer identity used by this trainer, if one is bound.
    pub fn tokenizer_identity(&self) -> Option<TokenizerIdentity> {
        self.tokenizer
    }

    fn bind_tokenizer(&mut self, tokenizer: &dyn LanguageModelTokenizer) -> Result<()> {
        if tokenizer.vocab_size() != self.model.vocab_size() {
            return Err(MjBurnError::InvalidConfig(format!(
                "tokenizer vocabulary size {} does not match model vocabulary size {}",
                tokenizer.vocab_size(),
                self.model.vocab_size()
            )));
        }
        self.tokenizer = Some(TokenizerIdentity::of(tokenizer));
        self.tokenizer_artifact = tokenizer.to_artifact();
        Ok(())
    }

    pub fn config(&self) -> LanguageModelTrainerConfig {
        self.config
    }

    pub fn steps(&self) -> usize {
        self.steps
    }

    pub fn model(&self) -> &Transformer {
        &self.model
    }

    pub fn into_model(self) -> Transformer {
        self.model
    }

    pub fn evaluate_loss(&self, batches: &[NextTokenBatch]) -> Result<f64> {
        let prepared = self.prepare_batches(batches)?;
        self.evaluate_prepared(&prepared)
    }

    pub fn evaluate_dataset(&self, dataset: &Dataset) -> Result<Option<f64>> {
        let batches = dataset.validation_batches(self.config.batch_size)?;
        if batches.is_empty() {
            return Ok(None);
        }
        self.evaluate_loss(&batches).map(Some)
    }

    pub fn fit(&mut self, batches: &[NextTokenBatch]) -> Result<LanguageModelTrainingReport> {
        self.fit_with_validation(batches, &[])
    }

    pub fn fit_dataset(&mut self, dataset: &Dataset) -> Result<LanguageModelTrainingReport> {
        let train = dataset.train_batches(self.config.batch_size)?;
        let validation = dataset.validation_batches(self.config.batch_size)?;
        self.fit_with_validation(&train, &validation)
    }

    /// Builds a dataset with `tokenizer` and runs the normal training loop.
    ///
    /// Token ids come from the tokenizer's own `encode`, so its BOS/EOS
    /// configuration is preserved. The tokenizer vocabulary must match the
    /// model vocabulary; the bound identity is recorded for later checkpoints.
    pub fn fit_tokenized(
        &mut self,
        tokenizer: &dyn LanguageModelTokenizer,
        documents: &[TextDocument],
        dataset_config: &DatasetConfig,
    ) -> Result<LanguageModelTrainingReport> {
        let dataset = build_tokenized_dataset(tokenizer, documents, dataset_config)?;
        self.bind_tokenizer(tokenizer)?;
        self.fit_dataset(&dataset)
    }

    pub fn fit_with_validation(
        &mut self,
        train_batches: &[NextTokenBatch],
        validation_batches: &[NextTokenBatch],
    ) -> Result<LanguageModelTrainingReport> {
        if train_batches.is_empty() {
            return Err(MjBurnError::EmptyDataset);
        }

        let train = self.prepare_batches(train_batches)?;
        let validation = self.prepare_batches(validation_batches)?;
        let initial_loss = self.evaluate_prepared(&train)?;
        let initial_validation_loss = if validation.is_empty() {
            None
        } else {
            Some(self.evaluate_prepared(&validation)?)
        };

        let mut epoch_losses = Vec::with_capacity(self.config.epochs);
        let mut validation_losses = Vec::with_capacity(self.config.epochs);
        let mut train_tokens = 0;
        let mut steps = 0;

        for epoch in 0..self.config.epochs {
            let mut weighted_loss = 0.0;
            let mut epoch_tokens = 0;
            for batch in &train {
                let (loss, token_count) = self.train_prepared_batch(batch)?;
                weighted_loss += loss * token_count as f64;
                epoch_tokens += token_count;
                steps += 1;
            }
            let epoch_loss = weighted_loss / epoch_tokens as f64;
            train_tokens += epoch_tokens;
            debug!(
                epoch = epoch + 1,
                epoch_loss, epoch_tokens, "language-model training epoch complete"
            );
            epoch_losses.push(epoch_loss);

            if !validation.is_empty() {
                let validation_loss = self.evaluate_prepared(&validation)?;
                debug!(
                    epoch = epoch + 1,
                    validation_loss, "language-model validation epoch complete"
                );
                validation_losses.push(validation_loss);
            }
        }

        let final_loss = self.evaluate_prepared(&train)?;
        let final_validation_loss = if validation.is_empty() {
            None
        } else {
            Some(self.evaluate_prepared(&validation)?)
        };

        info!(
            epochs = self.config.epochs,
            steps, train_tokens, initial_loss, final_loss, "language-model training run complete"
        );

        Ok(LanguageModelTrainingReport {
            epochs: self.config.epochs,
            steps,
            train_tokens,
            initial_loss,
            final_loss,
            initial_validation_loss,
            final_validation_loss,
            epoch_losses,
            validation_losses,
        })
    }

    pub fn save_checkpoint(
        &self,
        directory: impl AsRef<Path>,
    ) -> Result<LanguageModelCheckpointInfo> {
        let directory = directory.as_ref();
        std::fs::create_dir_all(directory).map_err(|err| MjBurnError::Checkpoint {
            operation: "create checkpoint directory",
            path: directory.to_path_buf(),
            message: err.to_string(),
        })?;

        let model_path = directory.join(LANGUAGE_MODEL_MODEL_FILE);
        let optimizer_path = directory.join(LANGUAGE_MODEL_OPTIMIZER_FILE);
        let metadata_path = directory.join(LANGUAGE_MODEL_METADATA_FILE);

        save_model(&self.model, &model_path)?;
        self.optimizer
            .save(&optimizer_path)
            .map_err(|err| checkpoint_error("save optimizer", &optimizer_path, err))?;

        let metadata = LanguageModelCheckpointMetadata {
            format_version: LANGUAGE_MODEL_CHECKPOINT_VERSION,
            steps: self.steps,
            config: self.config,
            model: self.model.config(),
            tokenizer: self.tokenizer,
        };
        std::fs::write(&metadata_path, metadata.render())
            .map_err(|err| checkpoint_error("save checkpoint metadata", &metadata_path, err))?;

        if let Some(artifact) = &self.tokenizer_artifact {
            let artifact_path = checkpoint_tokenizer_artifact_path(directory);
            artifact.save(&artifact_path)?;
        }

        Ok(LanguageModelCheckpointInfo {
            steps: self.steps,
            model_bytes: file_size(&model_path)?,
            optimizer_bytes: file_size(&optimizer_path)?,
            metadata_bytes: file_size(&metadata_path)?,
        })
    }

    /// Loads a v2 checkpoint.
    ///
    /// If the checkpoint records a tokenizer identity, this trainer must have
    /// one bound with [`LanguageModelTrainer::with_tokenizer`]; otherwise the
    /// load fails instead of guessing. A v2 checkpoint written without an
    /// identity is accepted, but no identity is invented. Legacy v1 checkpoints
    /// must be loaded with [`LanguageModelTrainer::load_legacy_checkpoint`].
    pub fn load_checkpoint(self, directory: impl AsRef<Path>) -> Result<Self> {
        let directory = directory.as_ref();
        let metadata = read_checkpoint_metadata_for(directory, LANGUAGE_MODEL_CHECKPOINT_VERSION)?;
        verify_model_configuration(&self.model, &metadata, directory)?;
        verify_stored_tokenizer_metadata(&metadata, directory)?;

        match (self.tokenizer, metadata.tokenizer) {
            (Some(bound), Some(stored)) => stored.ensure_matches(&bound)?,
            (None, Some(stored)) => {
                return Err(checkpoint_message(
                    "load checkpoint",
                    &directory.join(LANGUAGE_MODEL_METADATA_FILE),
                    format!(
                        "checkpoint records tokenizer {} (vocabulary {}, fingerprint {}); bind the matching tokenizer with with_tokenizer or use load_checkpoint_with_tokenizer",
                        stored.kind.as_str(),
                        stored.vocab_size,
                        stored.fingerprint
                    ),
                ));
            }
            (_, None) => {}
        }

        let mut loaded_artifact = None;
        let artifact_path = checkpoint_tokenizer_artifact_path(directory);
        if artifact_path.exists() {
            let (artifact, _) = verify_checkpoint_tokenizer_artifact(directory, &metadata)?;
            loaded_artifact = Some(artifact);
        }

        let mut trainer = self.apply_checkpoint(metadata, directory)?;
        if let Some(artifact) = loaded_artifact {
            trainer.tokenizer_artifact = Some(artifact);
        }
        Ok(trainer)
    }

    /// Loads a v2 checkpoint and validates `tokenizer` against the identity
    /// recorded in the checkpoint (kind, vocabulary size and fingerprint).
    pub fn load_checkpoint_with_tokenizer(
        mut self,
        directory: impl AsRef<Path>,
        tokenizer: &dyn LanguageModelTokenizer,
    ) -> Result<Self> {
        let directory = directory.as_ref();
        let metadata = read_checkpoint_metadata_for(directory, LANGUAGE_MODEL_CHECKPOINT_VERSION)?;
        verify_model_configuration(&self.model, &metadata, directory)?;
        verify_stored_tokenizer_metadata(&metadata, directory)?;

        if let Some(stored) = metadata.tokenizer {
            stored.validate(tokenizer)?;
        }
        let artifact_path = checkpoint_tokenizer_artifact_path(directory);
        if artifact_path.exists() {
            let (artifact, _) = verify_checkpoint_tokenizer_artifact(directory, &metadata)?;
            identity_from_artifact(&artifact).validate(tokenizer)?;
        }
        self.bind_tokenizer(tokenizer)?;
        self.apply_checkpoint(metadata, directory)
    }

    /// Loads a v2 checkpoint together with its packaged tokenizer artifact,
    /// validating metadata, artifact integrity, and identity before loading
    /// model and optimizer weights.
    pub fn load_checkpoint_with_artifact(
        mut self,
        directory: impl AsRef<Path>,
    ) -> Result<(Self, LoadedTokenizer)> {
        let directory = directory.as_ref();
        let metadata = read_checkpoint_metadata_for(directory, LANGUAGE_MODEL_CHECKPOINT_VERSION)?;
        verify_model_configuration(&self.model, &metadata, directory)?;
        verify_stored_tokenizer_metadata(&metadata, directory)?;

        let (artifact, loaded_tokenizer) =
            verify_checkpoint_tokenizer_artifact(directory, &metadata)?;
        if let Some(bound) = self.tokenizer {
            identity_from_artifact(&artifact).ensure_matches(&bound)?;
        }

        self.bind_tokenizer(&loaded_tokenizer)?;
        let trainer = self.apply_checkpoint(metadata, directory)?;
        Ok((trainer, loaded_tokenizer))
    }

    /// Loads a legacy v1 checkpoint written before tokenizer identity was
    /// recorded.
    ///
    /// Version 1 metadata contains no tokenizer section, so its identity cannot
    /// be verified. The caller must name the tokenizer explicitly; only the
    /// vocabulary size is checked. Re-saving the loaded trainer writes v2
    /// metadata with the supplied identity, migrating the checkpoint.
    pub fn load_legacy_checkpoint(
        mut self,
        directory: impl AsRef<Path>,
        tokenizer: &dyn LanguageModelTokenizer,
    ) -> Result<Self> {
        let directory = directory.as_ref();
        let metadata =
            read_checkpoint_metadata_for(directory, LANGUAGE_MODEL_LEGACY_CHECKPOINT_VERSION)?;
        verify_model_configuration(&self.model, &metadata, directory)?;
        self.bind_tokenizer(tokenizer)?;
        warn!(
            path = %directory.display(),
            tokenizer = tokenizer.kind().as_str(),
            fingerprint = %tokenizer.fingerprint(),
            "loading legacy v1 checkpoint without a recorded tokenizer fingerprint"
        );
        self.apply_checkpoint(metadata, directory)
    }

    fn apply_checkpoint(
        mut self,
        metadata: LanguageModelCheckpointMetadata,
        directory: &Path,
    ) -> Result<Self> {
        metadata.config.validate()?;

        let model_path = directory.join(LANGUAGE_MODEL_MODEL_FILE);
        let optimizer_path = directory.join(LANGUAGE_MODEL_OPTIMIZER_FILE);
        self.model = load_model(self.model, &model_path)?;

        let mut adam = AdamConfig::new();
        if let Some(max_norm) = metadata.config.grad_clip_norm {
            adam = adam.with_grad_clipping(Some(GradientClippingConfig::Norm(max_norm as f32)));
        }
        self.optimizer = adam
            .init()
            .load(&optimizer_path)
            .map_err(|err| checkpoint_error("load optimizer", &optimizer_path, err))?;
        self.config = metadata.config;
        self.steps = metadata.steps;
        if let Some(identity) = metadata.tokenizer {
            self.tokenizer = Some(identity);
        }

        info!(
            steps = self.steps,
            path = %directory.display(),
            "language-model checkpoint loaded"
        );
        Ok(self)
    }

    fn prepare_batches(&self, batches: &[NextTokenBatch]) -> Result<Vec<PreparedBatch>> {
        if batches.is_empty() {
            return Ok(Vec::new());
        }

        let device =
            self.model.devices().into_iter().next().ok_or_else(|| {
                MjBurnError::InvalidConfig("model has no parameter device".into())
            })?;
        let vocab_size = self.model.vocab_size();
        let max_seq_len = self.model.max_seq_len();
        let mut prepared = Vec::with_capacity(batches.len());

        for batch in batches {
            let batch_size = batch.batch_size();
            if batch_size == 0 {
                return Err(MjBurnError::EmptyBatch);
            }
            if batch.input.len() != batch.target.len() {
                return Err(MjBurnError::InvalidConfig(format!(
                    "language-model batch input and target counts differ: {} and {}",
                    batch.input.len(),
                    batch.target.len()
                )));
            }

            let sequence_length = batch.input[0].len();
            if sequence_length == 0 {
                return Err(MjBurnError::EmptyTensor {
                    context: "language-model sequence",
                });
            }
            if sequence_length > max_seq_len {
                return Err(MjBurnError::ContextLengthExceeded {
                    requested: sequence_length,
                    max: max_seq_len,
                });
            }

            let mut inputs = Vec::with_capacity(batch_size * sequence_length);
            let mut targets = Vec::with_capacity(batch_size * sequence_length);
            for (input, target) in batch.input.iter().zip(batch.target.iter()) {
                if input.len() != sequence_length || target.len() != sequence_length {
                    return Err(MjBurnError::InvalidConfig(
                        "language-model batch rows must have equal sequence lengths".into(),
                    ));
                }
                for &token in input {
                    if token as usize >= vocab_size {
                        return Err(MjBurnError::InvalidTokenId {
                            token: token as i64,
                            vocab_size,
                        });
                    }
                    inputs.push(token as i64);
                }
                for &token in target {
                    if token as usize >= vocab_size {
                        return Err(MjBurnError::InvalidTokenId {
                            token: token as i64,
                            vocab_size,
                        });
                    }
                    targets.push(token as i64);
                }
            }

            let input = Tensor::<2, Int>::from_data(
                TensorData::new(inputs, [batch_size, sequence_length]),
                &device,
            );
            let target = Tensor::<2, Int>::from_data(
                TensorData::new(targets, [batch_size, sequence_length]),
                &device,
            );
            prepared.push(PreparedBatch {
                input,
                target,
                token_count: batch_size * sequence_length,
            });
        }

        Ok(prepared)
    }

    pub(crate) fn validation_optimizer(&self) -> &ModuleOptimizer {
        &self.optimizer
    }

    pub fn train_batch(&mut self, batch: &NextTokenBatch) -> Result<(f64, usize)> {
        let batches = self.prepare_batches(std::slice::from_ref(batch))?;
        self.train_prepared_batch(&batches[0])
    }

    fn train_prepared_batch(&mut self, batch: &PreparedBatch) -> Result<(f64, usize)> {
        let model = self.model.clone();
        let logits = model.forward(batch.input.clone())?;
        let loss = causal_language_model_loss(logits, batch.target.clone())?;
        let loss_value = loss.clone().into_scalar::<f32>() as f64;

        if !loss_value.is_finite() {
            return Err(MjBurnError::NonFinite {
                context: "language-model training loss",
            });
        }

        let grads = GradientsParams::from_grads(loss.backward(), &model);
        self.apply_training_gradients(model, grads);
        Ok((loss_value, batch.token_count))
    }

    // The validation harness observes the same gradients it passes to this
    // step. A second backward pass can give different FP32 reductions.
    pub(crate) fn apply_training_gradients(&mut self, model: Transformer, grads: GradientsParams) {
        self.model = self.optimizer.step(self.config.learning_rate, model, grads);
        self.steps += 1;
    }

    fn evaluate_prepared(&self, batches: &[PreparedBatch]) -> Result<f64> {
        if batches.is_empty() {
            return Err(MjBurnError::EmptyDataset);
        }

        let model = self.model.clone().valid();
        let mut weighted_loss = 0.0;
        let mut tokens = 0;
        for batch in batches {
            let logits = model.forward(batch.input.clone())?;
            let loss = causal_language_model_loss(logits, batch.target.clone())?;
            weighted_loss += loss.into_scalar::<f32>() as f64 * batch.token_count as f64;
            tokens += batch.token_count;
        }
        Ok(weighted_loss / tokens as f64)
    }
}

/// Loads the transformer weights from a v1 or v2 checkpoint.
///
/// This function only restores weights and validates the transformer
/// configuration. It deliberately performs no tokenizer validation because it
/// has no tokenizer argument; callers that need tokenizer validation should use
/// [`LanguageModelTrainer::load_checkpoint_with_tokenizer`]. Tokenizer weights
/// and vocabulary are not part of the model payload.
pub fn load_language_model_checkpoint_model(
    model: Transformer,
    directory: impl AsRef<Path>,
) -> Result<Transformer> {
    let directory = directory.as_ref();
    let metadata = read_checkpoint_metadata(&directory.join(LANGUAGE_MODEL_METADATA_FILE))?;
    verify_model_configuration(&model, &metadata, directory)?;
    verify_stored_tokenizer_metadata(&metadata, directory)?;
    metadata.config.validate()?;
    let model_path = directory.join(LANGUAGE_MODEL_MODEL_FILE);
    load_model(model, &model_path)
}

/// Loads and validates the serialized tokenizer artifact packaged in a v2
/// checkpoint directory.
pub fn load_checkpoint_tokenizer(directory: impl AsRef<Path>) -> Result<LoadedTokenizer> {
    let directory = directory.as_ref();
    let metadata = read_checkpoint_metadata_for(directory, LANGUAGE_MODEL_CHECKPOINT_VERSION)?;
    verify_stored_tokenizer_metadata(&metadata, directory)?;
    let (_, loaded_tokenizer) = verify_checkpoint_tokenizer_artifact(directory, &metadata)?;
    Ok(loaded_tokenizer)
}

/// Loads a v2 checkpoint's model weights together with its reconstructed
/// tokenizer artifact after verifying metadata and artifact integrity.
/// Reads and validates the metadata file from a language-model checkpoint directory.
pub fn read_language_model_checkpoint_metadata(
    directory: impl AsRef<Path>,
) -> Result<LanguageModelCheckpointMetadata> {
    let directory = directory.as_ref();
    read_checkpoint_metadata(&directory.join(LANGUAGE_MODEL_METADATA_FILE))
}

pub fn load_language_model_checkpoint_with_tokenizer(
    model: Transformer,
    directory: impl AsRef<Path>,
) -> Result<(Transformer, LoadedTokenizer)> {
    let directory = directory.as_ref();
    let metadata = read_checkpoint_metadata_for(directory, LANGUAGE_MODEL_CHECKPOINT_VERSION)?;
    verify_model_configuration(&model, &metadata, directory)?;
    verify_stored_tokenizer_metadata(&metadata, directory)?;
    metadata.config.validate()?;
    let (_, loaded_tokenizer) = verify_checkpoint_tokenizer_artifact(directory, &metadata)?;
    let model_path = directory.join(LANGUAGE_MODEL_MODEL_FILE);
    let model = load_model(model, &model_path)?;
    Ok((model, loaded_tokenizer))
}

fn checkpoint_tokenizer_artifact_path(directory: &Path) -> PathBuf {
    directory
        .join(LANGUAGE_MODEL_TOKENIZER_DIR)
        .join(LANGUAGE_MODEL_TOKENIZER_ARTIFACT_FILE)
}

fn verify_checkpoint_tokenizer_artifact(
    directory: &Path,
    metadata: &LanguageModelCheckpointMetadata,
) -> Result<(TokenizerArtifact, LoadedTokenizer)> {
    let artifact_path = checkpoint_tokenizer_artifact_path(directory);
    if !artifact_path.exists() {
        return Err(checkpoint_message(
            "load tokenizer artifact",
            &artifact_path,
            "missing tokenizer artifact".into(),
        ));
    }
    let artifact = TokenizerArtifact::load(&artifact_path)?;
    let loaded_tokenizer = artifact.to_tokenizer()?;
    let artifact_identity = identity_from_artifact(&artifact);
    let stored = metadata.tokenizer.ok_or_else(|| {
        MjBurnError::TokenizerMismatch(
            "checkpoint contains a tokenizer artifact but metadata records no tokenizer identity"
                .into(),
        )
    })?;
    stored.ensure_matches(&artifact_identity)?;
    Ok((artifact, loaded_tokenizer))
}

fn read_checkpoint_metadata_for(
    directory: &Path,
    expected_version: u32,
) -> Result<LanguageModelCheckpointMetadata> {
    let metadata_path = directory.join(LANGUAGE_MODEL_METADATA_FILE);
    let metadata = read_checkpoint_metadata(&metadata_path)?;
    if metadata.format_version != expected_version {
        let hint = if expected_version == LANGUAGE_MODEL_CHECKPOINT_VERSION
            && metadata.format_version == LANGUAGE_MODEL_LEGACY_CHECKPOINT_VERSION
        {
            "; legacy v1 checkpoints must be loaded with load_legacy_checkpoint"
        } else if expected_version == LANGUAGE_MODEL_LEGACY_CHECKPOINT_VERSION
            && metadata.format_version == LANGUAGE_MODEL_CHECKPOINT_VERSION
        {
            "; this checkpoint is v2, use load_checkpoint or load_checkpoint_with_tokenizer"
        } else {
            ""
        };
        return Err(checkpoint_message(
            "load checkpoint metadata",
            &metadata_path,
            format!(
                "checkpoint version {} cannot be loaded here, expected {}{}",
                metadata.format_version, expected_version, hint
            ),
        ));
    }
    Ok(metadata)
}

fn verify_model_configuration(
    model: &Transformer,
    metadata: &LanguageModelCheckpointMetadata,
    _directory: &Path,
) -> Result<()> {
    if metadata.model != model.config() {
        return Err(MjBurnError::InvalidConfig(format!(
            "checkpoint transformer configuration {:?} does not match model configuration {:?}",
            metadata.model,
            model.config()
        )));
    }
    Ok(())
}

fn verify_stored_tokenizer_metadata(
    metadata: &LanguageModelCheckpointMetadata,
    directory: &Path,
) -> Result<()> {
    if let Some(stored) = metadata.tokenizer {
        if stored.vocab_size != metadata.model.vocab_size {
            return Err(checkpoint_message(
                "load checkpoint metadata",
                &directory.join(LANGUAGE_MODEL_METADATA_FILE),
                format!(
                    "checkpoint tokenizer vocabulary size {} does not match checkpoint model vocabulary size {}",
                    stored.vocab_size, metadata.model.vocab_size
                ),
            ));
        }
    }
    Ok(())
}

fn read_checkpoint_metadata(path: &Path) -> Result<LanguageModelCheckpointMetadata> {
    let contents = std::fs::read_to_string(path)
        .map_err(|err| checkpoint_error("read checkpoint metadata", path, err))?;
    let mut lines = contents.lines();
    let header = lines.next().ok_or_else(|| {
        checkpoint_message("parse checkpoint metadata", path, "missing header".into())
    })?;
    let format_version = header
        .strip_prefix(LANGUAGE_MODEL_CHECKPOINT_HEADER)
        .map(str::trim_start)
        .and_then(|value| value.parse::<u32>().ok())
        .ok_or_else(|| {
            checkpoint_message(
                "parse checkpoint metadata",
                path,
                format!("invalid header {header:?}"),
            )
        })?;
    if !matches!(
        format_version,
        LANGUAGE_MODEL_LEGACY_CHECKPOINT_VERSION | LANGUAGE_MODEL_CHECKPOINT_VERSION
    ) {
        return Err(checkpoint_message(
            "parse checkpoint metadata",
            path,
            format!(
                "unsupported checkpoint version {format_version}, expected {} or {}",
                LANGUAGE_MODEL_LEGACY_CHECKPOINT_VERSION, LANGUAGE_MODEL_CHECKPOINT_VERSION
            ),
        ));
    }

    let mut fields = std::collections::BTreeMap::new();
    for line in lines {
        if line.trim().is_empty() {
            continue;
        }
        let (key, value) = line.split_once(' ').ok_or_else(|| {
            checkpoint_message(
                "parse checkpoint metadata",
                path,
                format!("invalid line {line:?}"),
            )
        })?;
        if fields.insert(key.to_string(), value.to_string()).is_some() {
            return Err(checkpoint_message(
                "parse checkpoint metadata",
                path,
                format!("duplicate field {key}"),
            ));
        }
    }

    let steps = parse_usize(&fields, "steps", path)?;
    let epochs = parse_usize(&fields, "epochs", path)?;
    let learning_rate = parse_f64(&fields, "learning_rate", path)?;
    let grad_clip_norm = parse_optional_f64(&fields, "grad_clip_norm", path)?;
    let batch_size = parse_usize(&fields, "batch_size", path)?;
    let model = TransformerConfig::new(
        parse_usize(&fields, "model_vocab_size", path)?,
        parse_usize(&fields, "model_d_model", path)?,
        parse_usize(&fields, "model_n_layers", path)?,
        parse_usize(&fields, "model_n_heads", path)?,
        parse_usize(&fields, "model_d_ff", path)?,
        parse_usize(&fields, "model_max_seq_len", path)?,
    )
    .with_dropout(parse_f64(&fields, "model_dropout", path)?);

    let tokenizer = match format_version {
        LANGUAGE_MODEL_LEGACY_CHECKPOINT_VERSION => {
            if fields.keys().any(|key| key.starts_with("tokenizer_")) {
                return Err(checkpoint_message(
                    "parse checkpoint metadata",
                    path,
                    "legacy v1 metadata must not contain tokenizer fields".into(),
                ));
            }
            None
        }
        LANGUAGE_MODEL_CHECKPOINT_VERSION => parse_tokenizer_identity(&fields, path)?,
        _ => unreachable!("checkpoint version was validated above"),
    };

    Ok(LanguageModelCheckpointMetadata {
        format_version,
        steps,
        config: LanguageModelTrainerConfig {
            epochs,
            learning_rate,
            grad_clip_norm,
            batch_size,
        },
        model,
        tokenizer,
    })
}

fn parse_tokenizer_identity(
    fields: &std::collections::BTreeMap<String, String>,
    path: &Path,
) -> Result<Option<TokenizerIdentity>> {
    let kind = fields
        .get("tokenizer_kind")
        .ok_or_else(|| missing_field(path, "tokenizer_kind"))?;
    if kind == "none" {
        if fields.contains_key("tokenizer_vocab_size")
            || fields.contains_key("tokenizer_fingerprint")
        {
            return Err(checkpoint_message(
                "parse checkpoint metadata",
                path,
                "tokenizer_kind none must not include tokenizer_vocab_size or tokenizer_fingerprint"
                    .into(),
            ));
        }
        return Ok(None);
    }

    let kind = match kind.as_str() {
        "character" => TokenizerKind::Character,
        "byte_bpe" => TokenizerKind::ByteBpe,
        other => {
            return Err(checkpoint_message(
                "parse checkpoint metadata",
                path,
                format!("invalid tokenizer_kind {other:?}"),
            ));
        }
    };
    let vocab_size = parse_usize(fields, "tokenizer_vocab_size", path)?;
    let fingerprint = parse_fingerprint(fields, path)?;
    Ok(Some(TokenizerIdentity {
        kind,
        vocab_size,
        fingerprint,
    }))
}

fn parse_fingerprint(
    fields: &std::collections::BTreeMap<String, String>,
    path: &Path,
) -> Result<TokenizerFingerprint> {
    let value = fields
        .get("tokenizer_fingerprint")
        .ok_or_else(|| missing_field(path, "tokenizer_fingerprint"))?;
    if value.len() != 16 || !value.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Err(checkpoint_message(
            "parse checkpoint metadata",
            path,
            format!("invalid tokenizer_fingerprint {value:?}, expected 16 hexadecimal digits"),
        ));
    }
    u64::from_str_radix(value, 16)
        .map(TokenizerFingerprint)
        .map_err(|err| {
            checkpoint_message(
                "parse checkpoint metadata",
                path,
                format!("invalid tokenizer_fingerprint {value:?}: {err}"),
            )
        })
}

fn parse_usize(
    fields: &std::collections::BTreeMap<String, String>,
    key: &str,
    path: &Path,
) -> Result<usize> {
    fields
        .get(key)
        .ok_or_else(|| missing_field(path, key))?
        .parse::<usize>()
        .map_err(|err| {
            checkpoint_message(
                "parse checkpoint metadata",
                path,
                format!("invalid {key}: {err}"),
            )
        })
}

fn parse_f64(
    fields: &std::collections::BTreeMap<String, String>,
    key: &str,
    path: &Path,
) -> Result<f64> {
    fields
        .get(key)
        .ok_or_else(|| missing_field(path, key))?
        .parse::<f64>()
        .map_err(|err| {
            checkpoint_message(
                "parse checkpoint metadata",
                path,
                format!("invalid {key}: {err}"),
            )
        })
}

fn parse_optional_f64(
    fields: &std::collections::BTreeMap<String, String>,
    key: &str,
    path: &Path,
) -> Result<Option<f64>> {
    let value = fields.get(key).ok_or_else(|| missing_field(path, key))?;
    if value == "none" {
        return Ok(None);
    }
    value.parse::<f64>().map(Some).map_err(|err| {
        checkpoint_message(
            "parse checkpoint metadata",
            path,
            format!("invalid {key}: {err}"),
        )
    })
}

fn missing_field(path: &Path, key: &str) -> MjBurnError {
    checkpoint_message(
        "parse checkpoint metadata",
        path,
        format!("missing field {key}"),
    )
}

fn checkpoint_message(operation: &'static str, path: &Path, message: String) -> MjBurnError {
    MjBurnError::Checkpoint {
        operation,
        path: PathBuf::from(path),
        message,
    }
}

fn checkpoint_error(
    operation: &'static str,
    path: &Path,
    err: impl std::fmt::Display,
) -> MjBurnError {
    checkpoint_message(operation, path, err.to_string())
}

fn file_size(path: &Path) -> Result<u64> {
    std::fs::metadata(path)
        .map(|metadata| metadata.len())
        .map_err(|err| checkpoint_error("read file size", path, err))
}
