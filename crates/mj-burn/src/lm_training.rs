use crate::error::{MjBurnError, Result};
use crate::language_model::causal_language_model_loss;
use crate::tokenizer::{LanguageModelTokenizer, TokenizerFingerprint};
use crate::training::{load_model, save_model};
use crate::transformer::{Transformer, TransformerConfig};
use burn::grad_clipping::GradientClippingConfig;
use burn::optim::{AdamConfig, GradientsParams, ModuleOptimizer};
use burn::prelude::*;
use mj_dataset::{Dataset, DatasetMetadata, NextTokenBatch, TokenizerKind};
use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use tracing::{debug, info};

pub const LANGUAGE_MODEL_CHECKPOINT_VERSION: u32 = 1;
pub const LANGUAGE_MODEL_MODEL_FILE: &str = "model.bpk";
pub const LANGUAGE_MODEL_OPTIMIZER_FILE: &str = "optimizer.bpk";
pub const LANGUAGE_MODEL_METADATA_FILE: &str = "metadata.txt";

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
}

impl LanguageModelCheckpointMetadata {
    fn render(&self) -> String {
        let grad_clip_norm = self
            .config
            .grad_clip_norm
            .map(|value| value.to_string())
            .unwrap_or_else(|| "none".to_string());
        format!(
            "minijarvis-lm-checkpoint {}\nsteps {}\nepochs {}\nlearning_rate {}\ngrad_clip_norm {}\nbatch_size {}\nmodel_vocab_size {}\nmodel_d_model {}\nmodel_n_layers {}\nmodel_n_heads {}\nmodel_d_ff {}\nmodel_max_seq_len {}\nmodel_dropout {}\n",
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
        )
    }
}

struct PreparedBatch {
    input: Tensor<2, Int>,
    target: Tensor<2, Int>,
    token_count: usize,
}

pub struct LanguageModelTrainer {
    model: Transformer,
    optimizer: ModuleOptimizer,
    config: LanguageModelTrainerConfig,
    steps: usize,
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
        })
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
        };
        std::fs::write(&metadata_path, metadata.render())
            .map_err(|err| checkpoint_error("save checkpoint metadata", &metadata_path, err))?;

        Ok(LanguageModelCheckpointInfo {
            steps: self.steps,
            model_bytes: file_size(&model_path)?,
            optimizer_bytes: file_size(&optimizer_path)?,
            metadata_bytes: file_size(&metadata_path)?,
        })
    }

    pub fn load_checkpoint(mut self, directory: impl AsRef<Path>) -> Result<Self> {
        let directory = directory.as_ref();
        let metadata = read_validated_checkpoint_metadata(&self.model, directory)?;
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

    fn train_prepared_batch(&mut self, batch: &PreparedBatch) -> Result<(f64, usize)> {
        let model = self.model.clone();
        let logits = model.forward(batch.input.clone())?;
        let loss = causal_language_model_loss(logits, batch.target.clone())?;
        let loss_value = loss.clone().into_scalar::<f32>() as f64;

        let grads = GradientsParams::from_grads(loss.backward(), &model);
        self.model = self.optimizer.step(self.config.learning_rate, model, grads);
        self.steps += 1;
        Ok((loss_value, batch.token_count))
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

pub fn load_language_model_checkpoint_model(
    model: Transformer,
    directory: impl AsRef<Path>,
) -> Result<Transformer> {
    let metadata = read_validated_checkpoint_metadata(&model, directory.as_ref())?;
    metadata.config.validate()?;
    let model_path = directory.as_ref().join(LANGUAGE_MODEL_MODEL_FILE);
    load_model(model, &model_path)
}

fn read_validated_checkpoint_metadata(
    model: &Transformer,
    directory: &Path,
) -> Result<LanguageModelCheckpointMetadata> {
    let metadata_path = directory.join(LANGUAGE_MODEL_METADATA_FILE);
    let metadata = read_checkpoint_metadata(&metadata_path)?;

    if metadata.format_version != LANGUAGE_MODEL_CHECKPOINT_VERSION {
        return Err(checkpoint_message(
            "load checkpoint metadata",
            &metadata_path,
            format!(
                "unsupported checkpoint version {}, expected {}",
                metadata.format_version, LANGUAGE_MODEL_CHECKPOINT_VERSION
            ),
        ));
    }
    if metadata.model != model.config() {
        return Err(MjBurnError::InvalidConfig(format!(
            "checkpoint transformer configuration {:?} does not match model configuration {:?}",
            metadata.model,
            model.config()
        )));
    }

    Ok(metadata)
}

fn read_checkpoint_metadata(path: &Path) -> Result<LanguageModelCheckpointMetadata> {
    let contents = std::fs::read_to_string(path)
        .map_err(|err| checkpoint_error("read checkpoint metadata", path, err))?;
    let mut lines = contents.lines();
    let header = lines.next().ok_or_else(|| {
        checkpoint_message("parse checkpoint metadata", path, "missing header".into())
    })?;
    let format_version = header
        .strip_prefix("minijarvis-lm-checkpoint ")
        .and_then(|value| value.parse::<u32>().ok())
        .ok_or_else(|| {
            checkpoint_message(
                "parse checkpoint metadata",
                path,
                format!("invalid header {header:?}"),
            )
        })?;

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
        fields.insert(key.to_string(), value.to_string());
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
