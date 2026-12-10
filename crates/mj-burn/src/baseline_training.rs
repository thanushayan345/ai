use burn::prelude::{Device, Module};
use std::fmt::Write as _;
use std::path::{Component, Path, PathBuf};

use mj_dataset::{
    batches, CorpusLanguageCategory, DatasetSplit, NextTokenBatch, PreparedCorpus,
    PreparedCorpusStats, TextDocument, ThreeWaySplit, TokenSplitStats, TokenizerKind,
};
use mj_tokenizer::{
    BpeTrainConfig, ByteBpeConfig, ByteBpeTokenizer, LoadedTokenizer, Tokenizer, TokenizerConfig,
};

use crate::cpu_training_device;
use crate::error::{MjBurnError, Result};
use crate::lm_training::{
    read_language_model_checkpoint_metadata, LanguageModelTrainer, LanguageModelTrainerConfig,
    LanguageModelTrainingReport,
};
use crate::model_evaluation::{
    EvaluationPrompt, ModelEvaluationConfig, ModelEvaluationReport, ModelEvaluator,
};
use crate::tokenizer::LanguageModelTokenizer;
use crate::transformer::{Transformer, TransformerConfig};

/// Configurable hyperparameters for a small CPU baseline training run.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct BaselineConfig {
    pub tokenizer_kind: TokenizerKind,
    pub vocab_size: usize,
    pub min_pair_frequency: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    pub sequence_length: usize,
    pub stride: usize,
    pub batch_size: usize,
    pub learning_rate: f64,
    pub grad_clip_norm: Option<f64>,
    pub epochs: usize,
    pub max_steps: Option<usize>,
    pub seed: u64,
    pub eval_max_new_tokens: usize,
}

impl Default for BaselineConfig {
    fn default() -> Self {
        Self {
            tokenizer_kind: TokenizerKind::ByteBpe,
            vocab_size: 512,
            min_pair_frequency: 2,
            d_model: 128,
            n_layers: 2,
            n_heads: 4,
            d_ff: 256,
            sequence_length: 64,
            stride: 32,
            batch_size: 4,
            learning_rate: 3e-3,
            grad_clip_norm: Some(1.0),
            epochs: 2,
            max_steps: Some(40),
            seed: 42,
            eval_max_new_tokens: 12,
        }
    }
}

impl BaselineConfig {
    pub fn validate(&self) -> Result<()> {
        if self.vocab_size == 0 {
            return Err(MjBurnError::InvalidConfig(
                "baseline vocab_size must be greater than zero".into(),
            ));
        }
        if self.sequence_length == 0 {
            return Err(MjBurnError::InvalidConfig(
                "baseline sequence_length must be greater than zero".into(),
            ));
        }
        if self.stride == 0 {
            return Err(MjBurnError::InvalidConfig(
                "baseline stride must be greater than zero".into(),
            ));
        }
        if self.batch_size == 0 {
            return Err(MjBurnError::InvalidConfig(
                "baseline batch_size must be greater than zero".into(),
            ));
        }
        if self.epochs == 0 {
            return Err(MjBurnError::InvalidConfig(
                "baseline epochs must be greater than zero".into(),
            ));
        }
        if matches!(self.max_steps, Some(0)) {
            return Err(MjBurnError::InvalidConfig(
                "baseline max_steps must be greater than zero when set".into(),
            ));
        }
        Ok(())
    }
}

/// Complete report from a baseline training (or resume) run + Part 8 evaluation.
#[derive(Clone, Debug, PartialEq)]
pub struct BaselineRunReport {
    pub checkpoint_dir: PathBuf,
    pub resumed_from: Option<PathBuf>,
    pub corpus_stats: PreparedCorpusStats,
    pub token_stats: TokenSplitStats,
    pub training_report: LanguageModelTrainingReport,
    pub evaluation_report: ModelEvaluationReport,
}

impl BaselineRunReport {
    pub fn render_summary(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "=== MiniJarvis Part 9 Baseline Training Report ===");
        let _ = writeln!(out, "Checkpoint: {}", self.checkpoint_dir.display());
        if let Some(prev) = &self.resumed_from {
            let _ = writeln!(out, "Resumed from: {}", prev.display());
        }
        let _ = writeln!(
            out,
            "Corpus: kept={} (filtered_empty={}, removed_dups={}) | train={}, val={}, test={}",
            self.corpus_stats.kept_documents,
            self.corpus_stats.filtered_empty_or_whitespace,
            self.corpus_stats.removed_duplicates,
            self.corpus_stats.train_documents,
            self.corpus_stats.validation_documents,
            self.corpus_stats.test_documents
        );
        let _ = writeln!(
            out,
            "Scripts: tamil_only={}, english_only={}, code_switched={}",
            self.corpus_stats.tamil_only_documents,
            self.corpus_stats.english_only_documents,
            self.corpus_stats.code_switched_documents
        );
        let _ = writeln!(
            out,
            "Tokens: vocab={}, train={}, val={}, test={}, total={}",
            self.token_stats.tokenizer_vocab_size,
            self.token_stats.train_tokens,
            self.token_stats.validation_tokens,
            self.token_stats.test_tokens,
            self.token_stats.total_tokens
        );
        let _ = writeln!(
            out,
            "Training: steps={}, train_tokens={}, initial_loss={:.4}, final_loss={:.4}",
            self.training_report.steps,
            self.training_report.train_tokens,
            self.training_report.initial_loss,
            self.training_report.final_loss
        );
        let _ = write!(out, "{}", self.evaluation_report.render_summary());
        out
    }
}

/// Computes a collision-free checkpoint directory `<base_dir>/<run_name>_step_<step>`.
///
/// Rejects invalid run names (`..`, path separators) and refuses to overwrite an
/// already-existing checkpoint directory.
pub fn safe_checkpoint_dir(
    base_dir: impl AsRef<Path>,
    run_name: &str,
    step: usize,
) -> Result<PathBuf> {
    if run_name.is_empty()
        || Path::new(run_name)
            .components()
            .any(|c| !matches!(c, Component::Normal(_)))
    {
        return Err(MjBurnError::InvalidConfig(format!(
            "invalid checkpoint run_name {run_name:?}"
        )));
    }
    let dir = base_dir.as_ref().join(format!("{run_name}_step_{step:06}"));
    if dir.exists() {
        return Err(MjBurnError::Checkpoint {
            operation: "create safe checkpoint directory",
            path: dir,
            message: "checkpoint directory already exists; refusing to overwrite".into(),
        });
    }
    Ok(dir)
}

/// Trains a fresh baseline Transformer + tokenizer from `corpus` and evaluates
/// the saved checkpoint on held-out Tamil, English, and code-switched data.
pub fn run_baseline_training(
    corpus: &PreparedCorpus,
    config: &BaselineConfig,
    checkpoint_base_dir: impl AsRef<Path>,
    run_name: &str,
) -> Result<BaselineRunReport> {
    run_baseline_training_on_device(
        corpus,
        config,
        checkpoint_base_dir,
        run_name,
        &cpu_training_device(),
    )
}

/// Runs the baseline workflow on the selected training device.
pub fn run_baseline_training_on_device(
    corpus: &PreparedCorpus,
    config: &BaselineConfig,
    checkpoint_base_dir: impl AsRef<Path>,
    run_name: &str,
    device: &Device,
) -> Result<BaselineRunReport> {
    config.validate()?;

    let train_docs = corpus.documents_for(ThreeWaySplit::Train);
    if train_docs.is_empty() {
        return Err(MjBurnError::EmptyDataset);
    }

    let tokenizer = train_tokenizer(config, &train_docs)?;
    device.seed(config.seed);
    let model_cfg = TransformerConfig::new(
        tokenizer.vocab_size(),
        config.d_model,
        config.n_layers,
        config.n_heads,
        config.d_ff,
        config.sequence_length,
    )
    .with_dropout(0.0);
    let model = Transformer::new(model_cfg, device)?;

    let trainer_cfg = LanguageModelTrainerConfig::new(1, config.learning_rate)
        .with_batch_size(config.batch_size)
        .with_grad_clip_norm_opt(config.grad_clip_norm);
    let trainer = LanguageModelTrainer::new(model, trainer_cfg)?.with_tokenizer(&tokenizer)?;

    execute_training_and_eval(
        trainer,
        &tokenizer,
        corpus,
        config,
        checkpoint_base_dir.as_ref(),
        run_name,
        None,
    )
}

/// Resumes training from an existing v2 checkpoint directory without modifying
/// the original checkpoint, saving to a new collision-free checkpoint directory.
pub fn resume_baseline_training(
    existing_checkpoint_dir: impl AsRef<Path>,
    corpus: &PreparedCorpus,
    config: &BaselineConfig,
    checkpoint_base_dir: impl AsRef<Path>,
    run_name: &str,
) -> Result<BaselineRunReport> {
    resume_baseline_training_on_device(
        existing_checkpoint_dir,
        corpus,
        config,
        checkpoint_base_dir,
        run_name,
        &cpu_training_device(),
    )
}

/// Restores the baseline model and optimizer on the selected training device.
pub fn resume_baseline_training_on_device(
    existing_checkpoint_dir: impl AsRef<Path>,
    corpus: &PreparedCorpus,
    config: &BaselineConfig,
    checkpoint_base_dir: impl AsRef<Path>,
    run_name: &str,
    device: &Device,
) -> Result<BaselineRunReport> {
    config.validate()?;
    let existing_dir = existing_checkpoint_dir.as_ref();
    let metadata = read_language_model_checkpoint_metadata(existing_dir)?;

    device.seed(config.seed);
    let model = Transformer::new(metadata.model, device)?;
    let trainer_cfg = LanguageModelTrainerConfig::new(1, config.learning_rate)
        .with_batch_size(config.batch_size)
        .with_grad_clip_norm_opt(config.grad_clip_norm);
    let (trainer, tokenizer) = LanguageModelTrainer::new(model, trainer_cfg)?
        .load_checkpoint_with_artifact(existing_dir)?;

    execute_training_and_eval(
        trainer,
        &tokenizer,
        corpus,
        config,
        checkpoint_base_dir.as_ref(),
        run_name,
        Some(existing_dir.to_path_buf()),
    )
}

fn execute_training_and_eval(
    mut trainer: LanguageModelTrainer,
    tokenizer: &LoadedTokenizer,
    corpus: &PreparedCorpus,
    config: &BaselineConfig,
    checkpoint_base_dir: &Path,
    run_name: &str,
    resumed_from: Option<PathBuf>,
) -> Result<BaselineRunReport> {
    let train_docs = corpus.documents_for(ThreeWaySplit::Train);
    let val_docs = corpus.documents_for(ThreeWaySplit::Validation);
    let max_seq = trainer.model().max_seq_len();
    let seq_len = config.sequence_length.min(max_seq);
    let stride = config.stride.min(seq_len).max(1);

    let train_batches = encode_batches(tokenizer, &train_docs, seq_len, stride, config.batch_size)?;
    if train_batches.is_empty() {
        return Err(MjBurnError::EmptyDataset);
    }
    let val_batches = if val_docs.is_empty() {
        Vec::new()
    } else {
        encode_batches(tokenizer, &val_docs, seq_len, stride, config.batch_size)?
    };

    let starting_steps = trainer.steps();
    let mut initial_loss = None;
    let mut final_loss = 0.0;
    let mut total_train_tokens = 0usize;
    let mut epoch_losses = Vec::new();
    let mut validation_losses = Vec::new();
    let mut initial_validation_loss = None;
    let mut final_validation_loss = None;

    for _ in 0..config.epochs {
        let remaining = match config.max_steps {
            Some(limit) => {
                let done_this_run = trainer.steps().saturating_sub(starting_steps);
                if done_this_run >= limit {
                    break;
                }
                limit - done_this_run
            }
            None => train_batches.len(),
        };
        let slice_len = remaining.min(train_batches.len());
        let report = trainer.fit_with_validation(&train_batches[..slice_len], &val_batches)?;
        if initial_loss.is_none() {
            initial_loss = Some(report.initial_loss);
        }
        final_loss = report.final_loss;
        total_train_tokens += report.train_tokens;
        epoch_losses.extend(report.epoch_losses);
        if initial_validation_loss.is_none() {
            initial_validation_loss = report.initial_validation_loss;
        }
        if report.final_validation_loss.is_some() {
            final_validation_loss = report.final_validation_loss;
        }
        validation_losses.extend(report.validation_losses);
    }

    let checkpoint_dir = safe_checkpoint_dir(checkpoint_base_dir, run_name, trainer.steps())?;
    trainer.save_checkpoint(&checkpoint_dir)?;

    // Verify saved checkpoint integrity and evaluate on held-out Test (or Validation fallback).
    let device = trainer
        .model()
        .devices()
        .into_iter()
        .next()
        .ok_or_else(|| MjBurnError::InvalidConfig("trained model has no device".into()))?;
    let evaluator = ModelEvaluator::from_checkpoint_on_device(&checkpoint_dir, &device)?;
    let mut eval_tamil =
        corpus.documents_for_language(ThreeWaySplit::Test, CorpusLanguageCategory::TamilOnly);
    let mut eval_english =
        corpus.documents_for_language(ThreeWaySplit::Test, CorpusLanguageCategory::EnglishOnly);
    let eval_mixed =
        corpus.documents_for_language(ThreeWaySplit::Test, CorpusLanguageCategory::CodeSwitched);
    eval_tamil.extend(eval_mixed);
    if eval_tamil.is_empty() && eval_english.is_empty() {
        eval_tamil = corpus
            .documents_for_language(ThreeWaySplit::Validation, CorpusLanguageCategory::TamilOnly);
        eval_english = corpus.documents_for_language(
            ThreeWaySplit::Validation,
            CorpusLanguageCategory::EnglishOnly,
        );
        if eval_tamil.is_empty() && eval_english.is_empty() {
            eval_tamil = train_docs.iter().take(2).cloned().collect();
        }
    }

    let gen_tokens = config
        .eval_max_new_tokens
        .min(seq_len.saturating_sub(1))
        .max(1);
    let prompts: Vec<EvaluationPrompt> = [
        EvaluationPrompt::new("tamil", "வணக்கம்"),
        EvaluationPrompt::new("english", "MiniJarvis"),
        EvaluationPrompt::new("code-switch", "வணக்கம் MiniJarvis"),
    ]
    .into_iter()
    .filter(|p| {
        evaluator
            .inference()
            .encode_prompt(&p.text, None)
            .map(|ids| ids.len() + gen_tokens <= max_seq)
            .unwrap_or(false)
    })
    .collect();
    let eval_cfg = ModelEvaluationConfig {
        batch_size: config.batch_size,
        sequence_length: seq_len,
        stride,
        max_new_tokens: gen_tokens,
        seed: config.seed,
        ..ModelEvaluationConfig::default()
    };
    let evaluation_report = evaluator.evaluate(&eval_tamil, &eval_english, &prompts, &eval_cfg)?;
    let token_stats = corpus.token_statistics(&TokenizerAdapter(tokenizer));

    Ok(BaselineRunReport {
        checkpoint_dir,
        resumed_from,
        corpus_stats: corpus.stats().clone(),
        token_stats,
        training_report: LanguageModelTrainingReport {
            epochs: epoch_losses.len(),
            steps: trainer.steps(),
            train_tokens: total_train_tokens,
            initial_loss: initial_loss.unwrap_or(final_loss),
            final_loss,
            initial_validation_loss,
            final_validation_loss,
            epoch_losses,
            validation_losses,
        },
        evaluation_report,
    })
}

pub(crate) fn train_tokenizer(
    config: &BaselineConfig,
    train_docs: &[TextDocument],
) -> Result<LoadedTokenizer> {
    let train_texts: Vec<&str> = train_docs.iter().map(TextDocument::text).collect();
    let tokenizer = match config.tokenizer_kind {
        TokenizerKind::ByteBpe => {
            let bpe = ByteBpeTokenizer::train_with_config(
                train_texts,
                BpeTrainConfig::new(config.vocab_size)
                    .with_min_pair_frequency(config.min_pair_frequency),
                ByteBpeConfig::new().with_bos(true).with_eos(true),
            )?;
            LoadedTokenizer::ByteBpe(bpe)
        }
        TokenizerKind::Character => {
            let ch = Tokenizer::build_from_texts_with_config(
                train_texts,
                TokenizerConfig::new().with_bos(true).with_eos(true),
            );
            LoadedTokenizer::Character(ch)
        }
    };

    Ok(tokenizer)
}

pub(crate) fn encode_batches(
    tokenizer: &LoadedTokenizer,
    docs: &[TextDocument],
    seq_len: usize,
    stride: usize,
    batch_size: usize,
) -> Result<Vec<NextTokenBatch>> {
    let mut samples = Vec::new();
    for doc in docs {
        let ids = tokenizer.encode(doc.text());
        if ids.len() < 2 {
            continue;
        }
        let mut start = 0usize;
        while start + 1 < ids.len() {
            let end = (start + seq_len + 1).min(ids.len());
            let window = &ids[start..end];
            if window.len() >= 2 {
                let input: Vec<u32> = window[..window.len() - 1].to_vec();
                let target: Vec<u32> = window[1..].to_vec();
                if input.len() == seq_len {
                    samples.push(mj_dataset::NextTokenSample {
                        document_id: doc.id().to_string(),
                        split: DatasetSplit::Train,
                        input,
                        target,
                    });
                } else if start == 0 {
                    let pad = tokenizer.special_tokens().pad();
                    let mut padded_in = input;
                    let mut padded_tgt = target;
                    padded_in.resize(seq_len, pad);
                    padded_tgt.resize(seq_len, pad);
                    samples.push(mj_dataset::NextTokenSample {
                        document_id: doc.id().to_string(),
                        split: DatasetSplit::Train,
                        input: padded_in,
                        target: padded_tgt,
                    });
                }
            }
            if end == ids.len() {
                break;
            }
            start += stride;
        }
    }
    if samples.is_empty() {
        return Ok(Vec::new());
    }
    batches(&samples, batch_size).map_err(MjBurnError::from)
}

trait GradClipExt {
    fn with_grad_clip_norm_opt(self, max_norm: Option<f64>) -> Self;
}

impl GradClipExt for LanguageModelTrainerConfig {
    fn with_grad_clip_norm_opt(self, max_norm: Option<f64>) -> Self {
        match max_norm {
            Some(norm) => self.with_grad_clip_norm(norm),
            None => self,
        }
    }
}

struct TokenizerAdapter<'a>(&'a LoadedTokenizer);

impl mj_dataset::DatasetTokenizer for TokenizerAdapter<'_> {
    fn kind(&self) -> TokenizerKind {
        match self.0 {
            LoadedTokenizer::Character(_) => TokenizerKind::Character,
            LoadedTokenizer::ByteBpe(_) => TokenizerKind::ByteBpe,
        }
    }

    fn vocab_size(&self) -> usize {
        self.0.vocab_size()
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        self.0.encode(text)
    }

    fn add_bos(&self) -> bool {
        LanguageModelTokenizer::add_bos(self.0)
    }

    fn add_eos(&self) -> bool {
        LanguageModelTokenizer::add_eos(self.0)
    }

    fn special_tokens(&self) -> mj_tokenizer::SpecialTokens {
        self.0.special_tokens()
    }
}
