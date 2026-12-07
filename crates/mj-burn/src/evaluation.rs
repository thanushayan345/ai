use crate::error::{MjBurnError, Result};
use crate::language_model::causal_language_model_loss;
use crate::lm_training::load_language_model_checkpoint_model;
use crate::transformer::Transformer;
use burn::prelude::*;
use mj_dataset::{Dataset, DatasetSplit, NextTokenBatch};
use mj_tokenizer::Tokenizer;
use std::collections::BTreeSet;
use std::path::Path;
use tracing::{debug, info};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EvaluationConfig {
    pub batch_size: usize,
    pub split: DatasetSplit,
}

impl EvaluationConfig {
    pub const fn new(batch_size: usize) -> Self {
        Self {
            batch_size,
            split: DatasetSplit::Validation,
        }
    }

    pub const fn with_batch_size(mut self, batch_size: usize) -> Self {
        self.batch_size = batch_size;
        self
    }

    pub const fn with_split(mut self, split: DatasetSplit) -> Self {
        self.split = split;
        self
    }

    pub fn validate(&self) -> Result<()> {
        if self.batch_size == 0 {
            return Err(MjBurnError::InvalidConfig(
                "evaluation batch size must be greater than zero".into(),
            ));
        }
        Ok(())
    }
}

impl Default for EvaluationConfig {
    fn default() -> Self {
        Self::new(2)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct EvaluationReport {
    pub mean_loss: f64,
    pub perplexity: Option<f64>,
    pub token_accuracy: f64,
    pub tokens: usize,
    pub batches: usize,
}

impl EvaluationReport {
    pub fn compare(&self, candidate: &Self) -> EvaluationComparison {
        EvaluationComparison {
            baseline: self.clone(),
            candidate: candidate.clone(),
            loss_delta: candidate.mean_loss - self.mean_loss,
            perplexity_delta: match (self.perplexity, candidate.perplexity) {
                (Some(baseline), Some(candidate)) => Some(candidate - baseline),
                _ => None,
            },
            token_accuracy_delta: candidate.token_accuracy - self.token_accuracy,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct EvaluationComparison {
    pub baseline: EvaluationReport,
    pub candidate: EvaluationReport,
    pub loss_delta: f64,
    pub perplexity_delta: Option<f64>,
    pub token_accuracy_delta: f64,
}

pub fn compare_evaluation_reports(reports: &[EvaluationReport]) -> Vec<EvaluationComparison> {
    let Some((baseline, remaining)) = reports.split_first() else {
        return Vec::new();
    };

    remaining
        .iter()
        .map(|candidate| baseline.compare(candidate))
        .collect()
}

pub fn perplexity_from_loss(loss: f64) -> Option<f64> {
    if !loss.is_finite() || loss < 0.0 {
        return None;
    }

    let perplexity = loss.exp();
    perplexity.is_finite().then_some(perplexity)
}

pub fn validate_disjoint_documents(training: &Dataset, evaluation: &Dataset) -> Result<()> {
    let training_ids = document_ids(training);
    for document_id in document_ids(evaluation) {
        if training_ids.contains(&document_id) {
            return Err(MjBurnError::InvalidConfig(format!(
                "evaluation document {document_id:?} overlaps a training document"
            )));
        }
    }
    Ok(())
}

fn document_ids(dataset: &Dataset) -> BTreeSet<String> {
    dataset
        .train()
        .iter()
        .chain(dataset.validation())
        .map(|sample| sample.document_id.clone())
        .collect()
}

struct PreparedEvaluationBatch {
    input: Tensor<2, Int>,
    target: Tensor<2, Int>,
}

struct BatchTotals {
    loss_sum: f64,
    correct_tokens: usize,
    tokens: usize,
}

pub fn evaluate_language_model_logits(
    logits: Tensor<3>,
    targets: Tensor<2, Int>,
) -> Result<EvaluationReport> {
    let totals = batch_totals(logits, targets)?;
    report_from_totals(totals.loss_sum, totals.correct_tokens, totals.tokens, 1)
}

#[derive(Debug)]
pub struct LanguageModelEvaluator {
    model: Transformer,
    config: EvaluationConfig,
}

impl LanguageModelEvaluator {
    pub fn new(model: Transformer, config: EvaluationConfig) -> Result<Self> {
        config.validate()?;
        if model.devices().is_empty() {
            return Err(MjBurnError::InvalidConfig(
                "evaluation model has no parameter device".into(),
            ));
        }
        Ok(Self { model, config })
    }

    pub fn with_tokenizer(
        model: Transformer,
        tokenizer: &Tokenizer,
        config: EvaluationConfig,
    ) -> Result<Self> {
        let evaluator = Self::new(model, config)?;
        evaluator.validate_tokenizer(tokenizer)?;
        Ok(evaluator)
    }

    pub fn from_checkpoint(
        model: Transformer,
        config: EvaluationConfig,
        directory: impl AsRef<Path>,
    ) -> Result<Self> {
        let model = load_language_model_checkpoint_model(model, directory)?;
        Self::new(model, config)
    }

    pub fn from_checkpoint_with_tokenizer(
        model: Transformer,
        tokenizer: &Tokenizer,
        config: EvaluationConfig,
        directory: impl AsRef<Path>,
    ) -> Result<Self> {
        let evaluator = Self::from_checkpoint(model, config, directory)?;
        evaluator.validate_tokenizer(tokenizer)?;
        Ok(evaluator)
    }

    pub fn config(&self) -> EvaluationConfig {
        self.config
    }

    pub fn model(&self) -> &Transformer {
        &self.model
    }

    pub fn validate_tokenizer(&self, tokenizer: &Tokenizer) -> Result<()> {
        if tokenizer.vocab_size() != self.model.vocab_size() {
            return Err(MjBurnError::InvalidConfig(format!(
                "tokenizer vocabulary size {} does not match model vocabulary size {}",
                tokenizer.vocab_size(),
                self.model.vocab_size()
            )));
        }
        Ok(())
    }

    pub fn evaluate_dataset(&self, dataset: &Dataset) -> Result<EvaluationReport> {
        let batches = dataset.batches(self.config.split, self.config.batch_size)?;
        self.evaluate_batches(&batches)
    }

    pub fn evaluate_batch(&self, batch: &NextTokenBatch) -> Result<EvaluationReport> {
        let model = self.model.clone().valid();
        let prepared = self.prepare_batch(batch)?;
        let totals = evaluate_prepared_batch(&model, &prepared)?;
        report_from_totals(totals.loss_sum, totals.correct_tokens, totals.tokens, 1)
    }

    pub fn evaluate_batches(&self, batches: &[NextTokenBatch]) -> Result<EvaluationReport> {
        if batches.is_empty() {
            return Err(MjBurnError::EmptyDataset);
        }

        let model = self.model.clone().valid();
        let mut loss_sum = 0.0;
        let mut correct_tokens = 0;
        let mut tokens = 0;

        for batch in batches {
            let prepared = self.prepare_batch(batch)?;
            let totals = evaluate_prepared_batch(&model, &prepared)?;
            loss_sum += totals.loss_sum;
            correct_tokens += totals.correct_tokens;
            tokens += totals.tokens;
        }

        report_from_totals(loss_sum, correct_tokens, tokens, batches.len())
    }

    fn prepare_batch(&self, batch: &NextTokenBatch) -> Result<PreparedEvaluationBatch> {
        let batch_size = batch.batch_size();
        if batch_size == 0 {
            return Err(MjBurnError::EmptyBatch);
        }
        if batch.input.len() != batch.target.len() {
            return Err(MjBurnError::InvalidConfig(format!(
                "evaluation batch input and target counts differ: {} and {}",
                batch.input.len(),
                batch.target.len()
            )));
        }

        let sequence_length = batch.input[0].len();
        if sequence_length == 0 {
            return Err(MjBurnError::EmptyTensor {
                context: "evaluation sequence",
            });
        }
        if sequence_length > self.model.max_seq_len() {
            return Err(MjBurnError::ContextLengthExceeded {
                requested: sequence_length,
                max: self.model.max_seq_len(),
            });
        }

        let tokens = batch_size
            .checked_mul(sequence_length)
            .ok_or_else(|| MjBurnError::InvalidConfig("evaluation token count overflow".into()))?;
        let device =
            self.model.devices().into_iter().next().ok_or_else(|| {
                MjBurnError::InvalidConfig("evaluation model has no device".into())
            })?;
        let mut inputs = Vec::with_capacity(tokens);
        let mut targets = Vec::with_capacity(tokens);

        for (input, target) in batch.input.iter().zip(batch.target.iter()) {
            if input.len() != sequence_length || target.len() != sequence_length {
                return Err(MjBurnError::InvalidConfig(
                    "evaluation batch rows must have equal sequence lengths".into(),
                ));
            }
            for &token in input {
                if token as usize >= self.model.vocab_size() {
                    return Err(MjBurnError::InvalidTokenId {
                        token: token as i64,
                        vocab_size: self.model.vocab_size(),
                    });
                }
                inputs.push(token as i64);
            }
            for &token in target {
                if token as usize >= self.model.vocab_size() {
                    return Err(MjBurnError::InvalidTokenId {
                        token: token as i64,
                        vocab_size: self.model.vocab_size(),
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

        Ok(PreparedEvaluationBatch { input, target })
    }
}

fn evaluate_prepared_batch(
    model: &Transformer,
    batch: &PreparedEvaluationBatch,
) -> Result<BatchTotals> {
    let logits = model.forward(batch.input.clone())?;
    batch_totals(logits, batch.target.clone())
}

fn batch_totals(logits: Tensor<3>, targets: Tensor<2, Int>) -> Result<BatchTotals> {
    let [batch, sequence, _vocab_size] = logits.dims();
    let tokens = batch
        .checked_mul(sequence)
        .ok_or_else(|| MjBurnError::InvalidConfig("evaluation token count overflow".into()))?;

    if !logits.clone().is_finite().all().into_scalar::<bool>() {
        return Err(MjBurnError::NonFinite {
            context: "language-model evaluation logits",
        });
    }

    let loss = causal_language_model_loss(logits.clone(), targets.clone())?;
    let loss_value = loss.into_scalar::<f32>() as f64;
    if !loss_value.is_finite() {
        return Err(MjBurnError::NonFinite {
            context: "language-model evaluation loss",
        });
    }

    let correct_tokens = logits
        .argmax(2)
        .reshape([batch, sequence])
        .equal(targets)
        .int()
        .sum()
        .into_scalar::<i64>() as usize;

    debug!(
        batch,
        sequence,
        tokens,
        correct_tokens,
        loss = loss_value,
        "language-model evaluation batch complete"
    );

    Ok(BatchTotals {
        loss_sum: loss_value * tokens as f64,
        correct_tokens,
        tokens,
    })
}

fn report_from_totals(
    loss_sum: f64,
    correct_tokens: usize,
    tokens: usize,
    batches: usize,
) -> Result<EvaluationReport> {
    if tokens == 0 {
        return Err(MjBurnError::EmptyDataset);
    }
    if correct_tokens > tokens {
        return Err(MjBurnError::InvalidConfig(
            "evaluation correct-token count exceeds token count".into(),
        ));
    }

    let mean_loss = loss_sum / tokens as f64;
    if !mean_loss.is_finite() {
        return Err(MjBurnError::NonFinite {
            context: "language-model mean evaluation loss",
        });
    }

    let token_accuracy = correct_tokens as f64 / tokens as f64;
    if !token_accuracy.is_finite() {
        return Err(MjBurnError::NonFinite {
            context: "language-model token accuracy",
        });
    }

    let report = EvaluationReport {
        mean_loss,
        perplexity: perplexity_from_loss(mean_loss),
        token_accuracy,
        tokens,
        batches,
    };
    info!(
        mean_loss = report.mean_loss,
        perplexity = report.perplexity,
        token_accuracy = report.token_accuracy,
        tokens = report.tokens,
        batches = report.batches,
        "language-model evaluation complete"
    );
    Ok(report)
}
