use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::path::Path;

use mj_dataset::{DatasetConfig, DatasetSplit, SplitConfig, TextDocument};
use mj_tokenizer::LoadedTokenizer;

use crate::bpb::{evaluate_bits_per_byte, BitsPerByteConfig, BitsPerByteReport};
use crate::error::{MjBurnError, Result};
use crate::evaluation::{EvaluationConfig, EvaluationReport, LanguageModelEvaluator};
use crate::inference::{
    GenerationConfig, GenerationStats, LanguageModelInference, SamplingStrategy,
};
use crate::lm_training::build_tokenized_dataset;
use crate::tokenizer::TokenizerIdentity;
use crate::transformer::{Transformer, TransformerConfig};

/// Thresholds used to flag repetitive or degenerate generated token sequences.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct RepetitionConfig {
    /// Minimum generated tokens before n-gram diversity thresholds are enforced.
    pub min_tokens_for_ratio: usize,
    /// Maximum allowed consecutive identical token IDs before flagging degeneracy.
    pub max_consecutive_repeat_limit: usize,
    /// Minimum allowed unique-token ratio (`unique_1grams / total_tokens`).
    pub min_distinct_1: f64,
    /// Minimum allowed unique-bigram ratio (`unique_2grams / total_2grams`).
    pub min_distinct_2: f64,
    /// Maximum allowed fraction of repeated 3-grams.
    pub max_repeated_3gram_rate: f64,
}

impl Default for RepetitionConfig {
    fn default() -> Self {
        Self {
            min_tokens_for_ratio: 6,
            max_consecutive_repeat_limit: 4,
            min_distinct_1: 0.25,
            min_distinct_2: 0.30,
            max_repeated_3gram_rate: 0.40,
        }
    }
}

impl RepetitionConfig {
    pub fn validate(&self) -> Result<()> {
        if self.max_consecutive_repeat_limit == 0 {
            return Err(MjBurnError::InvalidConfig(
                "max_consecutive_repeat_limit must be greater than zero".into(),
            ));
        }
        for (name, value) in [
            ("min_distinct_1", self.min_distinct_1),
            ("min_distinct_2", self.min_distinct_2),
            ("max_repeated_3gram_rate", self.max_repeated_3gram_rate),
        ] {
            if !value.is_finite() || !(0.0..=1.0).contains(&value) {
                return Err(MjBurnError::InvalidConfig(format!(
                    "{name} must be finite and in [0.0, 1.0], got {value}"
                )));
            }
        }
        Ok(())
    }
}

/// Repetition and degeneracy diagnostics for a generated token sequence.
#[derive(Clone, Debug, PartialEq)]
pub struct RepetitionMetrics {
    pub total_tokens: usize,
    pub unique_tokens: usize,
    pub distinct_1: f64,
    pub distinct_2: f64,
    pub max_consecutive_repeat: usize,
    pub repeated_3gram_rate: f64,
    pub is_degenerate: bool,
    pub degeneracy_reasons: Vec<String>,
}

/// Analyzes `token_ids` for repetitive or degenerate generation patterns.
pub fn analyze_repetition(
    token_ids: &[u32],
    config: &RepetitionConfig,
) -> Result<RepetitionMetrics> {
    config.validate()?;

    let total_tokens = token_ids.len();
    if total_tokens == 0 {
        return Ok(RepetitionMetrics {
            total_tokens: 0,
            unique_tokens: 0,
            distinct_1: 0.0,
            distinct_2: 0.0,
            max_consecutive_repeat: 0,
            repeated_3gram_rate: 0.0,
            is_degenerate: true,
            degeneracy_reasons: vec!["generated sequence is empty".to_string()],
        });
    }

    let unique_set: BTreeSet<u32> = token_ids.iter().copied().collect();
    let unique_tokens = unique_set.len();
    let distinct_1 = unique_tokens as f64 / total_tokens as f64;

    let mut max_consecutive_repeat = 1usize;
    let mut current_run = 1usize;
    for pair in token_ids.windows(2) {
        if pair[0] == pair[1] {
            current_run += 1;
            if current_run > max_consecutive_repeat {
                max_consecutive_repeat = current_run;
            }
        } else {
            current_run = 1;
        }
    }

    let distinct_2 = if total_tokens >= 2 {
        let total_2grams = total_tokens - 1;
        let unique_2grams: BTreeSet<(u32, u32)> =
            token_ids.windows(2).map(|w| (w[0], w[1])).collect();
        unique_2grams.len() as f64 / total_2grams as f64
    } else {
        1.0
    };

    let repeated_3gram_rate = if total_tokens >= 3 {
        let total_3grams = total_tokens - 2;
        let mut counts: BTreeMap<(u32, u32, u32), usize> = BTreeMap::new();
        for w in token_ids.windows(3) {
            *counts.entry((w[0], w[1], w[2])).or_insert(0) += 1;
        }
        let repeated_instances: usize = counts.values().filter(|&&c| c > 1).map(|&c| c - 1).sum();
        repeated_instances as f64 / total_3grams as f64
    } else {
        0.0
    };

    let mut degeneracy_reasons = Vec::new();
    if max_consecutive_repeat >= config.max_consecutive_repeat_limit {
        degeneracy_reasons.push(format!(
            "consecutive identical token run of {max_consecutive_repeat} >= {}",
            config.max_consecutive_repeat_limit
        ));
    }
    if total_tokens >= config.min_tokens_for_ratio {
        if distinct_1 < config.min_distinct_1 {
            degeneracy_reasons.push(format!(
                "distinct-1 ratio {distinct_1:.3} < {:.3}",
                config.min_distinct_1
            ));
        }
        if distinct_2 < config.min_distinct_2 {
            degeneracy_reasons.push(format!(
                "distinct-2 ratio {distinct_2:.3} < {:.3}",
                config.min_distinct_2
            ));
        }
        if repeated_3gram_rate > config.max_repeated_3gram_rate {
            degeneracy_reasons.push(format!(
                "repeated 3-gram rate {repeated_3gram_rate:.3} > {:.3}",
                config.max_repeated_3gram_rate
            ));
        }
    }

    Ok(RepetitionMetrics {
        total_tokens,
        unique_tokens,
        distinct_1,
        distinct_2,
        max_consecutive_repeat,
        repeated_3gram_rate,
        is_degenerate: !degeneracy_reasons.is_empty(),
        degeneracy_reasons,
    })
}

/// Prompt specification for generation evaluation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct EvaluationPrompt {
    pub language: String,
    pub text: String,
}

impl EvaluationPrompt {
    pub fn new(language: impl Into<String>, text: impl Into<String>) -> Self {
        Self {
            language: language.into(),
            text: text.into(),
        }
    }
}

/// Configuration for [`ModelEvaluator`].
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ModelEvaluationConfig {
    pub batch_size: usize,
    pub sequence_length: usize,
    pub stride: usize,
    pub max_new_tokens: usize,
    pub sampling: SamplingStrategy,
    pub seed: u64,
    pub compute_bpb: bool,
    pub repetition: RepetitionConfig,
}

impl Default for ModelEvaluationConfig {
    fn default() -> Self {
        Self {
            batch_size: 2,
            sequence_length: 16,
            stride: 16,
            max_new_tokens: 16,
            sampling: SamplingStrategy::Greedy,
            seed: 42,
            compute_bpb: true,
            repetition: RepetitionConfig::default(),
        }
    }
}

impl ModelEvaluationConfig {
    pub fn validate(&self) -> Result<()> {
        if self.batch_size == 0 {
            return Err(MjBurnError::InvalidConfig(
                "evaluation batch_size must be greater than zero".into(),
            ));
        }
        if self.sequence_length == 0 {
            return Err(MjBurnError::InvalidConfig(
                "evaluation sequence_length must be greater than zero".into(),
            ));
        }
        if self.stride == 0 {
            return Err(MjBurnError::InvalidConfig(
                "evaluation stride must be greater than zero".into(),
            ));
        }
        self.sampling.validate()?;
        self.repetition.validate()?;
        Ok(())
    }
}

/// Validation metrics for a single held-out subset (e.g. Tamil, English, or Overall).
#[derive(Clone, Debug, PartialEq)]
pub struct SubsetEvaluationReport {
    pub label: String,
    pub documents: usize,
    pub loss_report: EvaluationReport,
    pub bpb_report: Option<BitsPerByteReport>,
}

/// Generation and repetition evaluation result for one prompt.
#[derive(Clone, Debug, PartialEq)]
pub struct PromptGenerationEval {
    pub language: String,
    pub prompt: String,
    pub generated_text: String,
    pub stats: GenerationStats,
    pub repetition: RepetitionMetrics,
}

/// Aggregated generation throughput and degeneracy summary across prompts.
#[derive(Clone, Debug, PartialEq)]
pub struct GenerationEvalSummary {
    pub prompts_evaluated: usize,
    pub total_generated_tokens: usize,
    pub total_generation_seconds: f64,
    pub mean_tokens_per_second: f64,
    pub degenerate_outputs: usize,
    pub prompt_results: Vec<PromptGenerationEval>,
}

/// Complete Part 8 evaluation report for a checkpoint or model + tokenizer.
#[derive(Clone, Debug, PartialEq)]
pub struct ModelEvaluationReport {
    pub tokenizer_identity: TokenizerIdentity,
    pub model_config: TransformerConfig,
    pub tamil: Option<SubsetEvaluationReport>,
    pub english: Option<SubsetEvaluationReport>,
    pub overall: SubsetEvaluationReport,
    pub generation: Option<GenerationEvalSummary>,
}

impl ModelEvaluationReport {
    /// Formats a concise human-readable evaluation summary.
    pub fn render_summary(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "=== MiniJarvis Model Evaluation Report ===");
        let _ = writeln!(
            out,
            "Model:     vocab={}, d_model={}, layers={}, heads={}, d_ff={}, max_seq_len={}",
            self.model_config.vocab_size,
            self.model_config.d_model,
            self.model_config.n_layers,
            self.model_config.n_heads,
            self.model_config.d_ff,
            self.model_config.max_seq_len
        );
        let _ = writeln!(
            out,
            "Tokenizer: {} (vocab={}, fingerprint={})",
            self.tokenizer_identity.kind.as_str(),
            self.tokenizer_identity.vocab_size,
            self.tokenizer_identity.fingerprint
        );

        for subset in [&self.tamil, &self.english]
            .into_iter()
            .flatten()
            .chain(std::iter::once(&self.overall))
        {
            let ppl = subset
                .loss_report
                .perplexity
                .map(|v| format!("{v:.4}"))
                .unwrap_or_else(|| "overflow".to_string());
            let bpb = subset
                .bpb_report
                .as_ref()
                .map(|r| format!("{:.4}", r.bits_per_byte))
                .unwrap_or_else(|| "n/a".to_string());
            let _ = writeln!(
                out,
                "[{:<7}] docs={}, tokens={}, batches={}, loss={:.4}, ppl={}, acc={:.2}%, bpb={}",
                subset.label,
                subset.documents,
                subset.loss_report.tokens,
                subset.loss_report.batches,
                subset.loss_report.mean_loss,
                ppl,
                subset.loss_report.token_accuracy * 100.0,
                bpb
            );
        }

        if let Some(gen) = &self.generation {
            let _ = writeln!(
                out,
                "[gen    ] prompts={}, total_tokens={}, total_time={:.4}s, throughput={:.2} tok/s, degenerate={}/{}",
                gen.prompts_evaluated,
                gen.total_generated_tokens,
                gen.total_generation_seconds,
                gen.mean_tokens_per_second,
                gen.degenerate_outputs,
                gen.prompts_evaluated
            );
            for item in &gen.prompt_results {
                let _ = writeln!(
                    out,
                    "  - ({}) prompt={:?} -> gen={:?} [{} tok, {:.2} tok/s, d1={:.2}, d2={:.2}, degenerate={}]",
                    item.language,
                    item.prompt,
                    item.generated_text,
                    item.stats.generated_tokens,
                    item.stats.tokens_per_second,
                    item.repetition.distinct_1,
                    item.repetition.distinct_2,
                    item.repetition.is_degenerate
                );
            }
        }

        out
    }
}

/// Evaluates a MiniJarvis checkpoint or `(Transformer, LoadedTokenizer)` on
/// held-out Tamil/English validation data and autoregressive generation.
#[derive(Clone, Debug)]
pub struct ModelEvaluator {
    inference: LanguageModelInference,
}

impl ModelEvaluator {
    /// Loads a v2 checkpoint directory read-only (verifying metadata and
    /// `tokenizer/artifact.txt`) without mutating the checkpoint.
    pub fn from_checkpoint(checkpoint_dir: impl AsRef<Path>) -> Result<Self> {
        let inference = LanguageModelInference::load(checkpoint_dir)?;
        Ok(Self { inference })
    }

    /// Loads a validated checkpoint on the caller's inference device.
    pub fn from_checkpoint_on_device(
        checkpoint_dir: impl AsRef<Path>,
        device: &burn::prelude::Device,
    ) -> Result<Self> {
        LanguageModelInference::load_on_device(checkpoint_dir, device).map(Self::from_inference)
    }

    /// Creates an evaluator from an existing [`LanguageModelInference`] instance.
    pub fn from_inference(inference: LanguageModelInference) -> Self {
        Self { inference }
    }

    /// Creates an evaluator from a [`Transformer`] and [`LoadedTokenizer`].
    pub fn from_parts(model: Transformer, tokenizer: LoadedTokenizer) -> Result<Self> {
        let inference = LanguageModelInference::from_parts(model, tokenizer)?;
        Ok(Self { inference })
    }

    pub fn inference(&self) -> &LanguageModelInference {
        &self.inference
    }

    /// Runs held-out validation evaluation across `tamil_docs` and `english_docs`
    /// plus generation/repetition evaluation on `prompts`.
    pub fn evaluate(
        &self,
        tamil_docs: &[TextDocument],
        english_docs: &[TextDocument],
        prompts: &[EvaluationPrompt],
        config: &ModelEvaluationConfig,
    ) -> Result<ModelEvaluationReport> {
        config.validate()?;
        if tamil_docs.is_empty() && english_docs.is_empty() {
            return Err(MjBurnError::EmptyDataset);
        }

        let tamil = if tamil_docs.is_empty() {
            None
        } else {
            Some(self.evaluate_subset("tamil", tamil_docs, config)?)
        };
        let english = if english_docs.is_empty() {
            None
        } else {
            Some(self.evaluate_subset("english", english_docs, config)?)
        };

        let mut all_docs = Vec::with_capacity(tamil_docs.len() + english_docs.len());
        all_docs.extend(tamil_docs.iter().cloned());
        all_docs.extend(english_docs.iter().cloned());
        let overall = self.evaluate_subset("overall", &all_docs, config)?;

        let generation = if prompts.is_empty() || config.max_new_tokens == 0 {
            None
        } else {
            Some(self.evaluate_generation(prompts, config)?)
        };

        Ok(ModelEvaluationReport {
            tokenizer_identity: self.inference.identity(),
            model_config: self.inference.model().config(),
            tamil,
            english,
            overall,
            generation,
        })
    }

    /// Evaluates one supplied corpus and optional generation prompts.
    pub fn evaluate_documents(
        &self,
        documents: &[TextDocument],
        prompts: &[EvaluationPrompt],
        config: &ModelEvaluationConfig,
    ) -> Result<(SubsetEvaluationReport, Option<GenerationEvalSummary>)> {
        config.validate()?;
        let overall = self.evaluate_subset("overall", documents, config)?;
        let generation = if prompts.is_empty() || config.max_new_tokens == 0 {
            None
        } else {
            Some(self.evaluate_generation(prompts, config)?)
        };
        Ok((overall, generation))
    }

    fn evaluate_subset(
        &self,
        label: &str,
        documents: &[TextDocument],
        config: &ModelEvaluationConfig,
    ) -> Result<SubsetEvaluationReport> {
        let seq_len = config.sequence_length.min(self.inference.max_seq_len());
        let stride = config.stride.min(seq_len).max(1);
        let dataset_cfg = DatasetConfig::new(seq_len)
            .with_stride(stride)
            .with_split(SplitConfig::new(1.0, config.seed));

        let dataset = build_tokenized_dataset(self.inference.tokenizer(), documents, &dataset_cfg)?;
        let evaluator = LanguageModelEvaluator::new(
            self.inference.model().clone(),
            EvaluationConfig::new(config.batch_size).with_split(DatasetSplit::Validation),
        )?;
        let loss_report = evaluator.evaluate_dataset(&dataset)?;

        let bpb_report = if config.compute_bpb {
            let texts: Vec<&str> = documents.iter().map(|d| d.text()).collect();
            let bpb_cfg = BitsPerByteConfig::new(seq_len);
            match evaluate_bits_per_byte(
                self.inference.model(),
                self.inference.tokenizer(),
                &texts,
                bpb_cfg,
            ) {
                Ok(report) => Some(report),
                Err(MjBurnError::ByteAccounting(_)) => None,
                Err(err) => return Err(err),
            }
        } else {
            None
        };

        Ok(SubsetEvaluationReport {
            label: label.to_string(),
            documents: documents.len(),
            loss_report,
            bpb_report,
        })
    }

    fn evaluate_generation(
        &self,
        prompts: &[EvaluationPrompt],
        config: &ModelEvaluationConfig,
    ) -> Result<GenerationEvalSummary> {
        let mut prompt_results = Vec::with_capacity(prompts.len());
        let mut total_generated_tokens = 0usize;
        let mut total_generation_seconds = 0.0f64;
        let mut degenerate_outputs = 0usize;

        for (index, prompt) in prompts.iter().enumerate() {
            let gen_cfg = GenerationConfig::new(config.max_new_tokens)
                .with_sampling(config.sampling)
                .with_seed(config.seed.wrapping_add(index as u64));
            let output = self.inference.generate(&prompt.text, &gen_cfg)?;
            let repetition = analyze_repetition(&output.generated_token_ids, &config.repetition)?;
            if repetition.is_degenerate {
                degenerate_outputs += 1;
            }
            total_generated_tokens += output.stats.generated_tokens;
            total_generation_seconds += output.stats.total_seconds;
            prompt_results.push(PromptGenerationEval {
                language: prompt.language.clone(),
                prompt: prompt.text.clone(),
                generated_text: output.generated_text,
                stats: output.stats,
                repetition,
            });
        }

        let mean_tokens_per_second = if total_generation_seconds > 0.0 {
            total_generated_tokens as f64 / total_generation_seconds
        } else {
            0.0
        };

        Ok(GenerationEvalSummary {
            prompts_evaluated: prompt_results.len(),
            total_generated_tokens,
            total_generation_seconds,
            mean_tokens_per_second,
            degenerate_outputs,
            prompt_results,
        })
    }
}
