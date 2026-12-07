//! Reproducible character vs byte-BPE corpus benchmark.

use std::collections::BTreeSet;
use std::fs;
use std::path::Path;
use std::time::Instant;

use mj_tokenizer::{BpeTrainConfig, ByteBpeTokenizer, Tokenizer};
use serde_json::{json, Value};

use crate::corpus::{length_stats, Corpus, CorpusAudit, CorpusConfig, CorpusIssue, LengthStats};
use crate::dataset::{Dataset, DatasetConfig};
use crate::error::{MjDatasetError, Result};
use crate::split::DatasetSplit;
use crate::tokenizer::{DatasetTokenizer, TokenizerKind};

pub const BENCHMARK_REPORT_FORMAT: &str = "minijarvis-corpus-tokenizer-benchmark";
pub const BENCHMARK_REPORT_VERSION: u32 = 1;

#[derive(Clone, Debug, PartialEq)]
pub struct BenchmarkConfig {
    pub sequence_length: usize,
    pub stride: usize,
    pub bpe_target_vocab_size: usize,
    pub bpe_min_pair_frequency: usize,
}

impl BenchmarkConfig {
    pub fn new(sequence_length: usize, stride: usize) -> Self {
        Self {
            sequence_length,
            stride,
            bpe_target_vocab_size: 512,
            bpe_min_pair_frequency: 2,
        }
    }

    pub const fn with_bpe_target_vocab_size(mut self, target_vocab_size: usize) -> Self {
        self.bpe_target_vocab_size = target_vocab_size;
        self
    }

    pub const fn with_bpe_min_pair_frequency(mut self, min_pair_frequency: usize) -> Self {
        self.bpe_min_pair_frequency = min_pair_frequency;
        self
    }

    pub fn validate(&self) -> Result<()> {
        if self.sequence_length == 0 {
            return Err(MjDatasetError::InvalidConfig {
                message: "benchmark sequence_length must be greater than zero".to_string(),
            });
        }
        if self.stride == 0 {
            return Err(MjDatasetError::InvalidConfig {
                message: "benchmark stride must be greater than zero".to_string(),
            });
        }
        let minimum_bpe_vocab = 260;
        if self.bpe_target_vocab_size < minimum_bpe_vocab {
            return Err(MjDatasetError::InvalidConfig {
                message: format!(
                    "benchmark bpe_target_vocab_size must be at least {minimum_bpe_vocab}, got {}",
                    self.bpe_target_vocab_size
                ),
            });
        }
        if self.bpe_min_pair_frequency == 0 {
            return Err(MjDatasetError::InvalidConfig {
                message: "benchmark bpe_min_pair_frequency must be greater than zero".to_string(),
            });
        }
        Ok(())
    }
}

impl Default for BenchmarkConfig {
    fn default() -> Self {
        Self::new(8, 4)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct BenchmarkSplitSummary {
    pub validation_fraction: f64,
    pub seed: u64,
    pub train_documents: usize,
    pub validation_documents: usize,
    pub train_utf8_bytes: usize,
    pub validation_utf8_bytes: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct TokenizerBenchmark {
    pub kind: TokenizerKind,
    pub vocab_size: usize,
    pub merge_count: Option<usize>,
    pub training_time_seconds: f64,
    pub dataset_construction_time_seconds: f64,
    pub documents: usize,
    pub train_documents: usize,
    pub validation_documents: usize,
    pub utf8_bytes: usize,
    pub train_utf8_bytes: usize,
    pub validation_utf8_bytes: usize,
    pub tokens: usize,
    pub train_tokens: usize,
    pub validation_tokens: usize,
    pub average_tokens_per_document: f64,
    pub token_lengths: LengthStats,
    pub samples: usize,
    pub train_samples: usize,
    pub validation_samples: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct BenchmarkComparison {
    pub character_tokens: usize,
    pub byte_bpe_tokens: usize,
    pub character_to_bpe_token_ratio: f64,
    pub bpe_token_reduction_fraction: f64,
    pub utf8_bytes_per_character_token: f64,
    pub utf8_bytes_per_bpe_token: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct CorpusBenchmark {
    pub corpus_label: String,
    pub demonstration_only: bool,
    pub config: BenchmarkConfig,
    pub corpus_config: CorpusConfig,
    pub corpus: CorpusAudit,
    pub issues: Vec<CorpusIssue>,
    pub split: BenchmarkSplitSummary,
    pub character: TokenizerBenchmark,
    pub byte_bpe: TokenizerBenchmark,
    pub comparison: BenchmarkComparison,
    pub peak_rss_kb: Option<u64>,
    pub tokenized_samples_held_in_memory: bool,
    pub train_validation_document_ids_disjoint: bool,
    pub duplicate_groups_kept_together: bool,
}

impl CorpusBenchmark {
    pub fn run(
        corpus: &Corpus,
        config: BenchmarkConfig,
        corpus_label: impl Into<String>,
        demonstration_only: bool,
    ) -> Result<Self> {
        config.validate()?;

        let training_texts = corpus.training_texts().collect::<Vec<_>>();
        let character_start = Instant::now();
        let character_tokenizer = Tokenizer::build_from_texts(training_texts.iter().copied());
        let character_training_time = character_start.elapsed().as_secs_f64();

        let bpe_start = Instant::now();
        let bpe_tokenizer = ByteBpeTokenizer::train(
            training_texts.iter().copied(),
            BpeTrainConfig::new(config.bpe_target_vocab_size)
                .with_min_pair_frequency(config.bpe_min_pair_frequency),
        )?;
        let bpe_training_time = bpe_start.elapsed().as_secs_f64();

        let character = measure_tokenizer(
            &character_tokenizer,
            corpus,
            &config,
            character_training_time,
            None,
        )?;
        let byte_bpe = measure_tokenizer(
            &bpe_tokenizer,
            corpus,
            &config,
            bpe_training_time,
            Some(bpe_tokenizer.merges().len()),
        )?;

        let train_ids = corpus
            .train_documents()
            .map(|document| document.id())
            .collect::<BTreeSet<_>>();
        let validation_ids = corpus
            .validation_documents()
            .map(|document| document.id())
            .collect::<BTreeSet<_>>();
        let train_validation_document_ids_disjoint = train_ids.is_disjoint(&validation_ids);
        let duplicate_groups_kept_together = corpus.duplicate_groups().iter().all(|group| {
            group
                .members()
                .iter()
                .all(|&member| corpus.documents()[member].split() == group.split())
        });

        let train_utf8_bytes = corpus
            .train_documents()
            .map(|document| document.text().len())
            .sum();
        let validation_utf8_bytes = corpus
            .validation_documents()
            .map(|document| document.text().len())
            .sum();

        let split = BenchmarkSplitSummary {
            validation_fraction: corpus.config().split.validation_fraction,
            seed: corpus.config().split.seed,
            train_documents: corpus.train_documents().count(),
            validation_documents: corpus.validation_documents().count(),
            train_utf8_bytes,
            validation_utf8_bytes,
        };

        let comparison = compare_tokenizers(&character, &byte_bpe);

        Ok(Self {
            corpus_label: corpus_label.into(),
            demonstration_only,
            config,
            corpus_config: corpus.config().clone(),
            corpus: corpus.audit().clone(),
            issues: corpus.issues().to_vec(),
            split,
            character,
            byte_bpe,
            comparison,
            peak_rss_kb: peak_rss_kb(),
            tokenized_samples_held_in_memory: true,
            train_validation_document_ids_disjoint,
            duplicate_groups_kept_together,
        })
    }

    pub fn to_json_value(&self) -> Value {
        json!({
            "format": BENCHMARK_REPORT_FORMAT,
            "version": BENCHMARK_REPORT_VERSION,
            "demonstration_only": self.demonstration_only,
            "corpus_label": self.corpus_label,
            "configuration": {
                "sequence_length": self.config.sequence_length,
                "stride": self.config.stride,
                "bpe_target_vocab_size": self.config.bpe_target_vocab_size,
                "bpe_min_pair_frequency": self.config.bpe_min_pair_frequency,
                "validation_fraction": self.corpus_config.split.validation_fraction,
                "split_seed": self.corpus_config.split.seed,
                "loader_text_field": self.corpus_config.loader.text_field,
                "cleaning": cleaning_json(&self.corpus_config),
                "document_split": {
                    "enabled": self.corpus_config.document_split.separator.is_some(),
                    "separator": self.corpus_config.document_split.separator,
                    "min_chars": self.corpus_config.document_split.min_chars,
                },
            },
            "corpus": corpus_json(&self.corpus, &self.issues),
            "split": {
                "validation_fraction": self.split.validation_fraction,
                "seed": self.split.seed,
                "train_documents": self.split.train_documents,
                "validation_documents": self.split.validation_documents,
                "train_utf8_bytes": self.split.train_utf8_bytes,
                "validation_utf8_bytes": self.split.validation_utf8_bytes,
            },
            "tokenizers": {
                "character": tokenizer_json(&self.character),
                "byte_bpe": tokenizer_json(&self.byte_bpe),
            },
            "comparison": {
                "character_tokens": self.comparison.character_tokens,
                "byte_bpe_tokens": self.comparison.byte_bpe_tokens,
                "character_to_bpe_token_ratio": self.comparison.character_to_bpe_token_ratio,
                "bpe_token_reduction_fraction": self.comparison.bpe_token_reduction_fraction,
                "utf8_bytes_per_character_token": self.comparison.utf8_bytes_per_character_token,
                "utf8_bytes_per_bpe_token": self.comparison.utf8_bytes_per_bpe_token,
            },
            "verification": {
                "train_validation_document_ids_disjoint": self.train_validation_document_ids_disjoint,
                "duplicate_groups_kept_together": self.duplicate_groups_kept_together,
                "valid_token_ids_checked": true,
                "dataset_samples_aligned_checked": true,
            },
            "memory": {
                "peak_rss_kb": self.peak_rss_kb,
                "tokenized_samples_held_in_memory": self.tokenized_samples_held_in_memory,
            },
        })
    }

    pub fn to_json_string(&self) -> Result<String> {
        serde_json::to_string_pretty(&self.to_json_value()).map_err(|error| {
            MjDatasetError::InvalidConfig {
                message: format!("failed to serialize corpus benchmark report: {error}"),
            }
        })
    }

    pub fn write_json(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let contents = self.to_json_string()?;
        if let Some(parent) = path.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent).map_err(|source| MjDatasetError::Io {
                    operation: "create benchmark report directory",
                    path: parent.to_path_buf(),
                    source,
                })?;
            }
        }
        fs::write(path, contents).map_err(|source| MjDatasetError::Io {
            operation: "write benchmark report",
            path: path.to_path_buf(),
            source,
        })
    }
}

fn measure_tokenizer(
    tokenizer: &dyn DatasetTokenizer,
    corpus: &Corpus,
    config: &BenchmarkConfig,
    training_time_seconds: f64,
    merge_count: Option<usize>,
) -> Result<TokenizerBenchmark> {
    let mut token_lengths = Vec::with_capacity(corpus.documents().len());
    let mut utf8_bytes = 0;
    let mut train_utf8_bytes = 0;
    let mut validation_utf8_bytes = 0;
    let mut tokens = 0;
    let mut train_tokens = 0;
    let mut validation_tokens = 0;
    let mut train_documents = 0;
    let mut validation_documents = 0;

    for document in corpus.documents() {
        let encoded = tokenizer.encode(document.text());
        let token_count = encoded.len();
        token_lengths.push(token_count);
        tokens += token_count;
        utf8_bytes += document.text().len();

        match document.split() {
            DatasetSplit::Train => {
                train_documents += 1;
                train_tokens += token_count;
                train_utf8_bytes += document.text().len();
            }
            DatasetSplit::Validation => {
                validation_documents += 1;
                validation_tokens += token_count;
                validation_utf8_bytes += document.text().len();
            }
        }
    }

    let dataset_config = DatasetConfig::new(config.sequence_length)
        .with_stride(config.stride)
        .with_split(corpus.config().split.clone());
    let dataset_start = Instant::now();
    let dataset = Dataset::from_assigned_document_refs_with_tokenizer(
        corpus
            .documents()
            .iter()
            .map(|document| (document.document(), document.split())),
        tokenizer,
        &dataset_config,
    )?;
    let dataset_construction_time_seconds = dataset_start.elapsed().as_secs_f64();
    let statistics = dataset.statistics();

    if statistics.token_count != tokens
        || statistics.train_tokens != train_tokens
        || statistics.validation_tokens != validation_tokens
    {
        return Err(MjDatasetError::InvalidConfig {
            message: format!(
                "benchmark token accounting mismatch for {}: encoded {}/{}/{}, dataset {}/{}/{}",
                tokenizer.kind(),
                tokens,
                train_tokens,
                validation_tokens,
                statistics.token_count,
                statistics.train_tokens,
                statistics.validation_tokens
            ),
        });
    }

    for sample in dataset.train().iter().chain(dataset.validation()) {
        if !sample
            .input
            .iter()
            .chain(sample.target.iter())
            .all(|&id| (id as usize) < tokenizer.vocab_size())
        {
            return Err(MjDatasetError::InvalidTokenId {
                token_id: *sample
                    .input
                    .iter()
                    .chain(sample.target.iter())
                    .find(|&&id| (id as usize) >= tokenizer.vocab_size())
                    .unwrap_or(&0),
                vocab_size: tokenizer.vocab_size(),
                document_id: sample.document_id.clone(),
            });
        }
        if sample.input[1..] != sample.target[..sample.input.len() - 1] {
            return Err(MjDatasetError::InvalidConfig {
                message: format!(
                    "benchmark produced an unaligned next-token sample for document {:?}",
                    sample.document_id
                ),
            });
        }
    }

    let documents = corpus.documents().len();
    let average_tokens_per_document = if documents == 0 {
        0.0
    } else {
        tokens as f64 / documents as f64
    };

    Ok(TokenizerBenchmark {
        kind: tokenizer.kind(),
        vocab_size: tokenizer.vocab_size(),
        merge_count,
        training_time_seconds,
        dataset_construction_time_seconds,
        documents,
        train_documents,
        validation_documents,
        utf8_bytes,
        train_utf8_bytes,
        validation_utf8_bytes,
        tokens,
        train_tokens,
        validation_tokens,
        average_tokens_per_document,
        token_lengths: length_stats(&token_lengths),
        samples: statistics.total_sequences(),
        train_samples: statistics.train_sequences,
        validation_samples: statistics.validation_sequences,
    })
}

fn compare_tokenizers(
    character: &TokenizerBenchmark,
    byte_bpe: &TokenizerBenchmark,
) -> BenchmarkComparison {
    let character_tokens = character.tokens;
    let byte_bpe_tokens = byte_bpe.tokens;
    let character_to_bpe_token_ratio = ratio(character_tokens as f64, byte_bpe_tokens as f64);
    let bpe_token_reduction_fraction = ratio(
        character_tokens as f64 - byte_bpe_tokens as f64,
        character_tokens as f64,
    );
    let utf8_bytes_per_character_token =
        ratio(character.utf8_bytes as f64, character_tokens as f64);
    let utf8_bytes_per_bpe_token = ratio(byte_bpe.utf8_bytes as f64, byte_bpe_tokens as f64);

    BenchmarkComparison {
        character_tokens,
        byte_bpe_tokens,
        character_to_bpe_token_ratio,
        bpe_token_reduction_fraction,
        utf8_bytes_per_character_token,
        utf8_bytes_per_bpe_token,
    }
}

fn ratio(numerator: f64, denominator: f64) -> f64 {
    if denominator == 0.0 || !denominator.is_finite() {
        0.0
    } else {
        numerator / denominator
    }
}

fn cleaning_json(config: &CorpusConfig) -> Value {
    json!({
        "normalize_line_endings": config.cleaning.normalize_line_endings,
        "remove_control_chars": config.cleaning.remove_control_chars,
        "collapse_whitespace": config.cleaning.collapse_whitespace,
        "trim": config.cleaning.trim,
    })
}

fn corpus_json(audit: &CorpusAudit, issues: &[CorpusIssue]) -> Value {
    json!({
        "input_files": audit.input_files,
        "source_documents": audit.source_documents,
        "documents": audit.documents,
        "original_utf8_bytes": audit.original_utf8_bytes,
        "cleaned_utf8_bytes": audit.cleaned_utf8_bytes,
        "empty_documents": audit.empty_documents,
        "whitespace_only_documents": audit.whitespace_only_documents,
        "original_empty_documents": audit.original_empty_documents,
        "original_whitespace_only_documents": audit.original_whitespace_only_documents,
        "duplicate_documents": audit.duplicate_documents,
        "documents_in_duplicate_groups": audit.documents_in_duplicate_groups,
        "duplicate_groups": audit.duplicate_groups,
        "duplicate_groups_spanning_naive_split": audit.duplicate_groups_spanning_naive_split,
        "duplicate_documents_spanning_naive_split": audit.duplicate_documents_spanning_naive_split,
        "duplicate_documents_crossing_final_split": audit.duplicate_documents_crossing_final_split,
        "invalid_records": audit.invalid_records,
        "lengths": length_json(&audit.lengths),
        "tamil_codepoints": audit.tamil_codepoints,
        "latin_codepoints": audit.latin_codepoints,
        "digit_codepoints": audit.digit_codepoints,
        "punctuation_codepoints": audit.punctuation_codepoints,
        "whitespace_codepoints": audit.whitespace_codepoints,
        "other_codepoints": audit.other_codepoints,
        "documents_with_tamil": audit.documents_with_tamil,
        "documents_with_latin": audit.documents_with_latin,
        "mixed_tamil_latin_documents": audit.mixed_tamil_latin_documents,
        "issues": issues.iter().map(issue_json).collect::<Vec<_>>(),
    })
}

fn issue_json(issue: &CorpusIssue) -> Value {
    json!({
        "kind": issue.kind.as_str(),
        "path": issue.path.display().to_string(),
        "line": issue.line,
        "message": issue.message,
    })
}

fn length_json(stats: &LengthStats) -> Value {
    json!({
        "unit": "unicode_scalar_values",
        "count": stats.count,
        "total": stats.total,
        "average": stats.average,
        "min": stats.min,
        "median": stats.median,
        "p90": stats.p90,
        "p99": stats.p99,
        "max": stats.max,
    })
}

fn tokenizer_json(benchmark: &TokenizerBenchmark) -> Value {
    json!({
        "kind": benchmark.kind.as_str(),
        "vocab_size": benchmark.vocab_size,
        "merge_count": benchmark.merge_count,
        "training_time_seconds": benchmark.training_time_seconds,
        "dataset_construction_time_seconds": benchmark.dataset_construction_time_seconds,
        "documents": benchmark.documents,
        "train_documents": benchmark.train_documents,
        "validation_documents": benchmark.validation_documents,
        "utf8_bytes": benchmark.utf8_bytes,
        "train_utf8_bytes": benchmark.train_utf8_bytes,
        "validation_utf8_bytes": benchmark.validation_utf8_bytes,
        "tokens": benchmark.tokens,
        "train_tokens": benchmark.train_tokens,
        "validation_tokens": benchmark.validation_tokens,
        "average_tokens_per_document": benchmark.average_tokens_per_document,
        "token_lengths": length_json(&benchmark.token_lengths),
        "samples": benchmark.samples,
        "train_samples": benchmark.train_samples,
        "validation_samples": benchmark.validation_samples,
        "tokenized_samples_held_in_memory": true,
    })
}

pub fn peak_rss_kb() -> Option<u64> {
    let status = fs::read_to_string("/proc/self/status").ok()?;
    status.lines().find_map(|line| {
        line.strip_prefix("VmHWM:")
            .and_then(|value| value.split_whitespace().next())
            .and_then(|value| value.parse::<u64>().ok())
    })
}
