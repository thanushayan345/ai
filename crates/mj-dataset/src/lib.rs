//! Streaming local text dataset pipeline for MiniJarvis.
//!
//! Loads local `.txt` and `.jsonl` documents, optionally cleans and splits
//! them, tokenizes with either the character or byte-level BPE tokenizer,
//! assigns documents deterministically to train or validation splits, and emits
//! fixed-length next-token samples.

pub mod batching;
pub mod benchmark;
pub mod cleaning;
pub mod corpus;
pub mod dataset;
pub mod document;
pub mod error;
pub mod loader;
pub mod prepare;
pub mod split;
pub mod statistics;
pub mod tokenizer;

pub use batching::{batches, NextTokenBatch, NextTokenSample};
pub use benchmark::{
    BenchmarkComparison, BenchmarkConfig, BenchmarkSplitSummary, CorpusBenchmark,
    TokenizerBenchmark, BENCHMARK_REPORT_FORMAT, BENCHMARK_REPORT_VERSION,
};
pub use cleaning::{clean_text, CleaningConfig};
pub use corpus::{
    length_stats, Corpus, CorpusAudit, CorpusConfig, CorpusDocument, CorpusIssue, CorpusIssueKind,
    DuplicateGroup, LengthStats,
};
pub use dataset::{Dataset, DatasetConfig, DatasetMetadata};
pub use document::{DocumentSplitConfig, TextDocument};
pub use error::{MjDatasetError, Result};
pub use loader::{
    iter_jsonl, load_documents, load_documents_with_config, load_jsonl, load_txt, visit_documents,
    JsonlDocumentIter, LoaderConfig, TextFormat,
};
pub use prepare::{
    CorpusLanguageCategory, CorpusPreparationConfig, PreparedCorpus, PreparedCorpusStats,
    PreparedDocument, ThreeWaySplit, ThreeWaySplitConfig, TokenSplitStats,
};
pub use split::{stable_hash, DatasetSplit, SplitConfig};
pub use statistics::DatasetStatistics;
pub use tokenizer::{DatasetTokenizer, TokenizerKind};
