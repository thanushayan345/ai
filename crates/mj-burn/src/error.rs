//! Error types for the Burn-backed implementation.

use std::path::PathBuf;
use thiserror::Error;

/// Errors produced before or while executing a Burn model.
#[derive(Debug, Error)]
pub enum MjBurnError {
    #[error("invalid model configuration: {0}")]
    InvalidConfig(String),

    #[error("expected input width {expected}, got {actual}")]
    InputWidthMismatch { expected: usize, actual: usize },

    #[error("input batch must contain at least one row")]
    EmptyBatch,

    #[error("{context} must contain at least one element")]
    EmptyTensor { context: &'static str },

    #[error("{context} shape mismatch: expected {expected:?}, got {actual:?}")]
    ShapeMismatch {
        context: &'static str,
        expected: Vec<usize>,
        actual: Vec<usize>,
    },

    #[error("training data must contain at least one batch")]
    EmptyDataset,

    #[error("token id {token} is outside vocabulary size {vocab_size}")]
    InvalidTokenId { token: i64, vocab_size: usize },

    #[error("sequence length {requested} exceeds maximum context length {max}")]
    ContextLengthExceeded { requested: usize, max: usize },

    #[error("checkpoint {operation} failed at {path}: {message}")]
    Checkpoint {
        operation: &'static str,
        path: PathBuf,
        message: String,
    },

    #[error("checkpoint tokenizer mismatch: {0}")]
    TokenizerMismatch(String),

    #[error("failed to read tensor data: {0}")]
    TensorData(String),

    #[error("non-finite numerical value in {context}")]
    NonFinite { context: &'static str },

    #[error("tokenizer byte accounting error: {0}")]
    ByteAccounting(String),

    #[error("tokenizer error: {0}")]
    Tokenizer(#[from] mj_tokenizer::MjTokenizerError),

    #[error("dataset error: {0}")]
    Dataset(#[from] mj_dataset::MjDatasetError),
}

/// Convenient result alias for this crate.
pub type Result<T> = std::result::Result<T, MjBurnError>;
