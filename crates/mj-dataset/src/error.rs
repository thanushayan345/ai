use std::io;
use std::path::PathBuf;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum MjDatasetError {
    #[error("failed to {operation} {path}: {source}")]
    Io {
        operation: &'static str,
        path: PathBuf,
        #[source]
        source: io::Error,
    },

    #[error("unsupported dataset file format for {path}; expected .txt or .jsonl")]
    UnsupportedFormat { path: PathBuf },

    #[error("invalid UTF-8 in {path} at line {line}, byte offset {valid_up_to}")]
    InvalidUtf8 {
        path: PathBuf,
        line: usize,
        valid_up_to: usize,
    },

    #[error("invalid JSONL record in {path} at line {line}: {message}")]
    InvalidJson {
        path: PathBuf,
        line: usize,
        message: String,
    },

    #[error("JSONL record in {path} at line {line} does not contain text field {field:?}")]
    MissingTextField {
        path: PathBuf,
        line: usize,
        field: String,
    },

    #[error("JSONL text field {field:?} in {path} at line {line} must be a string, got {actual}")]
    NonStringTextField {
        path: PathBuf,
        line: usize,
        field: String,
        actual: &'static str,
    },

    #[error("invalid dataset configuration: {message}")]
    InvalidConfig { message: String },

    #[error(
        "token id {token_id} is outside tokenizer vocabulary size {vocab_size} in document {document_id:?}"
    )]
    InvalidTokenId {
        token_id: u32,
        vocab_size: usize,
        document_id: String,
    },

    #[error("tokenizer error: {source}")]
    Tokenizer {
        #[from]
        source: mj_tokenizer::MjTokenizerError,
    },
}

pub type Result<T> = std::result::Result<T, MjDatasetError>;
