use std::io;
use std::path::PathBuf;

use thiserror::Error;

#[derive(Debug, Error)]
pub enum MjTokenizerError {
    #[error("failed to {operation} {path}: {source}")]
    Io {
        operation: &'static str,
        path: PathBuf,
        #[source]
        source: io::Error,
    },

    #[error("invalid tokenizer file {path} at line {line}: {message}")]
    InvalidFormat {
        path: PathBuf,
        line: usize,
        message: String,
    },

    #[error("unsupported tokenizer artifact version {version}, expected {expected}")]
    UnsupportedArtifactVersion { version: u32, expected: u32 },

    #[error("corrupted tokenizer artifact: {message}")]
    CorruptedArtifact { message: String },

    #[error("invalid tokenizer artifact: {message}")]
    InvalidArtifact { message: String },

    #[error("token id {id} is outside vocabulary size {vocab_size}")]
    InvalidTokenId { id: u32, vocab_size: usize },

    #[error("invalid tokenizer configuration: {0}")]
    InvalidConfig(String),

    #[error("decoded bytes are not valid UTF-8: {message}")]
    InvalidUtf8 { message: String },
}

pub type Result<T> = std::result::Result<T, MjTokenizerError>;
