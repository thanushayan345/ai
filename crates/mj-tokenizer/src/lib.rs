//! Tokenizers for MiniJarvis.
//!
//! `Tokenizer` is the original character-level Tamil/English baseline. It maps
//! each Unicode scalar value to one token id and reserves ids 0 through 3 for
//! PAD, UNK, BOS, and EOS.
//!
//! `ByteBpeTokenizer` is a deterministic byte-level BPE tokenizer. It uses the
//! same special-token ids, starts the 256-byte vocabulary at id 4, and learns
//! merge rules over UTF-8 bytes without crossing document boundaries.
//!
//! `artifact` provides deterministic, checksummed, versioned serialization for
//! both tokenizer types so checkpoints can reconstruct their exact tokenizer.

pub mod artifact;
pub mod bpe;
pub mod error;
pub mod tokenizer;
pub mod vocabulary;

pub use artifact::{
    load_artifact, load_tokenizer_artifact, save_artifact, save_bpe_artifact,
    save_character_artifact, tokenizer_fingerprint_bpe, tokenizer_fingerprint_char,
    LoadedTokenizer, TokenizerArtifact, TokenizerKind, TOKENIZER_ARTIFACT_FILE,
    TOKENIZER_ARTIFACT_HEADER, TOKENIZER_ARTIFACT_VERSION,
};
pub use bpe::{
    BpeTrainConfig, ByteBpeConfig, ByteBpeTokenizer, MergeRule, BPE_FILE_HEADER, BPE_VERSION,
    BYTE_TOKEN_BASE, BYTE_VOCAB_SIZE,
};
pub use error::{MjTokenizerError, Result};
pub use tokenizer::{Tokenizer, TokenizerConfig};
pub use vocabulary::{
    SpecialTokens, Vocabulary, BOS_ID, BOS_TOKEN, EOS_ID, EOS_TOKEN, PAD_ID, PAD_TOKEN,
    SPECIAL_TOKEN_COUNT, UNK_ID, UNK_TOKEN,
};
