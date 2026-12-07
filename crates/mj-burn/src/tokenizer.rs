use std::fmt;

use crate::error::{MjBurnError, Result};
use mj_dataset::TokenizerKind;
use mj_tokenizer::{
    tokenizer_fingerprint_bpe, tokenizer_fingerprint_char, ByteBpeConfig, ByteBpeTokenizer,
    LoadedTokenizer, SpecialTokens, Tokenizer, TokenizerArtifact, TokenizerConfig,
    TokenizerKind as ArtifactTokenizerKind,
};

/// A stable, content-derived identity for a tokenizer configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TokenizerFingerprint(pub u64);

impl TokenizerFingerprint {
    pub const fn value(self) -> u64 {
        self.0
    }
}

impl fmt::Display for TokenizerFingerprint {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{:016x}", self.0)
    }
}

/// Identity of a tokenizer, recorded in language-model checkpoints.
///
/// The fingerprint is content-derived, so two tokenizers with the same kind and
/// vocabulary size but different characters or merge rules are distinguishable.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct TokenizerIdentity {
    pub kind: TokenizerKind,
    pub vocab_size: usize,
    pub fingerprint: TokenizerFingerprint,
}

impl TokenizerIdentity {
    pub fn of(tokenizer: &dyn LanguageModelTokenizer) -> Self {
        Self {
            kind: tokenizer.kind(),
            vocab_size: tokenizer.vocab_size(),
            fingerprint: tokenizer.fingerprint(),
        }
    }

    /// Checks kind, vocabulary size and fingerprint against another identity.
    ///
    /// Kind is checked first because a character tokenizer and a byte-BPE
    /// tokenizer can, in principle, share a vocabulary size.
    pub fn ensure_matches(&self, other: &Self) -> Result<()> {
        if self.kind != other.kind {
            return Err(MjBurnError::TokenizerMismatch(format!(
                "tokenizer kind {} does not match checkpoint kind {}",
                other.kind, self.kind
            )));
        }
        if self.vocab_size != other.vocab_size {
            return Err(MjBurnError::TokenizerMismatch(format!(
                "tokenizer vocabulary size {} does not match checkpoint vocabulary size {}",
                other.vocab_size, self.vocab_size
            )));
        }
        if self.fingerprint != other.fingerprint {
            return Err(MjBurnError::TokenizerMismatch(format!(
                "tokenizer fingerprint {} does not match checkpoint fingerprint {}",
                other.fingerprint, self.fingerprint
            )));
        }
        Ok(())
    }

    pub fn validate(&self, tokenizer: &dyn LanguageModelTokenizer) -> Result<()> {
        self.ensure_matches(&Self::of(tokenizer))
    }
}

/// Derives a [`TokenizerIdentity`] from a serialized [`TokenizerArtifact`].
pub fn identity_from_artifact(artifact: &TokenizerArtifact) -> TokenizerIdentity {
    let kind = match artifact.kind() {
        ArtifactTokenizerKind::Character => TokenizerKind::Character,
        ArtifactTokenizerKind::ByteBpe => TokenizerKind::ByteBpe,
    };
    TokenizerIdentity {
        kind,
        vocab_size: artifact.vocab_size(),
        fingerprint: TokenizerFingerprint(artifact.tokenizer_fingerprint()),
    }
}

/// Encoding contract shared by the character and byte-BPE tokenizers.
///
/// Implementations must produce token ids smaller than [`vocab_size`], decode
/// content tokens losslessly, and report the UTF-8 byte length represented by
/// each non-special token. Special tokens have no source byte length.
///
/// [`vocab_size`]: LanguageModelTokenizer::vocab_size
pub trait LanguageModelTokenizer {
    fn kind(&self) -> TokenizerKind;

    fn vocab_size(&self) -> usize;

    fn encode(&self, text: &str) -> Vec<u32>;

    fn encode_with_boundaries(&self, text: &str, add_bos: bool, add_eos: bool) -> Vec<u32>;

    fn decode(&self, ids: &[u32]) -> Result<String>;

    fn special_tokens(&self) -> SpecialTokens;

    fn add_bos(&self) -> bool;

    fn add_eos(&self) -> bool;

    fn token_byte_len(&self, id: u32) -> Result<Option<usize>>;

    fn fingerprint(&self) -> TokenizerFingerprint;

    fn to_artifact(&self) -> Option<TokenizerArtifact> {
        None
    }
}

impl LanguageModelTokenizer for Tokenizer {
    fn kind(&self) -> TokenizerKind {
        TokenizerKind::Character
    }

    fn vocab_size(&self) -> usize {
        Tokenizer::vocab_size(self)
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        Tokenizer::encode(self, text)
    }

    fn encode_with_boundaries(&self, text: &str, add_bos: bool, add_eos: bool) -> Vec<u32> {
        self.encode_with_config(
            text,
            TokenizerConfig::new().with_bos(add_bos).with_eos(add_eos),
        )
    }

    fn decode(&self, ids: &[u32]) -> Result<String> {
        Tokenizer::decode(self, ids).map_err(MjBurnError::from)
    }

    fn special_tokens(&self) -> SpecialTokens {
        Tokenizer::special_tokens(self)
    }

    fn add_bos(&self) -> bool {
        self.config().add_bos
    }

    fn add_eos(&self) -> bool {
        self.config().add_eos
    }

    fn token_byte_len(&self, id: u32) -> Result<Option<usize>> {
        let special = self.special_tokens();
        if special.is_special(id) {
            return Ok(None);
        }
        self.vocabulary()
            .id_to_char(id)
            .map(|character| Some(character.len_utf8()))
            .ok_or(MjBurnError::InvalidTokenId {
                token: id as i64,
                vocab_size: self.vocab_size(),
            })
    }

    fn fingerprint(&self) -> TokenizerFingerprint {
        TokenizerFingerprint(tokenizer_fingerprint_char(self))
    }

    fn to_artifact(&self) -> Option<TokenizerArtifact> {
        Some(TokenizerArtifact::from_character(self))
    }
}

impl LanguageModelTokenizer for ByteBpeTokenizer {
    fn kind(&self) -> TokenizerKind {
        TokenizerKind::ByteBpe
    }

    fn vocab_size(&self) -> usize {
        ByteBpeTokenizer::vocab_size(self)
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        ByteBpeTokenizer::encode(self, text)
    }

    fn encode_with_boundaries(&self, text: &str, add_bos: bool, add_eos: bool) -> Vec<u32> {
        self.encode_with_config(
            text,
            ByteBpeConfig::new().with_bos(add_bos).with_eos(add_eos),
        )
    }

    fn decode(&self, ids: &[u32]) -> Result<String> {
        ByteBpeTokenizer::decode(self, ids).map_err(MjBurnError::from)
    }

    fn special_tokens(&self) -> SpecialTokens {
        ByteBpeTokenizer::special_tokens(self)
    }

    fn add_bos(&self) -> bool {
        self.config().add_bos
    }

    fn add_eos(&self) -> bool {
        self.config().add_eos
    }

    fn token_byte_len(&self, id: u32) -> Result<Option<usize>> {
        let special = self.special_tokens();
        if special.is_special(id) {
            return Ok(None);
        }
        self.token_bytes(id)
            .map(|bytes| Some(bytes.len()))
            .ok_or(MjBurnError::InvalidTokenId {
                token: id as i64,
                vocab_size: self.vocab_size(),
            })
    }

    fn fingerprint(&self) -> TokenizerFingerprint {
        TokenizerFingerprint(tokenizer_fingerprint_bpe(self))
    }

    fn to_artifact(&self) -> Option<TokenizerArtifact> {
        Some(TokenizerArtifact::from_byte_bpe(self))
    }
}

impl LanguageModelTokenizer for LoadedTokenizer {
    fn kind(&self) -> TokenizerKind {
        match self {
            LoadedTokenizer::Character(tokenizer) => LanguageModelTokenizer::kind(tokenizer),
            LoadedTokenizer::ByteBpe(tokenizer) => LanguageModelTokenizer::kind(tokenizer),
        }
    }

    fn vocab_size(&self) -> usize {
        match self {
            LoadedTokenizer::Character(tokenizer) => LanguageModelTokenizer::vocab_size(tokenizer),
            LoadedTokenizer::ByteBpe(tokenizer) => LanguageModelTokenizer::vocab_size(tokenizer),
        }
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        match self {
            LoadedTokenizer::Character(tokenizer) => {
                LanguageModelTokenizer::encode(tokenizer, text)
            }
            LoadedTokenizer::ByteBpe(tokenizer) => LanguageModelTokenizer::encode(tokenizer, text),
        }
    }

    fn encode_with_boundaries(&self, text: &str, add_bos: bool, add_eos: bool) -> Vec<u32> {
        match self {
            LoadedTokenizer::Character(tokenizer) => {
                LanguageModelTokenizer::encode_with_boundaries(tokenizer, text, add_bos, add_eos)
            }
            LoadedTokenizer::ByteBpe(tokenizer) => {
                LanguageModelTokenizer::encode_with_boundaries(tokenizer, text, add_bos, add_eos)
            }
        }
    }

    fn decode(&self, ids: &[u32]) -> Result<String> {
        match self {
            LoadedTokenizer::Character(tokenizer) => LanguageModelTokenizer::decode(tokenizer, ids),
            LoadedTokenizer::ByteBpe(tokenizer) => LanguageModelTokenizer::decode(tokenizer, ids),
        }
    }

    fn special_tokens(&self) -> SpecialTokens {
        match self {
            LoadedTokenizer::Character(tokenizer) => {
                LanguageModelTokenizer::special_tokens(tokenizer)
            }
            LoadedTokenizer::ByteBpe(tokenizer) => {
                LanguageModelTokenizer::special_tokens(tokenizer)
            }
        }
    }

    fn add_bos(&self) -> bool {
        match self {
            LoadedTokenizer::Character(tokenizer) => LanguageModelTokenizer::add_bos(tokenizer),
            LoadedTokenizer::ByteBpe(tokenizer) => LanguageModelTokenizer::add_bos(tokenizer),
        }
    }

    fn add_eos(&self) -> bool {
        match self {
            LoadedTokenizer::Character(tokenizer) => LanguageModelTokenizer::add_eos(tokenizer),
            LoadedTokenizer::ByteBpe(tokenizer) => LanguageModelTokenizer::add_eos(tokenizer),
        }
    }

    fn token_byte_len(&self, id: u32) -> Result<Option<usize>> {
        match self {
            LoadedTokenizer::Character(tokenizer) => {
                LanguageModelTokenizer::token_byte_len(tokenizer, id)
            }
            LoadedTokenizer::ByteBpe(tokenizer) => {
                LanguageModelTokenizer::token_byte_len(tokenizer, id)
            }
        }
    }

    fn fingerprint(&self) -> TokenizerFingerprint {
        match self {
            LoadedTokenizer::Character(tokenizer) => LanguageModelTokenizer::fingerprint(tokenizer),
            LoadedTokenizer::ByteBpe(tokenizer) => LanguageModelTokenizer::fingerprint(tokenizer),
        }
    }

    fn to_artifact(&self) -> Option<TokenizerArtifact> {
        match self {
            LoadedTokenizer::Character(tokenizer) => tokenizer.to_artifact(),
            LoadedTokenizer::ByteBpe(tokenizer) => tokenizer.to_artifact(),
        }
    }
}
