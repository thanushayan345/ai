use std::fmt;

use crate::error::{MjBurnError, Result};
use mj_dataset::TokenizerKind;
use mj_tokenizer::{ByteBpeConfig, ByteBpeTokenizer, SpecialTokens, Tokenizer, TokenizerConfig};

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
        let mut hasher = FingerprintHasher::new();
        hasher.write_bytes(b"minijarvis-language-model-tokenizer-v1");
        hasher.write_str(TokenizerKind::Character.as_str());
        hasher.write_bool(self.config().add_bos);
        hasher.write_bool(self.config().add_eos);
        hasher.write_usize(self.vocab_size());
        for (id, name) in self.special_tokens().entries() {
            hasher.write_u32(id);
            hasher.write_str(name);
        }
        for (id, character) in self.vocabulary().char_entries() {
            hasher.write_u32(id);
            hasher.write_u32(character as u32);
        }
        TokenizerFingerprint(hasher.finish())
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
        let mut hasher = FingerprintHasher::new();
        hasher.write_bytes(b"minijarvis-language-model-tokenizer-v1");
        hasher.write_str(TokenizerKind::ByteBpe.as_str());
        hasher.write_bool(self.config().add_bos);
        hasher.write_bool(self.config().add_eos);
        hasher.write_usize(self.vocab_size());
        for (id, name) in self.special_tokens().entries() {
            hasher.write_u32(id);
            hasher.write_str(name);
        }
        for rule in self.merges() {
            hasher.write_u32(rule.left);
            hasher.write_u32(rule.right);
            hasher.write_u32(rule.merged);
        }
        TokenizerFingerprint(hasher.finish())
    }
}

struct FingerprintHasher(u64);

impl FingerprintHasher {
    const OFFSET_BASIS: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01b3;

    fn new() -> Self {
        Self(Self::OFFSET_BASIS)
    }

    fn write_bytes(&mut self, bytes: &[u8]) {
        for byte in bytes {
            self.0 ^= u64::from(*byte);
            self.0 = self.0.wrapping_mul(Self::PRIME);
        }
    }

    fn write_u32(&mut self, value: u32) {
        self.write_bytes(&value.to_le_bytes());
    }

    fn write_usize(&mut self, value: usize) {
        self.write_bytes(&(value as u64).to_le_bytes());
    }

    fn write_bool(&mut self, value: bool) {
        self.write_bytes(&[u8::from(value)]);
    }

    fn write_str(&mut self, value: &str) {
        self.write_usize(value.len());
        self.write_bytes(value.as_bytes());
    }

    fn finish(self) -> u64 {
        self.0
    }
}
