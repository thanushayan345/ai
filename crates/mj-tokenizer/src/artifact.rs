use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fmt::Write as _;
use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::path::{Component, Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use crate::bpe::{ByteBpeConfig, ByteBpeTokenizer, MergeRule, BYTE_TOKEN_BASE, BYTE_VOCAB_SIZE};
use crate::error::{MjTokenizerError, Result};
use crate::tokenizer::{Tokenizer, TokenizerConfig};
use crate::vocabulary::{SpecialTokens, Vocabulary, SPECIAL_TOKEN_COUNT};

pub const TOKENIZER_ARTIFACT_HEADER: &str = "minijarvis-tokenizer-artifact";
pub const TOKENIZER_ARTIFACT_VERSION: u32 = 1;
pub const TOKENIZER_ARTIFACT_FILE: &str = "artifact.txt";

static TEMP_FILE_COUNTER: AtomicU64 = AtomicU64::new(0);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum TokenizerKind {
    Character,
    ByteBpe,
}

impl TokenizerKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Character => "character",
            Self::ByteBpe => "byte_bpe",
        }
    }

    pub fn from_str_name(value: &str) -> Result<Self> {
        match value {
            "character" => Ok(Self::Character),
            "byte_bpe" => Ok(Self::ByteBpe),
            _ => Err(MjTokenizerError::InvalidArtifact {
                message: format!("unknown tokenizer kind {value:?}"),
            }),
        }
    }
}

impl fmt::Display for TokenizerKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

#[derive(Clone, Debug)]
pub enum LoadedTokenizer {
    Character(Tokenizer),
    ByteBpe(ByteBpeTokenizer),
}

impl LoadedTokenizer {
    pub const fn kind(&self) -> TokenizerKind {
        match self {
            Self::Character(_) => TokenizerKind::Character,
            Self::ByteBpe(_) => TokenizerKind::ByteBpe,
        }
    }

    pub fn vocab_size(&self) -> usize {
        match self {
            Self::Character(tokenizer) => tokenizer.vocab_size(),
            Self::ByteBpe(tokenizer) => tokenizer.vocab_size(),
        }
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        match self {
            Self::Character(tokenizer) => tokenizer.encode(text),
            Self::ByteBpe(tokenizer) => tokenizer.encode(text),
        }
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        match self {
            Self::Character(tokenizer) => tokenizer.decode(ids),
            Self::ByteBpe(tokenizer) => tokenizer.decode(ids),
        }
    }

    pub fn special_tokens(&self) -> SpecialTokens {
        match self {
            Self::Character(tokenizer) => tokenizer.special_tokens(),
            Self::ByteBpe(tokenizer) => tokenizer.special_tokens(),
        }
    }

    pub fn as_character(&self) -> Option<&Tokenizer> {
        match self {
            Self::Character(tokenizer) => Some(tokenizer),
            Self::ByteBpe(_) => None,
        }
    }

    pub fn as_byte_bpe(&self) -> Option<&ByteBpeTokenizer> {
        match self {
            Self::Character(_) => None,
            Self::ByteBpe(tokenizer) => Some(tokenizer),
        }
    }

    pub fn into_character(self) -> Option<Tokenizer> {
        match self {
            Self::Character(tokenizer) => Some(tokenizer),
            Self::ByteBpe(_) => None,
        }
    }

    pub fn into_byte_bpe(self) -> Option<ByteBpeTokenizer> {
        match self {
            Self::Character(_) => None,
            Self::ByteBpe(tokenizer) => Some(tokenizer),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenizerArtifact {
    format_version: u32,
    kind: TokenizerKind,
    vocab_size: usize,
    add_bos: bool,
    add_eos: bool,
    special_tokens: SpecialTokens,
    char_entries: Vec<(u32, char)>,
    bpe_merges: Vec<MergeRule>,
    tokenizer_fingerprint: u64,
}

impl TokenizerArtifact {
    pub fn from_character(tokenizer: &Tokenizer) -> Self {
        let char_entries: Vec<(u32, char)> = tokenizer.vocabulary().char_entries().collect();
        let tokenizer_fingerprint = tokenizer_fingerprint_char(tokenizer);
        Self {
            format_version: TOKENIZER_ARTIFACT_VERSION,
            kind: TokenizerKind::Character,
            vocab_size: tokenizer.vocab_size(),
            add_bos: tokenizer.config().add_bos,
            add_eos: tokenizer.config().add_eos,
            special_tokens: tokenizer.special_tokens(),
            char_entries,
            bpe_merges: Vec::new(),
            tokenizer_fingerprint,
        }
    }

    pub fn from_byte_bpe(tokenizer: &ByteBpeTokenizer) -> Self {
        let tokenizer_fingerprint = tokenizer_fingerprint_bpe(tokenizer);
        Self {
            format_version: TOKENIZER_ARTIFACT_VERSION,
            kind: TokenizerKind::ByteBpe,
            vocab_size: tokenizer.vocab_size(),
            add_bos: tokenizer.config().add_bos,
            add_eos: tokenizer.config().add_eos,
            special_tokens: tokenizer.special_tokens(),
            char_entries: Vec::new(),
            bpe_merges: tokenizer.merges().to_vec(),
            tokenizer_fingerprint,
        }
    }

    pub const fn format_version(&self) -> u32 {
        self.format_version
    }

    pub const fn kind(&self) -> TokenizerKind {
        self.kind
    }

    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub const fn add_bos(&self) -> bool {
        self.add_bos
    }

    pub const fn add_eos(&self) -> bool {
        self.add_eos
    }

    pub const fn special_tokens(&self) -> SpecialTokens {
        self.special_tokens
    }

    pub fn char_entries(&self) -> &[(u32, char)] {
        &self.char_entries
    }

    pub fn bpe_merges(&self) -> &[MergeRule] {
        &self.bpe_merges
    }

    pub const fn tokenizer_fingerprint(&self) -> u64 {
        self.tokenizer_fingerprint
    }

    pub fn checksum(&self) -> u64 {
        let payload = self.render_payload();
        compute_artifact_checksum(payload.as_bytes())
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut payload = self.render_payload();
        let checksum = compute_artifact_checksum(payload.as_bytes());
        let _ = writeln!(payload, "checksum {checksum:016x}");
        payload.into_bytes()
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let text =
            std::str::from_utf8(bytes).map_err(|err| MjTokenizerError::CorruptedArtifact {
                message: format!("artifact is not valid UTF-8: {err}"),
            })?;
        parse_artifact_text(text)
    }

    pub fn to_tokenizer(&self) -> Result<LoadedTokenizer> {
        match self.kind {
            TokenizerKind::Character => {
                let vocabulary = Vocabulary::from_char_entries(self.char_entries.iter().copied())?;
                let config = TokenizerConfig::new()
                    .with_bos(self.add_bos)
                    .with_eos(self.add_eos);
                let tokenizer = Tokenizer::new(vocabulary, config);
                if tokenizer.vocab_size() != self.vocab_size {
                    return Err(MjTokenizerError::InvalidArtifact {
                        message: format!(
                            "character vocabulary size {} does not match artifact vocab_size {}",
                            tokenizer.vocab_size(),
                            self.vocab_size
                        ),
                    });
                }
                let actual_fp = tokenizer_fingerprint_char(&tokenizer);
                if actual_fp != self.tokenizer_fingerprint {
                    return Err(MjTokenizerError::CorruptedArtifact {
                        message: format!(
                            "reconstructed character tokenizer fingerprint {:016x} does not match artifact {:016x}",
                            actual_fp, self.tokenizer_fingerprint
                        ),
                    });
                }
                Ok(LoadedTokenizer::Character(tokenizer))
            }
            TokenizerKind::ByteBpe => {
                let config = ByteBpeConfig::new()
                    .with_bos(self.add_bos)
                    .with_eos(self.add_eos);
                let tokenizer = ByteBpeTokenizer::new(config, self.bpe_merges.clone())?;
                if tokenizer.vocab_size() != self.vocab_size {
                    return Err(MjTokenizerError::InvalidArtifact {
                        message: format!(
                            "byte-BPE vocabulary size {} does not match artifact vocab_size {}",
                            tokenizer.vocab_size(),
                            self.vocab_size
                        ),
                    });
                }
                let actual_fp = tokenizer_fingerprint_bpe(&tokenizer);
                if actual_fp != self.tokenizer_fingerprint {
                    return Err(MjTokenizerError::CorruptedArtifact {
                        message: format!(
                            "reconstructed byte-BPE tokenizer fingerprint {:016x} does not match artifact {:016x}",
                            actual_fp, self.tokenizer_fingerprint
                        ),
                    });
                }
                Ok(LoadedTokenizer::ByteBpe(tokenizer))
            }
        }
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let bytes = self.to_bytes();
        write_atomic(path.as_ref(), &bytes)
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        validate_artifact_path(path)?;
        let bytes = fs::read(path).map_err(|source| MjTokenizerError::Io {
            operation: "read tokenizer artifact",
            path: path.to_path_buf(),
            source,
        })?;
        Self::from_bytes(&bytes)
    }

    fn render_payload(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(out, "{TOKENIZER_ARTIFACT_HEADER} {}", self.format_version);
        let _ = writeln!(out, "format_version {}", self.format_version);
        let _ = writeln!(out, "kind {}", self.kind.as_str());
        let _ = writeln!(out, "vocab_size {}", self.vocab_size);
        let _ = writeln!(out, "add_bos {}", self.add_bos);
        let _ = writeln!(out, "add_eos {}", self.add_eos);
        let _ = writeln!(
            out,
            "tokenizer_fingerprint {:016x}",
            self.tokenizer_fingerprint
        );
        for (id, name) in self.special_tokens.entries() {
            let _ = writeln!(out, "special {id} {name}");
        }
        match self.kind {
            TokenizerKind::Character => {
                for &(id, ch) in &self.char_entries {
                    let _ = writeln!(out, "char {id} {}", ch as u32);
                }
            }
            TokenizerKind::ByteBpe => {
                for byte in 0u16..=255 {
                    let id = BYTE_TOKEN_BASE + u32::from(byte as u8);
                    let _ = writeln!(out, "byte {id} {byte}");
                }
                for (index, rule) in self.bpe_merges.iter().enumerate() {
                    let _ = writeln!(
                        out,
                        "merge {index} {} {} {}",
                        rule.left, rule.right, rule.merged
                    );
                }
            }
        }
        out
    }
}

pub fn save_artifact(artifact: &TokenizerArtifact, path: impl AsRef<Path>) -> Result<()> {
    artifact.save(path)
}

pub fn load_artifact(path: impl AsRef<Path>) -> Result<TokenizerArtifact> {
    TokenizerArtifact::load(path)
}

pub fn save_character_artifact(tokenizer: &Tokenizer, path: impl AsRef<Path>) -> Result<()> {
    TokenizerArtifact::from_character(tokenizer).save(path)
}

pub fn save_bpe_artifact(tokenizer: &ByteBpeTokenizer, path: impl AsRef<Path>) -> Result<()> {
    TokenizerArtifact::from_byte_bpe(tokenizer).save(path)
}

pub fn load_tokenizer_artifact(path: impl AsRef<Path>) -> Result<LoadedTokenizer> {
    TokenizerArtifact::load(path)?.to_tokenizer()
}

pub fn tokenizer_fingerprint_char(tokenizer: &Tokenizer) -> u64 {
    let mut hasher = Fnv1aHasher::new();
    hasher.write_bytes(b"minijarvis-language-model-tokenizer-v1");
    hasher.write_str(TokenizerKind::Character.as_str());
    hasher.write_bool(tokenizer.config().add_bos);
    hasher.write_bool(tokenizer.config().add_eos);
    hasher.write_usize(tokenizer.vocab_size());
    for (id, name) in tokenizer.special_tokens().entries() {
        hasher.write_u32(id);
        hasher.write_str(name);
    }
    for (id, character) in tokenizer.vocabulary().char_entries() {
        hasher.write_u32(id);
        hasher.write_u32(character as u32);
    }
    hasher.finish()
}

pub fn tokenizer_fingerprint_bpe(tokenizer: &ByteBpeTokenizer) -> u64 {
    let mut hasher = Fnv1aHasher::new();
    hasher.write_bytes(b"minijarvis-language-model-tokenizer-v1");
    hasher.write_str(TokenizerKind::ByteBpe.as_str());
    hasher.write_bool(tokenizer.config().add_bos);
    hasher.write_bool(tokenizer.config().add_eos);
    hasher.write_usize(tokenizer.vocab_size());
    for (id, name) in tokenizer.special_tokens().entries() {
        hasher.write_u32(id);
        hasher.write_str(name);
    }
    for rule in tokenizer.merges() {
        hasher.write_u32(rule.left);
        hasher.write_u32(rule.right);
        hasher.write_u32(rule.merged);
    }
    hasher.finish()
}

fn compute_artifact_checksum(payload: &[u8]) -> u64 {
    let mut hasher = Fnv1aHasher::new();
    hasher.write_bytes(b"minijarvis-tokenizer-artifact-checksum-v1");
    hasher.write_bytes(payload);
    hasher.finish()
}

fn parse_artifact_text(text: &str) -> Result<TokenizerArtifact> {
    let normalized = text.strip_suffix('\n').unwrap_or(text);
    let (payload_body, checksum_line) =
        normalized
            .rsplit_once('\n')
            .ok_or_else(|| MjTokenizerError::CorruptedArtifact {
                message: "artifact is truncated or missing checksum".to_string(),
            })?;
    let expected_checksum_hex =
        checksum_line
            .trim()
            .strip_prefix("checksum ")
            .ok_or_else(|| MjTokenizerError::CorruptedArtifact {
                message: "missing trailing checksum record".to_string(),
            })?;
    let expected_checksum = parse_hex_u64(expected_checksum_hex, "checksum")?;
    let mut payload_with_newline = String::with_capacity(payload_body.len() + 1);
    payload_with_newline.push_str(payload_body);
    payload_with_newline.push('\n');
    let actual_checksum = compute_artifact_checksum(payload_with_newline.as_bytes());
    if actual_checksum != expected_checksum {
        return Err(MjTokenizerError::CorruptedArtifact {
            message: format!(
                "artifact checksum mismatch: expected {expected_checksum:016x}, got {actual_checksum:016x}"
            ),
        });
    }

    let mut lines = payload_body.lines();
    let header_line = lines
        .next()
        .ok_or_else(|| MjTokenizerError::InvalidArtifact {
            message: "missing artifact header".to_string(),
        })?;
    let header_parts: Vec<&str> = header_line.split_whitespace().collect();
    let header_version = match header_parts.as_slice() {
        [name, ver] if *name == TOKENIZER_ARTIFACT_HEADER => parse_u32(ver, "header version")?,
        _ => {
            return Err(MjTokenizerError::InvalidArtifact {
                message: format!("invalid artifact header {header_line:?}"),
            });
        }
    };
    if header_version != TOKENIZER_ARTIFACT_VERSION {
        return Err(MjTokenizerError::UnsupportedArtifactVersion {
            version: header_version,
            expected: TOKENIZER_ARTIFACT_VERSION,
        });
    }

    let mut format_version: Option<u32> = None;
    let mut kind: Option<TokenizerKind> = None;
    let mut vocab_size: Option<usize> = None;
    let mut add_bos: Option<bool> = None;
    let mut add_eos: Option<bool> = None;
    let mut tokenizer_fingerprint: Option<u64> = None;
    let mut specials: BTreeMap<u32, String> = BTreeMap::new();
    let mut chars: BTreeMap<u32, char> = BTreeMap::new();
    let mut seen_chars: BTreeSet<char> = BTreeSet::new();
    let mut bytes_seen: BTreeMap<u32, u8> = BTreeMap::new();
    let mut merges: Vec<(usize, MergeRule)> = Vec::new();

    for raw_line in lines {
        let line = raw_line.trim();
        if line.is_empty() {
            continue;
        }
        let fields: Vec<&str> = line.split_whitespace().collect();
        match fields.as_slice() {
            ["format_version", value] => {
                if format_version.is_some() {
                    return Err(MjTokenizerError::InvalidArtifact {
                        message: "duplicate format_version field".to_string(),
                    });
                }
                let parsed = parse_u32(value, "format_version")?;
                if parsed != TOKENIZER_ARTIFACT_VERSION {
                    return Err(MjTokenizerError::UnsupportedArtifactVersion {
                        version: parsed,
                        expected: TOKENIZER_ARTIFACT_VERSION,
                    });
                }
                format_version = Some(parsed);
            }
            ["kind", value] => {
                if kind.is_some() {
                    return Err(MjTokenizerError::InvalidArtifact {
                        message: "duplicate kind field".to_string(),
                    });
                }
                kind = Some(TokenizerKind::from_str_name(value)?);
            }
            ["vocab_size", value] => {
                if vocab_size.is_some() {
                    return Err(MjTokenizerError::InvalidArtifact {
                        message: "duplicate vocab_size field".to_string(),
                    });
                }
                vocab_size = Some(parse_usize(value, "vocab_size")?);
            }
            ["add_bos", value] => {
                if add_bos.is_some() {
                    return Err(MjTokenizerError::InvalidArtifact {
                        message: "duplicate add_bos field".to_string(),
                    });
                }
                add_bos = Some(parse_bool(value, "add_bos")?);
            }
            ["add_eos", value] => {
                if add_eos.is_some() {
                    return Err(MjTokenizerError::InvalidArtifact {
                        message: "duplicate add_eos field".to_string(),
                    });
                }
                add_eos = Some(parse_bool(value, "add_eos")?);
            }
            ["tokenizer_fingerprint", value] => {
                if tokenizer_fingerprint.is_some() {
                    return Err(MjTokenizerError::InvalidArtifact {
                        message: "duplicate tokenizer_fingerprint field".to_string(),
                    });
                }
                tokenizer_fingerprint = Some(parse_hex_u64(value, "tokenizer_fingerprint")?);
            }
            ["special", id, name] => {
                let id = parse_u32(id, "special token id")?;
                let expected_id = SpecialTokens::default().id(name).ok_or_else(|| {
                    MjTokenizerError::InvalidArtifact {
                        message: format!("unknown special token {name:?}"),
                    }
                })?;
                if id != expected_id {
                    return Err(MjTokenizerError::InvalidArtifact {
                        message: format!(
                            "special token {name:?} must use id {expected_id}, got {id}"
                        ),
                    });
                }
                if specials.insert(id, (*name).to_string()).is_some() {
                    return Err(MjTokenizerError::InvalidArtifact {
                        message: format!("duplicate special token id {id}"),
                    });
                }
            }
            ["char", id, codepoint] => {
                let id = parse_u32(id, "character token id")?;
                let codepoint = parse_u32(codepoint, "character codepoint")?;
                let ch =
                    char::from_u32(codepoint).ok_or_else(|| MjTokenizerError::InvalidArtifact {
                        message: format!("invalid Unicode scalar value {codepoint}"),
                    })?;
                if chars.insert(id, ch).is_some() {
                    return Err(MjTokenizerError::InvalidArtifact {
                        message: format!("duplicate token id {id}"),
                    });
                }
                if !seen_chars.insert(ch) {
                    return Err(MjTokenizerError::InvalidArtifact {
                        message: format!("duplicate character U+{codepoint:04X}"),
                    });
                }
            }
            ["byte", id, byte_val] => {
                let id = parse_u32(id, "byte token id")?;
                let byte_val_u32 = parse_u32(byte_val, "byte value")?;
                let byte =
                    u8::try_from(byte_val_u32).map_err(|_| MjTokenizerError::InvalidArtifact {
                        message: format!("byte value {byte_val_u32} out of range 0..=255"),
                    })?;
                let expected_id = BYTE_TOKEN_BASE + u32::from(byte);
                if id != expected_id {
                    return Err(MjTokenizerError::InvalidArtifact {
                        message: format!("byte {byte} must use id {expected_id}, got {id}"),
                    });
                }
                if bytes_seen.insert(id, byte).is_some() {
                    return Err(MjTokenizerError::InvalidArtifact {
                        message: format!("duplicate byte token id {id}"),
                    });
                }
            }
            ["merge", index, left, right, merged] => {
                let index = parse_usize(index, "merge index")?;
                let left = parse_u32(left, "merge left id")?;
                let right = parse_u32(right, "merge right id")?;
                let merged = parse_u32(merged, "merge merged id")?;
                merges.push((
                    index,
                    MergeRule {
                        left,
                        right,
                        merged,
                    },
                ));
            }
            _ => {
                return Err(MjTokenizerError::InvalidArtifact {
                    message: format!("unrecognized artifact record {line:?}"),
                });
            }
        }
    }

    let format_version = format_version.ok_or_else(|| MjTokenizerError::InvalidArtifact {
        message: "missing required field format_version".to_string(),
    })?;
    let kind = kind.ok_or_else(|| MjTokenizerError::InvalidArtifact {
        message: "missing required field kind".to_string(),
    })?;
    let vocab_size = vocab_size.ok_or_else(|| MjTokenizerError::InvalidArtifact {
        message: "missing required field vocab_size".to_string(),
    })?;
    let add_bos = add_bos.ok_or_else(|| MjTokenizerError::InvalidArtifact {
        message: "missing required field add_bos".to_string(),
    })?;
    let add_eos = add_eos.ok_or_else(|| MjTokenizerError::InvalidArtifact {
        message: "missing required field add_eos".to_string(),
    })?;
    let tokenizer_fingerprint =
        tokenizer_fingerprint.ok_or_else(|| MjTokenizerError::InvalidArtifact {
            message: "missing required field tokenizer_fingerprint".to_string(),
        })?;

    let special_tokens = SpecialTokens::default();
    for (id, name) in special_tokens.entries() {
        if specials.get(&id).map(String::as_str) != Some(name) {
            return Err(MjTokenizerError::InvalidArtifact {
                message: format!("missing special token {name:?} with id {id}"),
            });
        }
    }
    if specials.len() != special_tokens.count() {
        return Err(MjTokenizerError::InvalidArtifact {
            message: format!(
                "expected {} special tokens, found {}",
                special_tokens.count(),
                specials.len()
            ),
        });
    }

    let artifact = match kind {
        TokenizerKind::Character => {
            if !bytes_seen.is_empty() || !merges.is_empty() {
                return Err(MjTokenizerError::InvalidArtifact {
                    message: "character tokenizer artifact must not contain byte or merge records"
                        .to_string(),
                });
            }
            let expected_vocab_size = SPECIAL_TOKEN_COUNT + chars.len();
            if vocab_size != expected_vocab_size {
                return Err(MjTokenizerError::InvalidArtifact {
                    message: format!(
                        "inconsistent vocab_size {vocab_size}, expected {expected_vocab_size}"
                    ),
                });
            }
            let mut char_entries = Vec::with_capacity(chars.len());
            for (offset, (id, ch)) in chars.into_iter().enumerate() {
                let expected_id = SPECIAL_TOKEN_COUNT as u32 + offset as u32;
                if id != expected_id {
                    return Err(MjTokenizerError::InvalidArtifact {
                        message: format!(
                            "character token ids must be contiguous from {expected_id}, got {id}"
                        ),
                    });
                }
                char_entries.push((id, ch));
            }
            TokenizerArtifact {
                format_version,
                kind,
                vocab_size,
                add_bos,
                add_eos,
                special_tokens,
                char_entries,
                bpe_merges: Vec::new(),
                tokenizer_fingerprint,
            }
        }
        TokenizerKind::ByteBpe => {
            if !chars.is_empty() {
                return Err(MjTokenizerError::InvalidArtifact {
                    message: "byte-BPE tokenizer artifact must not contain char records"
                        .to_string(),
                });
            }
            if bytes_seen.len() != BYTE_VOCAB_SIZE {
                return Err(MjTokenizerError::InvalidArtifact {
                    message: format!(
                        "expected {BYTE_VOCAB_SIZE} byte tokens, found {}",
                        bytes_seen.len()
                    ),
                });
            }
            for byte in 0u16..=255 {
                let id = BYTE_TOKEN_BASE + u32::from(byte as u8);
                if bytes_seen.get(&id).copied() != Some(byte as u8) {
                    return Err(MjTokenizerError::InvalidArtifact {
                        message: format!("missing byte token {byte} with id {id}"),
                    });
                }
            }
            let expected_vocab_size = BYTE_TOKEN_BASE as usize + BYTE_VOCAB_SIZE + merges.len();
            if vocab_size != expected_vocab_size {
                return Err(MjTokenizerError::InvalidArtifact {
                    message: format!(
                        "inconsistent vocab_size {vocab_size}, expected {expected_vocab_size}"
                    ),
                });
            }
            let mut bpe_merges = Vec::with_capacity(merges.len());
            for (expected_idx, (idx, rule)) in merges.into_iter().enumerate() {
                if idx != expected_idx {
                    return Err(MjTokenizerError::InvalidArtifact {
                        message: format!(
                            "merge index out of order: expected {expected_idx}, got {idx}"
                        ),
                    });
                }
                let expected_merged =
                    BYTE_TOKEN_BASE + BYTE_VOCAB_SIZE as u32 + expected_idx as u32;
                if rule.merged != expected_merged {
                    return Err(MjTokenizerError::InvalidArtifact {
                        message: format!(
                            "merge {expected_idx} must produce id {expected_merged}, got {}",
                            rule.merged
                        ),
                    });
                }
                bpe_merges.push(rule);
            }
            TokenizerArtifact {
                format_version,
                kind,
                vocab_size,
                add_bos,
                add_eos,
                special_tokens,
                char_entries: Vec::new(),
                bpe_merges,
                tokenizer_fingerprint,
            }
        }
    };

    // Validate full reconstruction and fingerprint match immediately on load.
    let _ = artifact.to_tokenizer()?;
    Ok(artifact)
}

fn validate_artifact_path(path: &Path) -> Result<()> {
    if path.as_os_str().is_empty() {
        return Err(MjTokenizerError::InvalidArtifact {
            message: "artifact path must not be empty".to_string(),
        });
    }
    if path
        .components()
        .any(|component| matches!(component, Component::ParentDir))
    {
        return Err(MjTokenizerError::InvalidArtifact {
            message: format!("artifact path {} must not contain '..'", path.display()),
        });
    }
    if path.file_name().is_none() {
        return Err(MjTokenizerError::InvalidArtifact {
            message: format!("artifact path {} must name a file", path.display()),
        });
    }
    Ok(())
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<()> {
    validate_artifact_path(path)?;
    let parent = match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    fs::create_dir_all(parent).map_err(|source| MjTokenizerError::Io {
        operation: "create artifact directory",
        path: parent.to_path_buf(),
        source,
    })?;

    let file_name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("artifact");
    let seq = TEMP_FILE_COUNTER.fetch_add(1, Ordering::Relaxed);
    let tmp_path: PathBuf = parent.join(format!(".{file_name}.tmp.{}.{seq}", std::process::id()));

    let write_result = (|| -> std::io::Result<()> {
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&tmp_path)?;
        file.write_all(bytes)?;
        file.flush()?;
        file.sync_all()?;
        Ok(())
    })();

    if let Err(source) = write_result {
        let _ = fs::remove_file(&tmp_path);
        return Err(MjTokenizerError::Io {
            operation: "write temporary tokenizer artifact",
            path: tmp_path,
            source,
        });
    }

    if let Err(source) = fs::rename(&tmp_path, path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(MjTokenizerError::Io {
            operation: "replace tokenizer artifact",
            path: path.to_path_buf(),
            source,
        });
    }

    Ok(())
}

fn parse_u32(value: &str, field: &str) -> Result<u32> {
    value
        .parse::<u32>()
        .map_err(|_| MjTokenizerError::InvalidArtifact {
            message: format!("invalid {field} {value:?}"),
        })
}

fn parse_usize(value: &str, field: &str) -> Result<usize> {
    value
        .parse::<usize>()
        .map_err(|_| MjTokenizerError::InvalidArtifact {
            message: format!("invalid {field} {value:?}"),
        })
}

fn parse_bool(value: &str, field: &str) -> Result<bool> {
    match value {
        "true" => Ok(true),
        "false" => Ok(false),
        _ => Err(MjTokenizerError::InvalidArtifact {
            message: format!("invalid {field} {value:?}, expected true or false"),
        }),
    }
}

fn parse_hex_u64(value: &str, field: &str) -> Result<u64> {
    if value.len() != 16 {
        return Err(MjTokenizerError::CorruptedArtifact {
            message: format!(
                "invalid {field} length: expected 16 hex digits, got {:?}",
                value
            ),
        });
    }
    u64::from_str_radix(value, 16).map_err(|_| MjTokenizerError::CorruptedArtifact {
        message: format!("invalid {field} hex value {value:?}"),
    })
}

struct Fnv1aHasher(u64);

impl Fnv1aHasher {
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
