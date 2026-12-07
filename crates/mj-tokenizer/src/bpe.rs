use std::collections::BTreeMap;
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::error::{MjTokenizerError, Result};
use crate::vocabulary::SpecialTokens;

pub const BPE_FILE_HEADER: &str = "minijarvis-bpe-tokenizer 1";
pub const BPE_VERSION: u32 = 1;
pub const BYTE_VOCAB_SIZE: usize = 256;
pub const BYTE_TOKEN_BASE: u32 = 4;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ByteBpeConfig {
    pub add_bos: bool,
    pub add_eos: bool,
}

impl ByteBpeConfig {
    pub const fn new() -> Self {
        Self {
            add_bos: false,
            add_eos: false,
        }
    }

    pub const fn with_bos(mut self, add_bos: bool) -> Self {
        self.add_bos = add_bos;
        self
    }

    pub const fn with_eos(mut self, add_eos: bool) -> Self {
        self.add_eos = add_eos;
        self
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BpeTrainConfig {
    pub target_vocab_size: usize,
    pub min_pair_frequency: usize,
}

impl BpeTrainConfig {
    pub const fn new(target_vocab_size: usize) -> Self {
        Self {
            target_vocab_size,
            min_pair_frequency: 2,
        }
    }

    pub const fn with_min_pair_frequency(mut self, min_pair_frequency: usize) -> Self {
        self.min_pair_frequency = min_pair_frequency;
        self
    }
}

impl Default for BpeTrainConfig {
    fn default() -> Self {
        Self {
            target_vocab_size: 512,
            min_pair_frequency: 2,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct MergeRule {
    pub left: u32,
    pub right: u32,
    pub merged: u32,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ByteBpeTokenizer {
    config: ByteBpeConfig,
    special_tokens: SpecialTokens,
    merges: Vec<MergeRule>,
    merge_ranks: BTreeMap<(u32, u32), u32>,
    token_bytes: Vec<Option<Vec<u8>>>,
}

impl ByteBpeTokenizer {
    pub fn train<I, S>(texts: I, train_config: BpeTrainConfig) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        Self::train_with_config(texts, train_config, ByteBpeConfig::default())
    }

    pub fn train_with_config<I, S>(
        texts: I,
        train_config: BpeTrainConfig,
        config: ByteBpeConfig,
    ) -> Result<Self>
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let min_vocab = BYTE_TOKEN_BASE as usize + BYTE_VOCAB_SIZE;
        if train_config.target_vocab_size < min_vocab {
            return Err(MjTokenizerError::InvalidConfig(format!(
                "target_vocab_size must be at least {min_vocab} (special tokens + 256 bytes), got {}",
                train_config.target_vocab_size
            )));
        }
        if train_config.target_vocab_size > u32::MAX as usize {
            return Err(MjTokenizerError::InvalidConfig(format!(
                "target_vocab_size must fit in u32, got {}",
                train_config.target_vocab_size
            )));
        }
        if train_config.min_pair_frequency == 0 {
            return Err(MjTokenizerError::InvalidConfig(
                "min_pair_frequency must be greater than zero".to_string(),
            ));
        }

        let mut sequences: Vec<Vec<u32>> = texts
            .into_iter()
            .map(|text| {
                text.as_ref()
                    .as_bytes()
                    .iter()
                    .map(|byte| BYTE_TOKEN_BASE + u32::from(*byte))
                    .collect::<Vec<_>>()
            })
            .collect();

        let mut merges = Vec::new();
        let mut merge_ranks = BTreeMap::new();
        let mut token_bytes = base_token_bytes();
        let max_merges = train_config.target_vocab_size - min_vocab;

        while merges.len() < max_merges {
            let Some((pair, count)) = best_pair(&sequences) else {
                break;
            };
            if count < train_config.min_pair_frequency {
                break;
            }

            let merged_id = BYTE_TOKEN_BASE + BYTE_VOCAB_SIZE as u32 + merges.len() as u32;
            let left_bytes = token_bytes
                .get(pair.0 as usize)
                .and_then(|value| value.as_ref())
                .ok_or_else(|| {
                    MjTokenizerError::InvalidConfig(format!(
                        "merge references unknown left token id {}",
                        pair.0
                    ))
                })?;
            let right_bytes = token_bytes
                .get(pair.1 as usize)
                .and_then(|value| value.as_ref())
                .ok_or_else(|| {
                    MjTokenizerError::InvalidConfig(format!(
                        "merge references unknown right token id {}",
                        pair.1
                    ))
                })?;
            let mut merged_bytes = left_bytes.clone();
            merged_bytes.extend_from_slice(right_bytes);
            if token_bytes.len() != merged_id as usize {
                return Err(MjTokenizerError::InvalidConfig(
                    "internal BPE token id allocation became inconsistent".to_string(),
                ));
            }
            token_bytes.push(Some(merged_bytes));
            merge_ranks.insert(pair, merged_id);
            merges.push(MergeRule {
                left: pair.0,
                right: pair.1,
                merged: merged_id,
            });

            for sequence in &mut sequences {
                apply_merge(sequence, pair, merged_id);
            }
        }

        Ok(Self {
            config,
            special_tokens: SpecialTokens::default(),
            merges,
            merge_ranks,
            token_bytes,
        })
    }

    pub fn new(config: ByteBpeConfig, merges: Vec<MergeRule>) -> Result<Self> {
        let mut token_bytes = base_token_bytes();
        let mut merge_ranks = BTreeMap::new();
        let mut seen_pairs = BTreeMap::new();
        let mut seen_ids = BTreeMap::new();
        let expected_base = BYTE_TOKEN_BASE + BYTE_VOCAB_SIZE as u32;

        for (index, rule) in merges.iter().copied().enumerate() {
            let expected_id = expected_base + index as u32;
            if rule.merged != expected_id {
                return Err(MjTokenizerError::InvalidFormat {
                    path: std::path::PathBuf::from("<memory>"),
                    line: index + 1,
                    message: format!(
                        "merge id must be contiguous: expected {expected_id}, got {}",
                        rule.merged
                    ),
                });
            }
            if is_special_id(rule.left) || is_special_id(rule.right) || is_special_id(rule.merged) {
                return Err(MjTokenizerError::InvalidFormat {
                    path: std::path::PathBuf::from("<memory>"),
                    line: index + 1,
                    message: "special tokens cannot participate in merges".to_string(),
                });
            }
            if rule.left >= expected_id || rule.right >= expected_id {
                return Err(MjTokenizerError::InvalidFormat {
                    path: std::path::PathBuf::from("<memory>"),
                    line: index + 1,
                    message: format!(
                        "merge references unknown token id(s): left={}, right={}, merged={}",
                        rule.left, rule.right, rule.merged
                    ),
                });
            }
            if let Some(previous) = seen_pairs.insert((rule.left, rule.right), rule.merged) {
                return Err(MjTokenizerError::InvalidFormat {
                    path: std::path::PathBuf::from("<memory>"),
                    line: index + 1,
                    message: format!(
                        "duplicate merge pair ({}, {}) previously mapped to {}",
                        rule.left, rule.right, previous
                    ),
                });
            }
            if let Some(previous) = seen_ids.insert(rule.merged, (rule.left, rule.right)) {
                return Err(MjTokenizerError::InvalidFormat {
                    path: std::path::PathBuf::from("<memory>"),
                    line: index + 1,
                    message: format!(
                        "duplicate merged id {} also used by ({}, {})",
                        rule.merged, previous.0, previous.1
                    ),
                });
            }

            let left_bytes = token_bytes
                .get(rule.left as usize)
                .and_then(|value| value.as_ref())
                .ok_or_else(|| MjTokenizerError::InvalidFormat {
                    path: std::path::PathBuf::from("<memory>"),
                    line: index + 1,
                    message: format!("unknown left token id {}", rule.left),
                })?;
            let right_bytes = token_bytes
                .get(rule.right as usize)
                .and_then(|value| value.as_ref())
                .ok_or_else(|| MjTokenizerError::InvalidFormat {
                    path: std::path::PathBuf::from("<memory>"),
                    line: index + 1,
                    message: format!("unknown right token id {}", rule.right),
                })?;
            let mut merged_bytes = left_bytes.clone();
            merged_bytes.extend_from_slice(right_bytes);
            token_bytes.push(Some(merged_bytes));
            merge_ranks.insert((rule.left, rule.right), rule.merged);
        }

        Ok(Self {
            config,
            special_tokens: SpecialTokens::default(),
            merges,
            merge_ranks,
            token_bytes,
        })
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.encode_with_config(text, self.config)
    }

    pub fn encode_with_config(&self, text: &str, config: ByteBpeConfig) -> Vec<u32> {
        let mut ids = text
            .as_bytes()
            .iter()
            .map(|byte| BYTE_TOKEN_BASE + u32::from(*byte))
            .collect::<Vec<_>>();

        while let Some((pair_index, merged_id)) = self.best_merge_in(&ids) {
            ids.splice(pair_index..pair_index + 2, [merged_id]);
        }

        let mut output = Vec::with_capacity(ids.len() + 2);
        if config.add_bos {
            output.push(self.special_tokens.bos());
        }
        output.extend(ids);
        if config.add_eos {
            output.push(self.special_tokens.eos());
        }
        output
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let mut bytes = Vec::new();
        for &id in ids {
            if id == self.special_tokens.pad()
                || id == self.special_tokens.bos()
                || id == self.special_tokens.eos()
            {
                continue;
            }
            if id == self.special_tokens.unk() {
                bytes.extend_from_slice("\u{FFFD}".as_bytes());
                continue;
            }
            let token = self
                .token_bytes
                .get(id as usize)
                .and_then(|value| value.as_ref())
                .ok_or_else(|| MjTokenizerError::InvalidTokenId {
                    id,
                    vocab_size: self.vocab_size(),
                })?;
            bytes.extend_from_slice(token);
        }

        String::from_utf8(bytes).map_err(|err| MjTokenizerError::InvalidUtf8 {
            message: err.to_string(),
        })
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let mut output = String::new();
        let _ = writeln!(output, "{BPE_FILE_HEADER}");
        let _ = writeln!(output, "version {BPE_VERSION}");
        let _ = writeln!(output, "add_bos {}", self.config.add_bos);
        let _ = writeln!(output, "add_eos {}", self.config.add_eos);
        for (id, name) in self.special_tokens.entries() {
            let _ = writeln!(output, "special {id} {name}");
        }
        for byte in 0u16..=255 {
            let id = BYTE_TOKEN_BASE + u32::from(byte as u8);
            let _ = writeln!(output, "byte {id} {byte}");
        }
        for rule in &self.merges {
            let _ = writeln!(output, "merge {} {} {}", rule.left, rule.right, rule.merged);
        }
        write_contents(path, &output)
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let data = fs::read_to_string(path).map_err(|source| MjTokenizerError::Io {
            operation: "read tokenizer file",
            path: path.to_path_buf(),
            source,
        })?;

        let mut lines = data.lines();
        let header = lines
            .next()
            .ok_or_else(|| invalid_format(path, 1, "missing BPE tokenizer header".to_string()))?;
        if header.trim() != BPE_FILE_HEADER {
            return Err(invalid_format(
                path,
                1,
                format!("expected header {BPE_FILE_HEADER:?}, got {header:?}"),
            ));
        }

        let mut version = None;
        let mut add_bos = None;
        let mut add_eos = None;
        let mut specials = BTreeMap::new();
        let mut bytes_seen = BTreeMap::new();
        let mut merges = Vec::new();

        for (index, raw_line) in lines.enumerate() {
            let line_number = index + 2;
            let line = raw_line.trim();
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let fields: Vec<&str> = line.split_whitespace().collect();
            match fields.as_slice() {
                ["version", value] => {
                    if version.is_some() {
                        return Err(invalid_format(
                            path,
                            line_number,
                            "duplicate BPE version record".to_string(),
                        ));
                    }
                    let parsed = parse_u32(path, line_number, value, "version")?;
                    if parsed != BPE_VERSION {
                        return Err(invalid_format(
                            path,
                            line_number,
                            format!("unsupported BPE version {parsed}, expected {BPE_VERSION}"),
                        ));
                    }
                    version = Some(parsed);
                }
                ["add_bos", value] => {
                    if add_bos.is_some() {
                        return Err(invalid_format(
                            path,
                            line_number,
                            "duplicate add_bos record".to_string(),
                        ));
                    }
                    add_bos = Some(parse_bool(path, line_number, value)?);
                }
                ["add_eos", value] => {
                    if add_eos.is_some() {
                        return Err(invalid_format(
                            path,
                            line_number,
                            "duplicate add_eos record".to_string(),
                        ));
                    }
                    add_eos = Some(parse_bool(path, line_number, value)?);
                }
                ["special", id, name] => {
                    let id = parse_u32(path, line_number, id, "special token id")?;
                    let expected = SpecialTokens::default().id(name).ok_or_else(|| {
                        invalid_format(path, line_number, format!("unknown special token {name:?}"))
                    })?;
                    if id != expected {
                        return Err(invalid_format(
                            path,
                            line_number,
                            format!("special token {name:?} must use id {expected}, got {id}"),
                        ));
                    }
                    if specials.insert(id, name.to_string()).is_some() {
                        return Err(invalid_format(
                            path,
                            line_number,
                            format!("duplicate special token id {id}"),
                        ));
                    }
                }
                ["byte", id, value] => {
                    let id = parse_u32(path, line_number, id, "byte token id")?;
                    let byte = parse_u32(path, line_number, value, "byte value")?;
                    if byte > 255 {
                        return Err(invalid_format(
                            path,
                            line_number,
                            format!("byte value must be in 0..=255, got {byte}"),
                        ));
                    }
                    let expected_id = BYTE_TOKEN_BASE + byte;
                    if id != expected_id {
                        return Err(invalid_format(
                            path,
                            line_number,
                            format!("byte {byte} must use id {expected_id}, got {id}"),
                        ));
                    }
                    if bytes_seen.insert(byte as u8, id).is_some() {
                        return Err(invalid_format(
                            path,
                            line_number,
                            format!("duplicate byte token {byte}"),
                        ));
                    }
                }
                ["merge", left, right, merged] => {
                    merges.push(MergeRule {
                        left: parse_u32(path, line_number, left, "merge left id")?,
                        right: parse_u32(path, line_number, right, "merge right id")?,
                        merged: parse_u32(path, line_number, merged, "merged id")?,
                    });
                }
                _ => {
                    return Err(invalid_format(
                        path,
                        line_number,
                        format!("unrecognized BPE record {line:?}"),
                    ));
                }
            }
        }

        if version.is_none() {
            return Err(invalid_format(
                path,
                1,
                "missing BPE version record".to_string(),
            ));
        }
        let special = SpecialTokens::default();
        for (id, _) in special.entries() {
            if !specials.contains_key(&id) {
                return Err(invalid_format(
                    path,
                    1,
                    format!("missing special token id {id}"),
                ));
            }
        }
        if bytes_seen.len() != BYTE_VOCAB_SIZE {
            return Err(invalid_format(
                path,
                1,
                format!(
                    "expected {BYTE_VOCAB_SIZE} byte tokens, found {}",
                    bytes_seen.len()
                ),
            ));
        }

        let config = ByteBpeConfig {
            add_bos: add_bos.unwrap_or(false),
            add_eos: add_eos.unwrap_or(false),
        };
        Self::new(config, merges).map_err(|err| match err {
            MjTokenizerError::InvalidFormat { line, message, .. } => {
                MjTokenizerError::InvalidFormat {
                    path: path.to_path_buf(),
                    line,
                    message,
                }
            }
            other => other,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.token_bytes.len()
    }

    pub fn config(&self) -> ByteBpeConfig {
        self.config
    }

    pub fn special_tokens(&self) -> SpecialTokens {
        self.special_tokens
    }

    pub fn merges(&self) -> &[MergeRule] {
        &self.merges
    }

    pub fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        self.token_bytes
            .get(id as usize)
            .and_then(|value| value.as_deref())
    }

    fn best_merge_in(&self, ids: &[u32]) -> Option<(usize, u32)> {
        let mut best: Option<(usize, u32, u32)> = None; // index, merged_id, rank
        for index in 0..ids.len().saturating_sub(1) {
            let pair = (ids[index], ids[index + 1]);
            if let Some(&merged) = self.merge_ranks.get(&pair) {
                let rank = merged;
                match best {
                    None => best = Some((index, merged, rank)),
                    Some((_, _, best_rank)) if rank < best_rank => {
                        best = Some((index, merged, rank));
                    }
                    _ => {}
                }
            }
        }
        best.map(|(index, merged, _)| (index, merged))
    }
}

fn base_token_bytes() -> Vec<Option<Vec<u8>>> {
    let mut tokens = vec![None; BYTE_TOKEN_BASE as usize];
    for byte in 0u16..=255 {
        tokens.push(Some(vec![byte as u8]));
    }
    tokens
}

fn is_special_id(id: u32) -> bool {
    SpecialTokens::default().is_special(id)
}

fn best_pair(sequences: &[Vec<u32>]) -> Option<((u32, u32), usize)> {
    let mut counts: BTreeMap<(u32, u32), usize> = BTreeMap::new();
    for sequence in sequences {
        for window in sequence.windows(2) {
            let pair = (window[0], window[1]);
            *counts.entry(pair).or_insert(0) += 1;
        }
    }

    let mut best: Option<((u32, u32), usize)> = None;
    for (pair, count) in counts {
        match best {
            None => best = Some((pair, count)),
            Some((best_pair, best_count)) => {
                if count > best_count || (count == best_count && pair < best_pair) {
                    best = Some((pair, count));
                }
            }
        }
    }
    best
}

fn apply_merge(sequence: &mut Vec<u32>, pair: (u32, u32), merged: u32) {
    if sequence.len() < 2 {
        return;
    }
    let mut output = Vec::with_capacity(sequence.len());
    let mut index = 0;
    while index < sequence.len() {
        if index + 1 < sequence.len() && sequence[index] == pair.0 && sequence[index + 1] == pair.1
        {
            output.push(merged);
            index += 2;
        } else {
            output.push(sequence[index]);
            index += 1;
        }
    }
    *sequence = output;
}

fn parse_bool(path: &Path, line: usize, value: &str) -> Result<bool> {
    match value {
        "true" => Ok(true),
        "false" => Ok(false),
        _ => Err(invalid_format(
            path,
            line,
            format!("expected boolean true/false, got {value:?}"),
        )),
    }
}

fn parse_u32(path: &Path, line: usize, value: &str, field: &str) -> Result<u32> {
    value
        .parse::<u32>()
        .map_err(|_| invalid_format(path, line, format!("invalid {field} {value:?}")))
}

fn invalid_format(path: &Path, line: usize, message: String) -> MjTokenizerError {
    MjTokenizerError::InvalidFormat {
        path: path.to_path_buf(),
        line,
        message,
    }
}

fn write_contents(path: &Path, contents: &str) -> Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|source| MjTokenizerError::Io {
                operation: "create tokenizer directory",
                path: parent.to_path_buf(),
                source,
            })?;
        }
    }
    fs::write(path, contents).map_err(|source| MjTokenizerError::Io {
        operation: "write tokenizer file",
        path: path.to_path_buf(),
        source,
    })
}
