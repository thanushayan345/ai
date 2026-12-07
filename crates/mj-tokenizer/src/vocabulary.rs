use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use crate::error::{MjTokenizerError, Result};

pub const PAD_TOKEN: &str = "<pad>";
pub const UNK_TOKEN: &str = "<unk>";
pub const BOS_TOKEN: &str = "<bos>";
pub const EOS_TOKEN: &str = "<eos>";

pub const PAD_ID: u32 = 0;
pub const UNK_ID: u32 = 1;
pub const BOS_ID: u32 = 2;
pub const EOS_ID: u32 = 3;
pub const SPECIAL_TOKEN_COUNT: usize = 4;

const FILE_HEADER: &str = "minijarvis-tokenizer 1";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpecialTokens {
    pad: u32,
    unk: u32,
    bos: u32,
    eos: u32,
}

impl SpecialTokens {
    pub const fn new() -> Self {
        Self {
            pad: PAD_ID,
            unk: UNK_ID,
            bos: BOS_ID,
            eos: EOS_ID,
        }
    }

    pub const fn pad(self) -> u32 {
        self.pad
    }

    pub const fn unk(self) -> u32 {
        self.unk
    }

    pub const fn bos(self) -> u32 {
        self.bos
    }

    pub const fn eos(self) -> u32 {
        self.eos
    }

    pub const fn count(self) -> usize {
        SPECIAL_TOKEN_COUNT
    }

    pub fn entries(self) -> [(u32, &'static str); SPECIAL_TOKEN_COUNT] {
        [
            (self.pad, PAD_TOKEN),
            (self.unk, UNK_TOKEN),
            (self.bos, BOS_TOKEN),
            (self.eos, EOS_TOKEN),
        ]
    }

    pub fn name(self, id: u32) -> Option<&'static str> {
        if id == self.pad {
            Some(PAD_TOKEN)
        } else if id == self.unk {
            Some(UNK_TOKEN)
        } else if id == self.bos {
            Some(BOS_TOKEN)
        } else if id == self.eos {
            Some(EOS_TOKEN)
        } else {
            None
        }
    }

    pub fn id(self, name: &str) -> Option<u32> {
        if name == PAD_TOKEN {
            Some(self.pad)
        } else if name == UNK_TOKEN {
            Some(self.unk)
        } else if name == BOS_TOKEN {
            Some(self.bos)
        } else if name == EOS_TOKEN {
            Some(self.eos)
        } else {
            None
        }
    }

    pub const fn is_special(self, id: u32) -> bool {
        id == self.pad || id == self.unk || id == self.bos || id == self.eos
    }
}

impl Default for SpecialTokens {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Debug)]
pub struct Vocabulary {
    char_to_id: BTreeMap<char, u32>,
    id_to_char: Vec<Option<char>>,
    special_tokens: SpecialTokens,
}

impl Vocabulary {
    pub fn from_chars(chars: impl IntoIterator<Item = char>) -> Self {
        let unique_chars: BTreeSet<char> = chars.into_iter().collect();
        let special_tokens = SpecialTokens::default();
        let mut char_to_id = BTreeMap::new();
        let mut id_to_char = vec![None; special_tokens.count()];

        for (offset, character) in unique_chars.into_iter().enumerate() {
            let id = special_tokens.count() as u32 + offset as u32;
            char_to_id.insert(character, id);
            id_to_char.push(Some(character));
        }

        Self {
            char_to_id,
            id_to_char,
            special_tokens,
        }
    }

    pub fn from_char_entries(entries: impl IntoIterator<Item = (u32, char)>) -> Result<Self> {
        let special_tokens = SpecialTokens::default();
        let mut by_id = BTreeMap::new();
        let mut seen_chars = BTreeSet::new();
        for (id, character) in entries {
            if by_id.insert(id, character).is_some() {
                return Err(MjTokenizerError::InvalidArtifact {
                    message: format!("duplicate character token id {id}"),
                });
            }
            if !seen_chars.insert(character) {
                return Err(MjTokenizerError::InvalidArtifact {
                    message: format!("duplicate character U+{:04X}", character as u32),
                });
            }
        }
        let vocab_size = special_tokens.count() + by_id.len();
        let mut id_to_char = vec![None; vocab_size];
        let mut char_to_id = BTreeMap::new();
        for (offset, (id, character)) in by_id.into_iter().enumerate() {
            let expected_id = special_tokens.count() as u32 + offset as u32;
            if id != expected_id {
                return Err(MjTokenizerError::InvalidArtifact {
                    message: format!(
                        "character token ids must be contiguous from {expected_id}, got {id}"
                    ),
                });
            }
            id_to_char[id as usize] = Some(character);
            char_to_id.insert(character, id);
        }
        Ok(Self {
            char_to_id,
            id_to_char,
            special_tokens,
        })
    }

    pub fn len(&self) -> usize {
        self.id_to_char.len()
    }

    pub fn is_empty(&self) -> bool {
        self.id_to_char.is_empty()
    }

    pub fn vocab_size(&self) -> usize {
        self.len()
    }

    pub fn special_tokens(&self) -> SpecialTokens {
        self.special_tokens
    }

    pub fn char_id(&self, character: char) -> Option<u32> {
        self.char_to_id.get(&character).copied()
    }

    pub fn id_to_char(&self, id: u32) -> Option<char> {
        self.id_to_char.get(id as usize).copied().flatten()
    }

    pub fn contains_char(&self, character: char) -> bool {
        self.char_to_id.contains_key(&character)
    }

    pub fn char_entries(&self) -> impl Iterator<Item = (u32, char)> + '_ {
        self.id_to_char
            .iter()
            .enumerate()
            .filter_map(|(id, character)| character.map(|character| (id as u32, character)))
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let contents = self.render(None);
        write_contents(path.as_ref(), &contents)
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        Ok(parse_file(path.as_ref())?.vocabulary)
    }

    pub(crate) fn render(&self, config: Option<(bool, bool)>) -> String {
        let mut output = String::new();
        let _ = writeln!(output, "{FILE_HEADER}");

        if let Some((add_bos, add_eos)) = config {
            let _ = writeln!(output, "add_bos {add_bos}");
            let _ = writeln!(output, "add_eos {add_eos}");
        }

        for (id, name) in self.special_tokens.entries() {
            let _ = writeln!(output, "special {id} {name}");
        }

        for (id, character) in self.char_entries() {
            let _ = writeln!(output, "char {id} {}", character as u32);
        }

        output
    }
}

pub(crate) struct ParsedVocabularyFile {
    pub(crate) vocabulary: Vocabulary,
    pub(crate) add_bos: Option<bool>,
    pub(crate) add_eos: Option<bool>,
}

pub(crate) fn write_contents(path: &Path, contents: &str) -> Result<()> {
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

pub(crate) fn parse_file(path: &Path) -> Result<ParsedVocabularyFile> {
    let data = fs::read_to_string(path).map_err(|source| MjTokenizerError::Io {
        operation: "read tokenizer file",
        path: path.to_path_buf(),
        source,
    })?;

    let mut lines = data.lines();
    let header = lines
        .next()
        .ok_or_else(|| invalid_format(path, 1, "missing tokenizer file header".to_string()))?;

    if header.trim() != FILE_HEADER {
        return Err(invalid_format(
            path,
            1,
            format!("expected header {FILE_HEADER:?}, got {header:?}"),
        ));
    }

    let mut add_bos = None;
    let mut add_eos = None;
    let mut specials = BTreeMap::new();
    let mut characters = BTreeMap::new();
    let mut seen_characters = BTreeMap::new();

    for (index, raw_line) in lines.enumerate() {
        let line_number = index + 2;
        let line = raw_line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }

        let fields: Vec<&str> = line.split_whitespace().collect();
        match fields.as_slice() {
            ["add_bos", value] => {
                add_bos = Some(parse_bool(path, line_number, value)?);
            }
            ["add_eos", value] => {
                add_eos = Some(parse_bool(path, line_number, value)?);
            }
            ["special", id, name] => {
                let id = parse_id(path, line_number, id)?;
                let expected_id = SpecialTokens::default().id(name).ok_or_else(|| {
                    invalid_format(path, line_number, format!("unknown special token {name:?}"))
                })?;

                if id != expected_id {
                    return Err(invalid_format(
                        path,
                        line_number,
                        format!("special token {name:?} must use id {expected_id}, got {id}"),
                    ));
                }

                if specials.insert(id, (*name).to_string()).is_some() {
                    return Err(invalid_format(
                        path,
                        line_number,
                        format!("duplicate special token id {id}"),
                    ));
                }
            }
            ["char", id, codepoint] => {
                let id = parse_id(path, line_number, id)?;
                let codepoint = parse_id(path, line_number, codepoint)?;
                let character = char::from_u32(codepoint).ok_or_else(|| {
                    invalid_format(
                        path,
                        line_number,
                        format!("invalid Unicode scalar value {codepoint}"),
                    )
                })?;

                if characters.insert(id, character).is_some() {
                    return Err(invalid_format(
                        path,
                        line_number,
                        format!("duplicate character token id {id}"),
                    ));
                }

                if let Some(previous_id) = seen_characters.insert(character, id) {
                    return Err(invalid_format(
                        path,
                        line_number,
                        format!("character U+{codepoint:04X} already has token id {previous_id}"),
                    ));
                }
            }
            _ => {
                return Err(invalid_format(
                    path,
                    line_number,
                    format!("unrecognized tokenizer record {line:?}"),
                ));
            }
        }
    }

    let special_tokens = SpecialTokens::default();
    for (id, name) in special_tokens.entries() {
        if specials.get(&id).map(String::as_str) != Some(name) {
            return Err(invalid_format(
                path,
                1,
                format!("missing special token {name:?} with id {id}"),
            ));
        }
    }

    if specials.len() != special_tokens.count() {
        return Err(invalid_format(
            path,
            1,
            format!(
                "expected {} special tokens, found {}",
                special_tokens.count(),
                specials.len()
            ),
        ));
    }

    let vocab_size = special_tokens.count() + characters.len();
    let mut id_to_char = vec![None; vocab_size];
    let mut char_to_id = BTreeMap::new();

    for (offset, (id, character)) in characters.into_iter().enumerate() {
        let expected_id = special_tokens.count() as u32 + offset as u32;
        if id != expected_id {
            return Err(invalid_format(
                path,
                1,
                format!("character token ids must be contiguous from {expected_id}, got {id}"),
            ));
        }

        id_to_char[id as usize] = Some(character);
        char_to_id.insert(character, id);
    }

    Ok(ParsedVocabularyFile {
        vocabulary: Vocabulary {
            char_to_id,
            id_to_char,
            special_tokens,
        },
        add_bos,
        add_eos,
    })
}

fn parse_id(path: &Path, line: usize, value: &str) -> Result<u32> {
    value.parse::<u32>().map_err(|_| {
        invalid_format(
            path,
            line,
            format!("expected a non-negative integer, got {value:?}"),
        )
    })
}

fn parse_bool(path: &Path, line: usize, value: &str) -> Result<bool> {
    match value {
        "true" => Ok(true),
        "false" => Ok(false),
        _ => Err(invalid_format(
            path,
            line,
            format!("expected true or false, got {value:?}"),
        )),
    }
}

fn invalid_format(path: &Path, line: usize, message: String) -> MjTokenizerError {
    MjTokenizerError::InvalidFormat {
        path: path.to_path_buf(),
        line,
        message,
    }
}
