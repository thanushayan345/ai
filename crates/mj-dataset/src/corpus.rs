//! Reproducible local corpus preparation, auditing, duplicate grouping, and
//! leakage-safe train/validation assignment.

use std::fs;
use std::path::{Path, PathBuf};

use crate::cleaning::CleaningConfig;
use crate::document::{DocumentSplitConfig, TextDocument};
use crate::error::{MjDatasetError, Result};
use crate::loader::{iter_jsonl, load_txt, LoaderConfig, TextFormat};
use crate::split::{DatasetSplit, SplitConfig};

#[derive(Clone, Debug, PartialEq)]
pub struct CorpusConfig {
    pub loader: LoaderConfig,
    pub cleaning: CleaningConfig,
    pub document_split: DocumentSplitConfig,
    pub split: SplitConfig,
}

impl CorpusConfig {
    pub fn new() -> Self {
        Self {
            loader: LoaderConfig::default(),
            cleaning: CleaningConfig::preserve(),
            document_split: DocumentSplitConfig::none(),
            split: SplitConfig::default(),
        }
    }

    pub fn with_loader(mut self, loader: LoaderConfig) -> Self {
        self.loader = loader;
        self
    }

    pub const fn with_cleaning(mut self, cleaning: CleaningConfig) -> Self {
        self.cleaning = cleaning;
        self
    }

    pub fn with_document_split(mut self, document_split: DocumentSplitConfig) -> Self {
        self.document_split = document_split;
        self
    }

    pub const fn with_split(mut self, split: SplitConfig) -> Self {
        self.split = split;
        self
    }

    pub fn validate(&self) -> Result<()> {
        self.split.validate()
    }
}

impl Default for CorpusConfig {
    fn default() -> Self {
        Self::new()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CorpusIssueKind {
    Io,
    UnsupportedFile,
    SymbolicLink,
    InvalidUtf8,
    InvalidJson,
    MissingTextField,
    NonStringTextField,
    Other,
}

impl CorpusIssueKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Io => "io",
            Self::UnsupportedFile => "unsupported_file",
            Self::SymbolicLink => "symbolic_link",
            Self::InvalidUtf8 => "invalid_utf8",
            Self::InvalidJson => "invalid_json",
            Self::MissingTextField => "missing_text_field",
            Self::NonStringTextField => "non_string_text_field",
            Self::Other => "other",
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CorpusIssue {
    pub kind: CorpusIssueKind,
    pub path: PathBuf,
    pub line: Option<usize>,
    pub message: String,
}

impl CorpusIssue {
    fn from_dataset_error(error: MjDatasetError, root: &Path) -> Self {
        let (kind, path, line) = match &error {
            MjDatasetError::Io { path, .. } => (CorpusIssueKind::Io, path.clone(), None),
            MjDatasetError::UnsupportedFormat { path } => {
                (CorpusIssueKind::UnsupportedFile, path.clone(), None)
            }
            MjDatasetError::InvalidUtf8 { path, line, .. } => {
                (CorpusIssueKind::InvalidUtf8, path.clone(), Some(*line))
            }
            MjDatasetError::InvalidJson { path, line, .. } => {
                (CorpusIssueKind::InvalidJson, path.clone(), Some(*line))
            }
            MjDatasetError::MissingTextField { path, line, .. } => {
                (CorpusIssueKind::MissingTextField, path.clone(), Some(*line))
            }
            MjDatasetError::NonStringTextField { path, line, .. } => (
                CorpusIssueKind::NonStringTextField,
                path.clone(),
                Some(*line),
            ),
            MjDatasetError::InvalidConfig { .. }
            | MjDatasetError::InvalidTokenId { .. }
            | MjDatasetError::Tokenizer { .. } => (CorpusIssueKind::Other, PathBuf::new(), None),
        };

        Self {
            kind,
            path: display_path(&path, root),
            line,
            message: error.to_string(),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CorpusDocument {
    document: TextDocument,
    original_index: usize,
    split: DatasetSplit,
    duplicate_group: usize,
}

impl CorpusDocument {
    pub fn document(&self) -> &TextDocument {
        &self.document
    }

    pub fn id(&self) -> &str {
        self.document.id()
    }

    pub fn source(&self) -> &Path {
        self.document.source()
    }

    pub fn record(&self) -> usize {
        self.document.record()
    }

    pub fn text(&self) -> &str {
        self.document.text()
    }

    pub fn original_index(&self) -> usize {
        self.original_index
    }

    pub fn split(&self) -> DatasetSplit {
        self.split
    }

    pub fn duplicate_group(&self) -> usize {
        self.duplicate_group
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DuplicateGroup {
    index: usize,
    canonical_document: usize,
    members: Vec<usize>,
    split: DatasetSplit,
}

impl DuplicateGroup {
    pub fn index(&self) -> usize {
        self.index
    }

    pub fn canonical_document(&self) -> usize {
        self.canonical_document
    }

    pub fn members(&self) -> &[usize] {
        &self.members
    }

    pub fn split(&self) -> DatasetSplit {
        self.split
    }

    pub fn is_duplicate_group(&self) -> bool {
        self.members.len() > 1
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct LengthStats {
    pub count: usize,
    pub total: usize,
    pub average: f64,
    pub min: usize,
    pub median: f64,
    pub p90: usize,
    pub p99: usize,
    pub max: usize,
}

pub fn length_stats(lengths: &[usize]) -> LengthStats {
    if lengths.is_empty() {
        return LengthStats {
            count: 0,
            total: 0,
            average: 0.0,
            min: 0,
            median: 0.0,
            p90: 0,
            p99: 0,
            max: 0,
        };
    }

    let mut sorted = lengths.to_vec();
    sorted.sort_unstable();
    let count = sorted.len();
    let total = sorted.iter().sum::<usize>();
    let median = if count.is_multiple_of(2) {
        (sorted[count / 2 - 1] + sorted[count / 2]) as f64 / 2.0
    } else {
        sorted[count / 2] as f64
    };

    LengthStats {
        count,
        total,
        average: total as f64 / count as f64,
        min: sorted[0],
        median,
        p90: nearest_rank(&sorted, 90),
        p99: nearest_rank(&sorted, 99),
        max: sorted[count - 1],
    }
}

fn nearest_rank(sorted: &[usize], percentile: usize) -> usize {
    let rank = (percentile * sorted.len()).div_ceil(100).max(1);
    sorted[rank - 1]
}

#[derive(Clone, Debug, PartialEq)]
pub struct CorpusAudit {
    pub input_files: usize,
    pub source_documents: usize,
    pub documents: usize,
    pub original_utf8_bytes: usize,
    pub cleaned_utf8_bytes: usize,
    pub empty_documents: usize,
    pub whitespace_only_documents: usize,
    pub original_empty_documents: usize,
    pub original_whitespace_only_documents: usize,
    pub duplicate_documents: usize,
    pub documents_in_duplicate_groups: usize,
    pub duplicate_groups: usize,
    pub duplicate_groups_spanning_naive_split: usize,
    pub duplicate_documents_spanning_naive_split: usize,
    pub duplicate_documents_crossing_final_split: usize,
    pub invalid_records: usize,
    pub lengths: LengthStats,
    pub tamil_codepoints: usize,
    pub latin_codepoints: usize,
    pub digit_codepoints: usize,
    pub punctuation_codepoints: usize,
    pub whitespace_codepoints: usize,
    pub other_codepoints: usize,
    pub documents_with_tamil: usize,
    pub documents_with_latin: usize,
    pub mixed_tamil_latin_documents: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Corpus {
    config: CorpusConfig,
    original_documents: Vec<TextDocument>,
    documents: Vec<CorpusDocument>,
    duplicate_groups: Vec<DuplicateGroup>,
    issues: Vec<CorpusIssue>,
    audit: CorpusAudit,
}

impl Corpus {
    pub fn from_directory(root: impl AsRef<Path>, config: CorpusConfig) -> Result<Self> {
        config.validate()?;
        let root = root.as_ref();
        let mut files = Vec::new();
        let mut issues = Vec::new();
        collect_corpus_files(root, root, &mut files, &mut issues)?;
        files.sort();

        let mut original_documents = Vec::new();
        for path in &files {
            match TextFormat::from_path(path) {
                Ok(TextFormat::Txt) => match load_txt(path) {
                    Ok(documents) => original_documents.extend(documents),
                    Err(error) => issues.push(CorpusIssue::from_dataset_error(error, root)),
                },
                Ok(TextFormat::Jsonl) => match iter_jsonl(path, &config.loader) {
                    Ok(iterator) => {
                        for document in iterator {
                            match document {
                                Ok(document) => original_documents.push(document),
                                Err(error) => {
                                    issues.push(CorpusIssue::from_dataset_error(error, root));
                                }
                            }
                        }
                    }
                    Err(error) => issues.push(CorpusIssue::from_dataset_error(error, root)),
                },
                Err(error) => issues.push(CorpusIssue::from_dataset_error(error, root)),
            }
        }

        Self::prepare(original_documents, files.len(), config, issues)
    }

    pub fn from_documents(
        documents: impl IntoIterator<Item = TextDocument>,
        config: CorpusConfig,
    ) -> Result<Self> {
        config.validate()?;
        Self::prepare(documents.into_iter().collect(), 0, config, Vec::new())
    }

    fn prepare(
        original_documents: Vec<TextDocument>,
        input_files: usize,
        config: CorpusConfig,
        issues: Vec<CorpusIssue>,
    ) -> Result<Self> {
        let mut documents = Vec::new();
        for (original_index, original) in original_documents.iter().enumerate() {
            let cleaned = config.cleaning.clean(original.text());
            let parts = config.document_split.split(original, &cleaned);
            for part in parts {
                documents.push(CorpusDocument {
                    document: part,
                    original_index,
                    split: DatasetSplit::Train,
                    duplicate_group: 0,
                });
            }
        }

        let mut order = (0..documents.len()).collect::<Vec<_>>();
        order.sort_by(|&left, &right| {
            documents[left]
                .text()
                .cmp(documents[right].text())
                .then_with(|| documents[left].id().cmp(documents[right].id()))
                .then_with(|| left.cmp(&right))
        });

        let mut duplicate_groups = Vec::new();
        let mut start = 0;
        while start < order.len() {
            let mut end = start + 1;
            while end < order.len()
                && documents[order[end]].text() == documents[order[start]].text()
            {
                end += 1;
            }

            let mut members = order[start..end].to_vec();
            members.sort_by(|&left, &right| {
                documents[left]
                    .id()
                    .cmp(documents[right].id())
                    .then_with(|| left.cmp(&right))
            });
            let canonical_document = members[0];
            let split = config.split.assign(documents[canonical_document].id());
            let index = duplicate_groups.len();
            for &member in &members {
                documents[member].split = split;
                documents[member].duplicate_group = index;
            }
            duplicate_groups.push(DuplicateGroup {
                index,
                canonical_document,
                members,
                split,
            });
            start = end;
        }

        let audit = audit_corpus(
            &original_documents,
            &documents,
            &duplicate_groups,
            &config,
            input_files,
            issues.len(),
        );

        Ok(Self {
            config,
            original_documents,
            documents,
            duplicate_groups,
            issues,
            audit,
        })
    }

    pub fn config(&self) -> &CorpusConfig {
        &self.config
    }

    pub fn original_documents(&self) -> &[TextDocument] {
        &self.original_documents
    }

    pub fn documents(&self) -> &[CorpusDocument] {
        &self.documents
    }

    pub fn duplicate_groups(&self) -> &[DuplicateGroup] {
        &self.duplicate_groups
    }

    pub fn issues(&self) -> &[CorpusIssue] {
        &self.issues
    }

    pub fn audit(&self) -> &CorpusAudit {
        &self.audit
    }

    pub fn train_documents(&self) -> impl Iterator<Item = &CorpusDocument> {
        self.documents
            .iter()
            .filter(|document| document.split == DatasetSplit::Train)
    }

    pub fn validation_documents(&self) -> impl Iterator<Item = &CorpusDocument> {
        self.documents
            .iter()
            .filter(|document| document.split == DatasetSplit::Validation)
    }

    pub fn training_texts(&self) -> impl Iterator<Item = &str> {
        self.train_documents().map(CorpusDocument::text)
    }

    pub fn validation_texts(&self) -> impl Iterator<Item = &str> {
        self.validation_documents().map(CorpusDocument::text)
    }
}

fn audit_corpus(
    original_documents: &[TextDocument],
    documents: &[CorpusDocument],
    duplicate_groups: &[DuplicateGroup],
    config: &CorpusConfig,
    input_files: usize,
    invalid_records: usize,
) -> CorpusAudit {
    let mut original_utf8_bytes = 0;
    let mut original_empty_documents = 0;
    let mut original_whitespace_only_documents = 0;
    for document in original_documents {
        original_utf8_bytes += document.text().len();
        if document.text().is_empty() {
            original_empty_documents += 1;
        } else if document.text().chars().all(char::is_whitespace) {
            original_whitespace_only_documents += 1;
        }
    }

    let mut cleaned_utf8_bytes = 0;
    let mut empty_documents = 0;
    let mut whitespace_only_documents = 0;
    let mut lengths = Vec::with_capacity(documents.len());
    let mut tamil_codepoints = 0;
    let mut latin_codepoints = 0;
    let mut digit_codepoints = 0;
    let mut punctuation_codepoints = 0;
    let mut whitespace_codepoints = 0;
    let mut other_codepoints = 0;
    let mut documents_with_tamil = 0;
    let mut documents_with_latin = 0;
    let mut mixed_tamil_latin_documents = 0;

    for document in documents {
        let text = document.text();
        cleaned_utf8_bytes += text.len();
        let length = text.chars().count();
        lengths.push(length);

        if text.is_empty() {
            empty_documents += 1;
        } else if text.chars().all(char::is_whitespace) {
            whitespace_only_documents += 1;
        }

        let mut document_tamil = 0;
        let mut document_latin = 0;
        for character in text.chars() {
            match classify_character(character) {
                CharacterClass::Tamil => {
                    tamil_codepoints += 1;
                    document_tamil += 1;
                }
                CharacterClass::Latin => {
                    latin_codepoints += 1;
                    document_latin += 1;
                }
                CharacterClass::Digit => digit_codepoints += 1,
                CharacterClass::Punctuation => punctuation_codepoints += 1,
                CharacterClass::Whitespace => whitespace_codepoints += 1,
                CharacterClass::Other => other_codepoints += 1,
            }
        }

        if document_tamil > 0 {
            documents_with_tamil += 1;
        }
        if document_latin > 0 {
            documents_with_latin += 1;
        }
        if document_tamil > 0 && document_latin > 0 {
            mixed_tamil_latin_documents += 1;
        }
    }

    let mut duplicate_documents = 0;
    let mut documents_in_duplicate_groups = 0;
    let mut duplicate_groups_count = 0;
    let mut duplicate_groups_spanning_naive_split = 0;
    let mut duplicate_documents_spanning_naive_split = 0;
    let mut duplicate_documents_crossing_final_split = 0;

    for group in duplicate_groups {
        if !group.is_duplicate_group() {
            continue;
        }

        duplicate_groups_count += 1;
        duplicate_documents += group.members.len() - 1;
        documents_in_duplicate_groups += group.members.len();

        let mut naive_train = false;
        let mut naive_validation = false;
        let mut final_train = false;
        let mut final_validation = false;
        for &member in &group.members {
            match config.split.assign(documents[member].id()) {
                DatasetSplit::Train => naive_train = true,
                DatasetSplit::Validation => naive_validation = true,
            }
            match documents[member].split {
                DatasetSplit::Train => final_train = true,
                DatasetSplit::Validation => final_validation = true,
            }
        }

        if naive_train && naive_validation {
            duplicate_groups_spanning_naive_split += 1;
            duplicate_documents_spanning_naive_split += group.members.len();
        }
        if final_train && final_validation {
            duplicate_documents_crossing_final_split += group.members.len();
        }
    }

    CorpusAudit {
        input_files,
        source_documents: original_documents.len(),
        documents: documents.len(),
        original_utf8_bytes,
        cleaned_utf8_bytes,
        empty_documents,
        whitespace_only_documents,
        original_empty_documents,
        original_whitespace_only_documents,
        duplicate_documents,
        documents_in_duplicate_groups,
        duplicate_groups: duplicate_groups_count,
        duplicate_groups_spanning_naive_split,
        duplicate_documents_spanning_naive_split,
        duplicate_documents_crossing_final_split,
        invalid_records,
        lengths: length_stats(&lengths),
        tamil_codepoints,
        latin_codepoints,
        digit_codepoints,
        punctuation_codepoints,
        whitespace_codepoints,
        other_codepoints,
        documents_with_tamil,
        documents_with_latin,
        mixed_tamil_latin_documents,
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum CharacterClass {
    Tamil,
    Latin,
    Digit,
    Punctuation,
    Whitespace,
    Other,
}

fn classify_character(character: char) -> CharacterClass {
    if is_tamil(character) {
        CharacterClass::Tamil
    } else if is_latin(character) {
        CharacterClass::Latin
    } else if character.is_numeric() {
        CharacterClass::Digit
    } else if is_punctuation(character) {
        CharacterClass::Punctuation
    } else if character.is_whitespace() {
        CharacterClass::Whitespace
    } else {
        CharacterClass::Other
    }
}

fn is_tamil(character: char) -> bool {
    matches!(character as u32, 0x0B80..=0x0BFF | 0x11FC0..=0x11FFF)
}

fn is_latin(character: char) -> bool {
    matches!(
        character as u32,
        0x0041..=0x005A
            | 0x0061..=0x007A
            | 0x00C0..=0x00D6
            | 0x00D8..=0x00F6
            | 0x00F8..=0x00FF
            | 0x0100..=0x017F
            | 0x0180..=0x024F
            | 0x0250..=0x02AF
            | 0x1D00..=0x1D7F
            | 0x1E00..=0x1EFF
            | 0x2C60..=0x2C7F
            | 0xA720..=0xA7FF
            | 0xAB30..=0xAB6F
            | 0xFB00..=0xFB06
            | 0xFF21..=0xFF3A
            | 0xFF41..=0xFF5A
    )
}

fn is_punctuation(character: char) -> bool {
    character.is_ascii_punctuation()
        || matches!(
            character as u32,
            0x00A1..=0x00BF
                | 0x2000..=0x206F
                | 0x2E00..=0x2E7F
                | 0x3000..=0x303F
                | 0xFE10..=0xFE1F
                | 0xFE30..=0xFE4F
                | 0xFF01..=0xFF0F
                | 0xFF1A..=0xFF20
                | 0xFF3B..=0xFF40
                | 0xFF5B..=0xFF65
        )
}

fn collect_corpus_files(
    root: &Path,
    directory: &Path,
    files: &mut Vec<PathBuf>,
    issues: &mut Vec<CorpusIssue>,
) -> Result<()> {
    let mut entries = fs::read_dir(directory)
        .map_err(|source| MjDatasetError::Io {
            operation: "read corpus directory",
            path: directory.to_path_buf(),
            source,
        })?
        .collect::<std::result::Result<Vec<_>, _>>()
        .map_err(|source| MjDatasetError::Io {
            operation: "read corpus directory entry",
            path: directory.to_path_buf(),
            source,
        })?;
    entries.sort_by_key(|entry| entry.path());

    for entry in entries {
        let path = entry.path();
        let file_type = entry.file_type().map_err(|source| MjDatasetError::Io {
            operation: "inspect corpus directory entry",
            path: path.clone(),
            source,
        })?;

        if file_type.is_dir() {
            collect_corpus_files(root, &path, files, issues)?;
        } else if file_type.is_file() {
            files.push(path);
        } else if file_type.is_symlink() {
            issues.push(CorpusIssue {
                kind: CorpusIssueKind::SymbolicLink,
                path: display_path(&path, root),
                line: None,
                message: "symbolic links are not followed".to_string(),
            });
        }
    }

    Ok(())
}

fn display_path(path: &Path, root: &Path) -> PathBuf {
    path.strip_prefix(root)
        .map(Path::to_path_buf)
        .unwrap_or_else(|_| path.to_path_buf())
}
