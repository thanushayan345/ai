use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use crate::cleaning::{clean_text, CleaningConfig};
use crate::corpus::{CorpusIssue, CorpusIssueKind};
use crate::document::TextDocument;
use crate::error::{MjDatasetError, Result};
use crate::loader::{load_documents_with_config, LoaderConfig};
use crate::split::stable_hash;
use crate::tokenizer::DatasetTokenizer;

/// Deterministic 3-way dataset split assignment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ThreeWaySplit {
    Train,
    Validation,
    Test,
}

impl ThreeWaySplit {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Train => "train",
            Self::Validation => "validation",
            Self::Test => "test",
        }
    }
}

/// Deterministic configuration for 3-way Train / Validation / Test splitting.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ThreeWaySplitConfig {
    pub validation_fraction: f64,
    pub test_fraction: f64,
    pub seed: u64,
}

impl ThreeWaySplitConfig {
    pub const fn new(validation_fraction: f64, test_fraction: f64, seed: u64) -> Self {
        Self {
            validation_fraction,
            test_fraction,
            seed,
        }
    }

    pub fn validate(&self) -> Result<()> {
        for (name, val) in [
            ("validation_fraction", self.validation_fraction),
            ("test_fraction", self.test_fraction),
        ] {
            if !val.is_finite() || !(0.0..=1.0).contains(&val) {
                return Err(MjDatasetError::InvalidConfig {
                    message: format!("{name} must be finite and in [0.0, 1.0], got {val}"),
                });
            }
        }
        if self.validation_fraction + self.test_fraction > 1.0 + 1e-12 {
            return Err(MjDatasetError::InvalidConfig {
                message: format!(
                    "validation_fraction ({}) + test_fraction ({}) must not exceed 1.0",
                    self.validation_fraction, self.test_fraction
                ),
            });
        }
        Ok(())
    }

    pub fn assign(&self, key: &str) -> ThreeWaySplit {
        const BUCKETS: u64 = 1_000_000;
        let val_cutoff = (self.validation_fraction * BUCKETS as f64).round() as u64;
        let test_cutoff =
            ((self.validation_fraction + self.test_fraction) * BUCKETS as f64).round() as u64;
        let bucket = stable_hash(self.seed, key) % BUCKETS;
        if bucket < val_cutoff {
            ThreeWaySplit::Validation
        } else if bucket < test_cutoff {
            ThreeWaySplit::Test
        } else {
            ThreeWaySplit::Train
        }
    }
}

impl Default for ThreeWaySplitConfig {
    fn default() -> Self {
        Self::new(0.1, 0.1, 42)
    }
}

/// Script classification for a prepared document.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CorpusLanguageCategory {
    TamilOnly,
    EnglishOnly,
    CodeSwitched,
    Other,
}

impl CorpusLanguageCategory {
    pub fn classify(text: &str) -> Self {
        let mut has_tamil = false;
        let mut has_latin = false;
        for ch in text.chars() {
            if ('\u{0B80}'..='\u{0BFF}').contains(&ch) {
                has_tamil = true;
            } else if ch.is_ascii_alphabetic() || ('\u{00C0}'..='\u{024F}').contains(&ch) {
                has_latin = true;
            }
            if has_tamil && has_latin {
                return Self::CodeSwitched;
            }
        }
        match (has_tamil, has_latin) {
            (true, false) => Self::TamilOnly,
            (false, true) => Self::EnglishOnly,
            (true, true) => Self::CodeSwitched,
            (false, false) => Self::Other,
        }
    }
}

/// Configuration for [`PreparedCorpus`].
#[derive(Clone, Debug, PartialEq)]
pub struct CorpusPreparationConfig {
    pub loader: LoaderConfig,
    pub cleaning: CleaningConfig,
    pub split: ThreeWaySplitConfig,
    pub deduplicate: bool,
    pub filter_empty: bool,
}

impl Default for CorpusPreparationConfig {
    fn default() -> Self {
        Self {
            loader: LoaderConfig::default(),
            cleaning: CleaningConfig::normalize_whitespace(),
            split: ThreeWaySplitConfig::default(),
            deduplicate: true,
            filter_empty: true,
        }
    }
}

impl CorpusPreparationConfig {
    pub fn validate(&self) -> Result<()> {
        self.split.validate()
    }
}

/// A cleaned, deduplicated document assigned to a 3-way split.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreparedDocument {
    pub id: String,
    pub source: PathBuf,
    pub record: usize,
    pub text: String,
    pub split: ThreeWaySplit,
    pub language: CorpusLanguageCategory,
}

impl PreparedDocument {
    pub fn to_text_document(&self) -> TextDocument {
        TextDocument::new(
            self.id.clone(),
            self.source.clone(),
            self.record,
            self.text.clone(),
        )
    }
}

/// Summary statistics for a [`PreparedCorpus`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PreparedCorpusStats {
    pub input_files: usize,
    pub source_documents: usize,
    pub invalid_records: usize,
    pub filtered_empty_or_whitespace: usize,
    pub removed_duplicates: usize,
    pub kept_documents: usize,
    pub tamil_only_documents: usize,
    pub english_only_documents: usize,
    pub code_switched_documents: usize,
    pub other_documents: usize,
    pub train_documents: usize,
    pub validation_documents: usize,
    pub test_documents: usize,
    pub total_utf8_bytes: usize,
    pub train_utf8_bytes: usize,
    pub validation_utf8_bytes: usize,
    pub test_utf8_bytes: usize,
}

/// Token-level statistics across the 3 splits for a given [`DatasetTokenizer`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TokenSplitStats {
    pub tokenizer_vocab_size: usize,
    pub train_tokens: usize,
    pub validation_tokens: usize,
    pub test_tokens: usize,
    pub total_tokens: usize,
}

/// Cleaned, deduplicated, 3-way split corpus ready for training and evaluation.
#[derive(Clone, Debug, PartialEq)]
pub struct PreparedCorpus {
    config: CorpusPreparationConfig,
    documents: Vec<PreparedDocument>,
    issues: Vec<CorpusIssue>,
    stats: PreparedCorpusStats,
}

impl PreparedCorpus {
    /// Loads all `.txt` and `.jsonl` files under `path` (file or directory) with
    /// UTF-8 validation, cleans, deduplicates, and splits into Train/Val/Test.
    pub fn from_path(path: impl AsRef<Path>, config: CorpusPreparationConfig) -> Result<Self> {
        config.validate()?;
        let path = path.as_ref();
        let mut files = Vec::new();
        collect_supported_files(path, &mut files)?;
        files.sort();

        let mut docs = Vec::new();
        let mut issues = Vec::new();
        for file in &files {
            match load_documents_with_config(file, &config.loader) {
                Ok(loaded) => docs.extend(loaded),
                Err(MjDatasetError::InvalidUtf8 { path, .. }) => {
                    issues.push(CorpusIssue {
                        kind: CorpusIssueKind::InvalidUtf8,
                        path,
                        line: None,
                        message: "skipped non-UTF-8 file".to_string(),
                    });
                }
                Err(MjDatasetError::InvalidJson {
                    path,
                    line,
                    message,
                }) => {
                    issues.push(CorpusIssue {
                        kind: CorpusIssueKind::InvalidJson,
                        path,
                        line: Some(line),
                        message,
                    });
                }
                Err(err) => return Err(err),
            }
        }

        Self::from_documents(docs, issues, files.len(), config)
    }

    /// Prepares an in-memory slice of [`TextDocument`]s.
    pub fn from_documents(
        docs: Vec<TextDocument>,
        issues: Vec<CorpusIssue>,
        input_files: usize,
        config: CorpusPreparationConfig,
    ) -> Result<Self> {
        config.validate()?;

        let source_documents = docs.len();
        let invalid_records = issues.len();
        let mut filtered_empty_or_whitespace = 0usize;
        let mut removed_duplicates = 0usize;
        let mut seen_texts: BTreeSet<String> = BTreeSet::new();
        let mut kept: Vec<(TextDocument, String, CorpusLanguageCategory)> = Vec::new();

        for doc in docs {
            let cleaned = clean_text(doc.text(), &config.cleaning);
            if config.filter_empty && cleaned.trim().is_empty() {
                filtered_empty_or_whitespace += 1;
                continue;
            }
            if config.deduplicate && !seen_texts.insert(cleaned.clone()) {
                removed_duplicates += 1;
                continue;
            }
            let language = CorpusLanguageCategory::classify(&cleaned);
            kept.push((doc, cleaned, language));
        }

        // Deterministic split assignment keyed by canonical content so split
        // membership is stable regardless of input file order.
        let mut split_counts: BTreeMap<&'static str, usize> = BTreeMap::new();
        let mut documents = Vec::with_capacity(kept.len());

        let mut tamil_only_documents = 0usize;
        let mut english_only_documents = 0usize;
        let mut code_switched_documents = 0usize;
        let mut other_documents = 0usize;
        let mut train_documents = 0usize;
        let mut validation_documents = 0usize;
        let mut test_documents = 0usize;
        let mut total_utf8_bytes = 0usize;
        let mut train_utf8_bytes = 0usize;
        let mut validation_utf8_bytes = 0usize;
        let mut test_utf8_bytes = 0usize;

        for (doc, cleaned, language) in kept {
            let split = config.split.assign(&cleaned);
            let bytes = cleaned.len();
            total_utf8_bytes += bytes;

            match language {
                CorpusLanguageCategory::TamilOnly => tamil_only_documents += 1,
                CorpusLanguageCategory::EnglishOnly => english_only_documents += 1,
                CorpusLanguageCategory::CodeSwitched => code_switched_documents += 1,
                CorpusLanguageCategory::Other => other_documents += 1,
            }
            match split {
                ThreeWaySplit::Train => {
                    train_documents += 1;
                    train_utf8_bytes += bytes;
                }
                ThreeWaySplit::Validation => {
                    validation_documents += 1;
                    validation_utf8_bytes += bytes;
                }
                ThreeWaySplit::Test => {
                    test_documents += 1;
                    test_utf8_bytes += bytes;
                }
            }
            *split_counts.entry(split.as_str()).or_insert(0) += 1;

            documents.push(PreparedDocument {
                id: doc.id().to_string(),
                source: doc.source().to_path_buf(),
                record: doc.record(),
                text: cleaned,
                split,
                language,
            });
        }

        let stats = PreparedCorpusStats {
            input_files,
            source_documents,
            invalid_records,
            filtered_empty_or_whitespace,
            removed_duplicates,
            kept_documents: documents.len(),
            tamil_only_documents,
            english_only_documents,
            code_switched_documents,
            other_documents,
            train_documents,
            validation_documents,
            test_documents,
            total_utf8_bytes,
            train_utf8_bytes,
            validation_utf8_bytes,
            test_utf8_bytes,
        };

        Ok(Self {
            config,
            documents,
            issues,
            stats,
        })
    }

    pub fn config(&self) -> &CorpusPreparationConfig {
        &self.config
    }

    pub fn documents(&self) -> &[PreparedDocument] {
        &self.documents
    }

    pub fn issues(&self) -> &[CorpusIssue] {
        &self.issues
    }

    pub fn stats(&self) -> &PreparedCorpusStats {
        &self.stats
    }

    pub fn documents_for(&self, split: ThreeWaySplit) -> Vec<TextDocument> {
        self.documents
            .iter()
            .filter(|doc| doc.split == split)
            .map(PreparedDocument::to_text_document)
            .collect()
    }

    pub fn documents_for_language(
        &self,
        split: ThreeWaySplit,
        language: CorpusLanguageCategory,
    ) -> Vec<TextDocument> {
        self.documents
            .iter()
            .filter(|doc| doc.split == split && doc.language == language)
            .map(PreparedDocument::to_text_document)
            .collect()
    }

    pub fn token_statistics(&self, tokenizer: &dyn DatasetTokenizer) -> TokenSplitStats {
        let mut train_tokens = 0usize;
        let mut validation_tokens = 0usize;
        let mut test_tokens = 0usize;
        for doc in &self.documents {
            let count = tokenizer.encode(&doc.text).len();
            match doc.split {
                ThreeWaySplit::Train => train_tokens += count,
                ThreeWaySplit::Validation => validation_tokens += count,
                ThreeWaySplit::Test => test_tokens += count,
            }
        }
        TokenSplitStats {
            tokenizer_vocab_size: tokenizer.vocab_size(),
            train_tokens,
            validation_tokens,
            test_tokens,
            total_tokens: train_tokens + validation_tokens + test_tokens,
        }
    }
}

fn collect_supported_files(path: &Path, out: &mut Vec<PathBuf>) -> Result<()> {
    if path.is_file() {
        out.push(path.to_path_buf());
        return Ok(());
    }
    if !path.is_dir() {
        return Err(MjDatasetError::Io {
            operation: "read corpus path",
            path: path.to_path_buf(),
            source: std::io::Error::new(std::io::ErrorKind::NotFound, "path does not exist"),
        });
    }
    let mut entries: Vec<PathBuf> = std::fs::read_dir(path)
        .map_err(|source| MjDatasetError::Io {
            operation: "read corpus directory",
            path: path.to_path_buf(),
            source,
        })?
        .filter_map(|e| e.ok().map(|entry| entry.path()))
        .collect();
    entries.sort();
    for entry in entries {
        if entry.is_dir() {
            collect_supported_files(&entry, out)?;
        } else if matches!(
            entry.extension().and_then(|e| e.to_str()),
            Some("txt" | "jsonl")
        ) {
            out.push(entry);
        }
    }
    Ok(())
}
