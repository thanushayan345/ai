use std::path::Path;

use mj_tokenizer::{ByteBpeTokenizer, Tokenizer};

use crate::batching::{batches, NextTokenBatch, NextTokenSample};
use crate::cleaning::CleaningConfig;
use crate::document::{DocumentSplitConfig, TextDocument};
use crate::error::{MjDatasetError, Result};
use crate::loader::{visit_documents, LoaderConfig};
use crate::split::{DatasetSplit, SplitConfig};
use crate::statistics::DatasetStatistics;
use crate::tokenizer::{DatasetTokenizer, TokenizerKind};

#[derive(Clone, Debug, PartialEq)]
pub struct DatasetConfig {
    pub sequence_length: usize,
    pub stride: usize,
    pub cleaning: CleaningConfig,
    pub document_split: DocumentSplitConfig,
    pub split: SplitConfig,
}

impl DatasetConfig {
    pub fn new(sequence_length: usize) -> Self {
        Self {
            sequence_length,
            stride: 1,
            cleaning: CleaningConfig::preserve(),
            document_split: DocumentSplitConfig::none(),
            split: SplitConfig::default(),
        }
    }

    pub const fn with_stride(mut self, stride: usize) -> Self {
        self.stride = stride;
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
        if self.sequence_length == 0 {
            return Err(MjDatasetError::InvalidConfig {
                message: "sequence_length must be greater than zero".to_string(),
            });
        }

        if self.stride == 0 {
            return Err(MjDatasetError::InvalidConfig {
                message: "stride must be greater than zero".to_string(),
            });
        }

        self.split.validate()
    }
}

impl Default for DatasetConfig {
    fn default() -> Self {
        Self::new(8)
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DatasetMetadata {
    pub tokenizer_kind: TokenizerKind,
    pub tokenizer_vocab_size: usize,
    pub add_bos: bool,
    pub add_eos: bool,
    pub sequence_length: usize,
    pub stride: usize,
    pub documents: usize,
    pub train_documents: usize,
    pub validation_documents: usize,
    pub samples: usize,
    pub train_samples: usize,
    pub validation_samples: usize,
    pub tokens: usize,
    pub train_tokens: usize,
    pub validation_tokens: usize,
}

#[derive(Clone, Debug)]
pub struct Dataset {
    tokenizer_kind: TokenizerKind,
    tokenizer_vocab_size: usize,
    add_bos: bool,
    add_eos: bool,
    sequence_length: usize,
    stride: usize,
    train: Vec<NextTokenSample>,
    validation: Vec<NextTokenSample>,
    statistics: DatasetStatistics,
}

impl Dataset {
    pub fn from_documents(
        documents: impl IntoIterator<Item = TextDocument>,
        tokenizer: &Tokenizer,
        config: &DatasetConfig,
    ) -> Result<Self> {
        Self::from_documents_with_tokenizer(documents, tokenizer, config)
    }

    pub fn from_documents_with_bpe(
        documents: impl IntoIterator<Item = TextDocument>,
        tokenizer: &ByteBpeTokenizer,
        config: &DatasetConfig,
    ) -> Result<Self> {
        Self::from_documents_with_tokenizer(documents, tokenizer, config)
    }

    pub fn from_documents_with_tokenizer(
        documents: impl IntoIterator<Item = TextDocument>,
        tokenizer: &dyn DatasetTokenizer,
        config: &DatasetConfig,
    ) -> Result<Self> {
        config.validate()?;
        let mut builder = DatasetBuilder::new(tokenizer, config)?;

        for document in documents {
            builder.add_document(&document)?;
        }

        Ok(builder.finish())
    }

    /// Builds a dataset from documents with splits already assigned by the
    /// caller. Document cleaning and document splitting still use `config`.
    ///
    /// This is useful for corpus workflows that assign duplicate content to
    /// one split before tokenization or sample generation.
    pub fn from_assigned_document_refs_with_tokenizer<'a, I>(
        documents: I,
        tokenizer: &dyn DatasetTokenizer,
        config: &DatasetConfig,
    ) -> Result<Self>
    where
        I: IntoIterator<Item = (&'a TextDocument, DatasetSplit)>,
    {
        config.validate()?;
        let mut builder = DatasetBuilder::new(tokenizer, config)?;

        for (document, split) in documents {
            builder.add_document_with_split(document, split)?;
        }

        Ok(builder.finish())
    }

    pub fn from_path(
        path: impl AsRef<Path>,
        tokenizer: &Tokenizer,
        config: &DatasetConfig,
    ) -> Result<Self> {
        Self::from_paths([path], tokenizer, config)
    }

    pub fn from_path_with_bpe(
        path: impl AsRef<Path>,
        tokenizer: &ByteBpeTokenizer,
        config: &DatasetConfig,
    ) -> Result<Self> {
        Self::from_paths_with_bpe([path], tokenizer, config)
    }

    pub fn from_paths<I, P>(paths: I, tokenizer: &Tokenizer, config: &DatasetConfig) -> Result<Self>
    where
        I: IntoIterator<Item = P>,
        P: AsRef<Path>,
    {
        Self::from_paths_with_loader(paths, &LoaderConfig::default(), tokenizer, config)
    }

    pub fn from_paths_with_bpe<I, P>(
        paths: I,
        tokenizer: &ByteBpeTokenizer,
        config: &DatasetConfig,
    ) -> Result<Self>
    where
        I: IntoIterator<Item = P>,
        P: AsRef<Path>,
    {
        Self::from_paths_with_loader_and_bpe(paths, &LoaderConfig::default(), tokenizer, config)
    }

    pub fn from_paths_with_loader<I, P>(
        paths: I,
        loader_config: &LoaderConfig,
        tokenizer: &Tokenizer,
        config: &DatasetConfig,
    ) -> Result<Self>
    where
        I: IntoIterator<Item = P>,
        P: AsRef<Path>,
    {
        Self::from_paths_with_loader_and_tokenizer(paths, loader_config, tokenizer, config)
    }

    pub fn from_paths_with_loader_and_bpe<I, P>(
        paths: I,
        loader_config: &LoaderConfig,
        tokenizer: &ByteBpeTokenizer,
        config: &DatasetConfig,
    ) -> Result<Self>
    where
        I: IntoIterator<Item = P>,
        P: AsRef<Path>,
    {
        Self::from_paths_with_loader_and_tokenizer(paths, loader_config, tokenizer, config)
    }

    fn from_paths_with_loader_and_tokenizer<I, P>(
        paths: I,
        loader_config: &LoaderConfig,
        tokenizer: &dyn DatasetTokenizer,
        config: &DatasetConfig,
    ) -> Result<Self>
    where
        I: IntoIterator<Item = P>,
        P: AsRef<Path>,
    {
        config.validate()?;
        let mut builder = DatasetBuilder::new(tokenizer, config)?;

        for path in paths {
            visit_documents(path, loader_config, |document| {
                builder.add_document(&document)
            })?;
        }

        Ok(builder.finish())
    }

    pub fn train(&self) -> &[NextTokenSample] {
        &self.train
    }

    pub fn validation(&self) -> &[NextTokenSample] {
        &self.validation
    }

    pub fn statistics(&self) -> &DatasetStatistics {
        &self.statistics
    }

    pub fn metadata(&self) -> DatasetMetadata {
        DatasetMetadata {
            tokenizer_kind: self.tokenizer_kind,
            tokenizer_vocab_size: self.tokenizer_vocab_size,
            add_bos: self.add_bos,
            add_eos: self.add_eos,
            sequence_length: self.sequence_length,
            stride: self.stride,
            documents: self.statistics.documents,
            train_documents: self.statistics.train_documents,
            validation_documents: self.statistics.validation_documents,
            samples: self.statistics.total_sequences(),
            train_samples: self.statistics.train_sequences,
            validation_samples: self.statistics.validation_sequences,
            tokens: self.statistics.token_count,
            train_tokens: self.statistics.train_tokens,
            validation_tokens: self.statistics.validation_tokens,
        }
    }

    pub fn tokenizer_kind(&self) -> TokenizerKind {
        self.tokenizer_kind
    }

    pub fn tokenizer_vocab_size(&self) -> usize {
        self.tokenizer_vocab_size
    }

    pub fn sequence_length(&self) -> usize {
        self.sequence_length
    }

    pub fn stride(&self) -> usize {
        self.stride
    }

    pub fn is_empty(&self) -> bool {
        self.train.is_empty() && self.validation.is_empty()
    }

    pub fn batches(&self, split: DatasetSplit, batch_size: usize) -> Result<Vec<NextTokenBatch>> {
        let samples = match split {
            DatasetSplit::Train => &self.train,
            DatasetSplit::Validation => &self.validation,
        };
        batches(samples, batch_size)
    }

    pub fn train_batches(&self, batch_size: usize) -> Result<Vec<NextTokenBatch>> {
        self.batches(DatasetSplit::Train, batch_size)
    }

    pub fn validation_batches(&self, batch_size: usize) -> Result<Vec<NextTokenBatch>> {
        self.batches(DatasetSplit::Validation, batch_size)
    }
}

struct DatasetBuilder<'a> {
    tokenizer: &'a dyn DatasetTokenizer,
    config: &'a DatasetConfig,
    tokenizer_kind: TokenizerKind,
    tokenizer_vocab_size: usize,
    add_bos: bool,
    add_eos: bool,
    train: Vec<NextTokenSample>,
    validation: Vec<NextTokenSample>,
    statistics: DatasetStatistics,
}

impl<'a> DatasetBuilder<'a> {
    fn new(tokenizer: &'a dyn DatasetTokenizer, config: &'a DatasetConfig) -> Result<Self> {
        let tokenizer_vocab_size = tokenizer.vocab_size();
        if tokenizer_vocab_size == 0 {
            return Err(MjDatasetError::InvalidConfig {
                message: "tokenizer vocabulary size must be greater than zero".to_string(),
            });
        }

        for (id, name) in tokenizer.special_tokens().entries() {
            if id as usize >= tokenizer_vocab_size {
                return Err(MjDatasetError::InvalidConfig {
                    message: format!(
                        "special token {name:?} id {id} is outside tokenizer vocabulary size {tokenizer_vocab_size}"
                    ),
                });
            }
        }

        Ok(Self {
            tokenizer,
            config,
            tokenizer_kind: tokenizer.kind(),
            tokenizer_vocab_size,
            add_bos: tokenizer.add_bos(),
            add_eos: tokenizer.add_eos(),
            train: Vec::new(),
            validation: Vec::new(),
            statistics: DatasetStatistics::default(),
        })
    }

    fn add_document(&mut self, document: &TextDocument) -> Result<()> {
        self.add_document_with_optional_split(document, None)
    }

    fn add_document_with_split(
        &mut self,
        document: &TextDocument,
        split: DatasetSplit,
    ) -> Result<()> {
        self.add_document_with_optional_split(document, Some(split))
    }

    fn add_document_with_optional_split(
        &mut self,
        document: &TextDocument,
        assigned_split: Option<DatasetSplit>,
    ) -> Result<()> {
        self.statistics.input_documents += 1;

        let cleaned = self.config.cleaning.clean(document.text());
        let split_documents = self.config.document_split.split(document, &cleaned);
        self.statistics.split_documents += split_documents.len();

        for split_document in split_documents {
            if split_document.is_empty() {
                self.statistics.empty_documents += 1;
                continue;
            }

            let split =
                assigned_split.unwrap_or_else(|| self.config.split.assign(split_document.id()));
            let tokens = self.tokenizer.encode(split_document.text());
            if let Some(&token_id) = tokens
                .iter()
                .find(|&&id| id as usize >= self.tokenizer_vocab_size)
            {
                return Err(MjDatasetError::InvalidTokenId {
                    token_id,
                    vocab_size: self.tokenizer_vocab_size,
                    document_id: split_document.id().to_string(),
                });
            }

            if tokens.is_empty() {
                self.statistics.empty_documents += 1;
                continue;
            }

            self.statistics.documents += 1;
            self.statistics.token_count += tokens.len();

            match split {
                DatasetSplit::Train => {
                    self.statistics.train_documents += 1;
                    self.statistics.train_tokens += tokens.len();
                }
                DatasetSplit::Validation => {
                    self.statistics.validation_documents += 1;
                    self.statistics.validation_tokens += tokens.len();
                }
            }

            let window_size = self.config.sequence_length + 1;
            if tokens.len() < window_size {
                self.statistics.skipped_short_documents += 1;
                continue;
            }

            let mut sequence_count = 0;
            let max_start = tokens.len() - window_size;

            for start in (0..=max_start).step_by(self.config.stride) {
                let window = tokens[start..start + window_size].to_vec();
                let sample = NextTokenSample::from_tokens(split_document.id(), split, window)?;

                match split {
                    DatasetSplit::Train => self.train.push(sample),
                    DatasetSplit::Validation => self.validation.push(sample),
                }

                sequence_count += 1;
            }

            match split {
                DatasetSplit::Train => self.statistics.train_sequences += sequence_count,
                DatasetSplit::Validation => {
                    self.statistics.validation_sequences += sequence_count;
                }
            }
        }

        Ok(())
    }

    fn finish(self) -> Dataset {
        Dataset {
            tokenizer_kind: self.tokenizer_kind,
            tokenizer_vocab_size: self.tokenizer_vocab_size,
            add_bos: self.add_bos,
            add_eos: self.add_eos,
            sequence_length: self.config.sequence_length,
            stride: self.config.stride,
            train: self.train,
            validation: self.validation,
            statistics: self.statistics,
        }
    }
}
