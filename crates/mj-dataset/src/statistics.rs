#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DatasetStatistics {
    pub input_documents: usize,
    pub split_documents: usize,
    pub documents: usize,
    pub empty_documents: usize,
    pub train_documents: usize,
    pub validation_documents: usize,
    pub skipped_short_documents: usize,
    pub token_count: usize,
    pub train_tokens: usize,
    pub validation_tokens: usize,
    pub train_sequences: usize,
    pub validation_sequences: usize,
}

impl DatasetStatistics {
    pub fn total_sequences(&self) -> usize {
        self.train_sequences + self.validation_sequences
    }

    pub fn total_tokens(&self) -> usize {
        self.token_count
    }
}
