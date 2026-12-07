use crate::error::{MjDatasetError, Result};
use crate::split::DatasetSplit;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NextTokenSample {
    pub document_id: String,
    pub split: DatasetSplit,
    pub input: Vec<u32>,
    pub target: Vec<u32>,
}

impl NextTokenSample {
    pub fn new(
        document_id: impl Into<String>,
        split: DatasetSplit,
        input: Vec<u32>,
        target: Vec<u32>,
    ) -> Result<Self> {
        let sample = Self {
            document_id: document_id.into(),
            split,
            input,
            target,
        };
        sample.validate()?;
        Ok(sample)
    }

    pub fn from_tokens(
        document_id: impl Into<String>,
        split: DatasetSplit,
        mut tokens: Vec<u32>,
    ) -> Result<Self> {
        if tokens.len() < 2 {
            return Err(MjDatasetError::InvalidConfig {
                message: "a next-token sample requires at least two tokens".to_string(),
            });
        }

        let target = tokens[1..].to_vec();
        tokens.pop();
        Self::new(document_id, split, tokens, target)
    }

    pub fn sequence_length(&self) -> usize {
        self.input.len()
    }

    fn validate(&self) -> Result<()> {
        if self.input.is_empty() || self.input.len() != self.target.len() {
            return Err(MjDatasetError::InvalidConfig {
                message: format!(
                    "input and target must be non-empty and equal length, got {} and {}",
                    self.input.len(),
                    self.target.len()
                ),
            });
        }
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct NextTokenBatch {
    pub input: Vec<Vec<u32>>,
    pub target: Vec<Vec<u32>>,
}

impl NextTokenBatch {
    pub fn batch_size(&self) -> usize {
        self.input.len()
    }

    pub fn sequence_length(&self) -> Option<usize> {
        self.input.first().map(Vec::len)
    }
}

pub fn batches(samples: &[NextTokenSample], batch_size: usize) -> Result<Vec<NextTokenBatch>> {
    if batch_size == 0 {
        return Err(MjDatasetError::InvalidConfig {
            message: "batch_size must be greater than zero".to_string(),
        });
    }

    for sample in samples {
        sample.validate()?;
    }

    Ok(samples
        .chunks(batch_size)
        .map(|chunk| NextTokenBatch {
            input: chunk.iter().map(|sample| sample.input.clone()).collect(),
            target: chunk.iter().map(|sample| sample.target.clone()).collect(),
        })
        .collect())
}
