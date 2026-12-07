use crate::error::{MjDatasetError, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DatasetSplit {
    Train,
    Validation,
}

#[derive(Clone, Debug, PartialEq)]
pub struct SplitConfig {
    pub validation_fraction: f64,
    pub seed: u64,
}

impl SplitConfig {
    pub const fn new(validation_fraction: f64, seed: u64) -> Self {
        Self {
            validation_fraction,
            seed,
        }
    }

    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub fn validate(&self) -> Result<()> {
        if !self.validation_fraction.is_finite() || !(0.0..=1.0).contains(&self.validation_fraction)
        {
            return Err(MjDatasetError::InvalidConfig {
                message: format!(
                    "validation_fraction must be between 0 and 1, got {}",
                    self.validation_fraction
                ),
            });
        }
        Ok(())
    }

    pub fn assign(&self, document_id: &str) -> DatasetSplit {
        const BUCKETS: u64 = 1_000_000;
        let cutoff = (self.validation_fraction * BUCKETS as f64).round() as u64;
        let bucket = stable_hash(self.seed, document_id) % BUCKETS;

        if bucket < cutoff {
            DatasetSplit::Validation
        } else {
            DatasetSplit::Train
        }
    }
}

impl Default for SplitConfig {
    fn default() -> Self {
        Self::new(0.1, 42)
    }
}

pub fn stable_hash(seed: u64, text: &str) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325u64 ^ seed;

    for byte in text.bytes() {
        hash ^= u64::from(byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }

    hash ^= hash >> 33;
    hash = hash.wrapping_mul(0xff51_afd7_ed55_8ccd);
    hash ^= hash >> 33;
    hash = hash.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    hash ^= hash >> 33;
    hash
}
