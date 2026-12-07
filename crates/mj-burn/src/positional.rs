use crate::error::{MjBurnError, Result};
use burn::prelude::*;
use tracing::debug;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PositionalEncodingConfig {
    pub max_seq_len: usize,
    pub d_model: usize,
}

impl PositionalEncodingConfig {
    pub fn new(max_seq_len: usize, d_model: usize) -> Self {
        Self {
            max_seq_len,
            d_model,
        }
    }

    fn validate(&self) -> Result<()> {
        if self.max_seq_len == 0 || self.d_model == 0 {
            return Err(MjBurnError::InvalidConfig(
                "maximum sequence length and embedding width must be greater than zero".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Module, Debug)]
pub struct PositionalEncoding {
    max_seq_len: usize,
    d_model: usize,
}

impl PositionalEncoding {
    pub fn new(config: PositionalEncodingConfig) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            max_seq_len: config.max_seq_len,
            d_model: config.d_model,
        })
    }

    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    pub fn d_model(&self) -> usize {
        self.d_model
    }

    pub fn encoding(&self, sequence_length: usize, device: &Device) -> Result<Tensor<2>> {
        self.validate_sequence_length(sequence_length)?;

        let mut values = Vec::with_capacity(sequence_length * self.d_model);
        for position in 0..sequence_length {
            for dimension in 0..self.d_model {
                let pair = dimension / 2;
                let exponent = 2.0 * pair as f64 / self.d_model as f64;
                let frequency = (-exponent * 10_000.0f64.ln()).exp();
                let angle = position as f64 * frequency;
                values.push(if dimension.is_multiple_of(2) {
                    angle.sin() as f32
                } else {
                    angle.cos() as f32
                });
            }
        }

        Ok(Tensor::<2>::from_data(
            TensorData::new(values, [sequence_length, self.d_model]),
            device,
        ))
    }

    pub fn forward(&self, input: Tensor<3>) -> Result<Tensor<3>> {
        let [batch, sequence, width] = input.dims();
        if batch == 0 {
            return Err(MjBurnError::EmptyBatch);
        }
        if sequence == 0 {
            return Err(MjBurnError::EmptyTensor {
                context: "positional encoding sequence",
            });
        }
        if width != self.d_model {
            return Err(MjBurnError::InputWidthMismatch {
                expected: self.d_model,
                actual: width,
            });
        }

        let encoding = self.encoding(sequence, &input.device())?.unsqueeze::<3>();
        debug!(
            batch,
            sequence,
            d_model = self.d_model,
            "burn sinusoidal positional encoding forward pass"
        );
        Ok(input + encoding)
    }

    fn validate_sequence_length(&self, sequence_length: usize) -> Result<()> {
        if sequence_length == 0 {
            return Err(MjBurnError::EmptyTensor {
                context: "positional encoding sequence",
            });
        }
        if sequence_length > self.max_seq_len {
            return Err(MjBurnError::ContextLengthExceeded {
                requested: sequence_length,
                max: self.max_seq_len,
            });
        }
        Ok(())
    }
}
