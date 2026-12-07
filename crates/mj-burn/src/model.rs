//! A small Burn module used as the foundation for MiniJarvis networks.

use crate::error::{MjBurnError, Result};
use burn::nn::{Linear, LinearConfig, Relu};
use burn::prelude::*;
use tracing::{debug, info};

/// Dimensions for [`Mlp`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MlpConfig {
    pub input_dim: usize,
    pub hidden_dim: usize,
    pub output_dim: usize,
}

impl MlpConfig {
    /// Create a configuration for a two-layer perceptron.
    pub fn new(input_dim: usize, hidden_dim: usize, output_dim: usize) -> Self {
        Self {
            input_dim,
            hidden_dim,
            output_dim,
        }
    }

    fn validate(&self) -> Result<()> {
        if self.input_dim == 0 || self.hidden_dim == 0 || self.output_dim == 0 {
            return Err(MjBurnError::InvalidConfig(
                "input, hidden and output dimensions must all be greater than zero".into(),
            ));
        }
        Ok(())
    }
}

/// Two-layer perceptron: `relu(xW1 + b1)W2 + b2`.
#[derive(Module, Debug)]
pub struct Mlp {
    hidden: Linear,
    activation: Relu,
    output: Linear,
}

impl Mlp {
    /// Build the model on the provided Burn device.
    ///
    /// MiniJarvis targets CPU-only Android devices, so callers should normally
    /// pass `&Device::flex()`, the pure-Rust backend.
    pub fn new(config: MlpConfig, device: &Device) -> Result<Self> {
        config.validate()?;

        let model = Self {
            hidden: LinearConfig::new(config.input_dim, config.hidden_dim).init(device),
            activation: Relu::new(),
            output: LinearConfig::new(config.hidden_dim, config.output_dim).init(device),
        };

        info!(
            input_dim = config.input_dim,
            hidden_dim = config.hidden_dim,
            output_dim = config.output_dim,
            "burn mlp created"
        );
        Ok(model)
    }

    /// Width of the last input axis expected by the model.
    pub fn input_dim(&self) -> usize {
        self.hidden.weight.dims()[0]
    }

    /// Width of the output axis produced by the model.
    pub fn output_dim(&self) -> usize {
        self.output.weight.dims()[1]
    }

    /// Run a forward pass over a `[batch, input_dim]` tensor.
    pub fn forward(&self, input: Tensor<2>) -> Result<Tensor<2>> {
        let [batch, width] = input.dims();
        if batch == 0 {
            return Err(MjBurnError::EmptyBatch);
        }
        if width != self.input_dim() {
            return Err(MjBurnError::InputWidthMismatch {
                expected: self.input_dim(),
                actual: width,
            });
        }

        let hidden = self.activation.forward(self.hidden.forward(input));
        let output = self.output.forward(hidden);
        debug!(
            batch,
            width,
            output_dim = self.output_dim(),
            "burn forward pass"
        );
        Ok(output)
    }
}
