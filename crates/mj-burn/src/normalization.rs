use crate::error::{MjBurnError, Result};
use burn::nn::{LayerNorm as BurnLayerNorm, LayerNormConfig as BurnLayerNormConfig};
use burn::prelude::*;
use tracing::{debug, info};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LayerNormConfig {
    pub d_model: usize,
    pub epsilon: f64,
    pub bias: bool,
}

impl LayerNormConfig {
    pub fn new(d_model: usize) -> Self {
        Self {
            d_model,
            epsilon: 1e-5,
            bias: true,
        }
    }

    pub fn with_epsilon(mut self, epsilon: f64) -> Self {
        self.epsilon = epsilon;
        self
    }

    pub fn with_bias(mut self, bias: bool) -> Self {
        self.bias = bias;
        self
    }

    fn validate(&self) -> Result<()> {
        if self.d_model == 0 {
            return Err(MjBurnError::InvalidConfig(
                "layer normalization width must be greater than zero".into(),
            ));
        }
        if !self.epsilon.is_finite() || self.epsilon <= 0.0 {
            return Err(MjBurnError::InvalidConfig(
                "layer normalization epsilon must be finite and greater than zero".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Module, Debug)]
pub struct LayerNorm {
    norm: BurnLayerNorm,
    d_model: usize,
    epsilon: f64,
    bias: bool,
}

impl LayerNorm {
    pub fn new(config: LayerNormConfig, device: &Device) -> Result<Self> {
        config.validate()?;
        let norm = BurnLayerNormConfig::new(config.d_model)
            .with_epsilon(config.epsilon)
            .with_bias(config.bias)
            .init(device);
        info!(
            d_model = config.d_model,
            epsilon = config.epsilon,
            bias = config.bias,
            "burn layer normalization created"
        );
        Ok(Self {
            norm,
            d_model: config.d_model,
            epsilon: config.epsilon,
            bias: config.bias,
        })
    }

    pub fn d_model(&self) -> usize {
        self.d_model
    }

    pub fn epsilon(&self) -> f64 {
        self.epsilon
    }

    pub fn has_bias(&self) -> bool {
        self.bias
    }

    pub fn forward<const D: usize>(&self, input: Tensor<D>) -> Result<Tensor<D>> {
        if D == 0 {
            return Err(MjBurnError::InvalidConfig(
                "layer normalization requires at least one input dimension".into(),
            ));
        }
        let dims = input.dims();
        if dims.contains(&0) {
            return Err(MjBurnError::EmptyTensor {
                context: "layer normalization input",
            });
        }
        let width = dims[D - 1];
        if width != self.d_model {
            return Err(MjBurnError::InputWidthMismatch {
                expected: self.d_model,
                actual: width,
            });
        }

        let output = self.norm.forward(input);
        debug!(
            dims = ?dims,
            d_model = self.d_model,
            "burn layer normalization forward pass"
        );
        Ok(output)
    }
}
