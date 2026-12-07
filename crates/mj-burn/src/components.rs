use crate::error::{MjBurnError, Result};
use burn::nn::attention::{
    generate_autoregressive_mask, MhaInput, MultiHeadAttention, MultiHeadAttentionConfig,
};
use burn::nn::transformer::{PositionWiseFeedForward, PositionWiseFeedForwardConfig};
use burn::nn::{Embedding, EmbeddingConfig};
use burn::prelude::*;
use tracing::{debug, info};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TokenEmbeddingConfig {
    pub vocab_size: usize,
    pub d_model: usize,
}

impl TokenEmbeddingConfig {
    pub fn new(vocab_size: usize, d_model: usize) -> Self {
        Self {
            vocab_size,
            d_model,
        }
    }

    fn validate(&self) -> Result<()> {
        if self.vocab_size == 0 || self.d_model == 0 {
            return Err(MjBurnError::InvalidConfig(
                "vocabulary size and embedding width must be greater than zero".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Module, Debug)]
pub struct TokenEmbedding {
    embedding: Embedding,
    vocab_size: usize,
    d_model: usize,
}

impl TokenEmbedding {
    pub fn new(config: TokenEmbeddingConfig, device: &Device) -> Result<Self> {
        config.validate()?;
        let embedding = EmbeddingConfig::new(config.vocab_size, config.d_model).init(device);
        info!(
            vocab_size = config.vocab_size,
            d_model = config.d_model,
            "burn token embedding created"
        );
        Ok(Self {
            embedding,
            vocab_size: config.vocab_size,
            d_model: config.d_model,
        })
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn d_model(&self) -> usize {
        self.d_model
    }

    pub fn forward(&self, tokens: Tensor<2, Int>) -> Result<Tensor<3>> {
        let [batch, sequence] = tokens.dims();
        if batch == 0 {
            return Err(MjBurnError::EmptyBatch);
        }
        if sequence == 0 {
            return Err(MjBurnError::EmptyTensor {
                context: "token sequence",
            });
        }

        let output = self.embedding.forward(tokens);
        debug!(
            batch,
            sequence,
            d_model = self.d_model,
            "burn token embedding forward pass"
        );
        Ok(output)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SelfAttentionConfig {
    pub d_model: usize,
    pub n_heads: usize,
    pub dropout: f64,
    pub causal: bool,
}

impl SelfAttentionConfig {
    pub fn new(d_model: usize, n_heads: usize) -> Self {
        Self {
            d_model,
            n_heads,
            dropout: 0.0,
            causal: false,
        }
    }

    pub fn with_dropout(mut self, dropout: f64) -> Self {
        self.dropout = dropout;
        self
    }

    pub fn with_causal(mut self, causal: bool) -> Self {
        self.causal = causal;
        self
    }

    fn validate(&self) -> Result<()> {
        if self.d_model == 0 || self.n_heads == 0 {
            return Err(MjBurnError::InvalidConfig(
                "attention width and head count must be greater than zero".into(),
            ));
        }
        if !self.d_model.is_multiple_of(self.n_heads) {
            return Err(MjBurnError::InvalidConfig(format!(
                "attention width {} must be divisible by head count {}",
                self.d_model, self.n_heads
            )));
        }
        if !self.dropout.is_finite() || !(0.0..1.0).contains(&self.dropout) {
            return Err(MjBurnError::InvalidConfig(
                "attention dropout must be finite and in [0, 1)".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Module, Debug)]
pub struct SelfAttention {
    attention: MultiHeadAttention,
    d_model: usize,
    n_heads: usize,
    causal: bool,
}

#[derive(Clone, Debug)]
pub struct AttentionOutput {
    pub context: Tensor<3>,
    pub weights: Tensor<4>,
}

impl SelfAttention {
    pub fn new(config: SelfAttentionConfig, device: &Device) -> Result<Self> {
        config.validate()?;
        let attention = MultiHeadAttentionConfig::new(config.d_model, config.n_heads)
            .with_dropout(config.dropout)
            .init(device);
        info!(
            d_model = config.d_model,
            n_heads = config.n_heads,
            dropout = config.dropout,
            "burn self-attention created"
        );
        Ok(Self {
            attention,
            d_model: config.d_model,
            n_heads: config.n_heads,
            causal: config.causal,
        })
    }

    pub fn d_model(&self) -> usize {
        self.d_model
    }

    pub fn n_heads(&self) -> usize {
        self.n_heads
    }

    pub fn is_causal(&self) -> bool {
        self.causal
    }

    pub fn forward(&self, input: Tensor<3>) -> Result<AttentionOutput> {
        let [batch, sequence, width] = input.dims();
        if batch == 0 {
            return Err(MjBurnError::EmptyBatch);
        }
        if sequence == 0 {
            return Err(MjBurnError::EmptyTensor {
                context: "attention sequence",
            });
        }
        if width != self.d_model {
            return Err(MjBurnError::InputWidthMismatch {
                expected: self.d_model,
                actual: width,
            });
        }

        let device = input.device();
        let mut attention_input = MhaInput::self_attn(input);
        if self.causal {
            attention_input =
                attention_input.mask_attn(generate_autoregressive_mask(batch, sequence, &device));
        }
        let output = self.attention.forward(attention_input);
        debug!(
            batch,
            sequence,
            d_model = self.d_model,
            n_heads = self.n_heads,
            causal = self.causal,
            "burn self-attention forward pass"
        );
        Ok(AttentionOutput {
            context: output.context,
            weights: output.weights,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct FeedForwardConfig {
    pub d_model: usize,
    pub d_ff: usize,
    pub dropout: f64,
}

impl FeedForwardConfig {
    pub fn new(d_model: usize, d_ff: usize) -> Self {
        Self {
            d_model,
            d_ff,
            dropout: 0.0,
        }
    }

    pub fn with_dropout(mut self, dropout: f64) -> Self {
        self.dropout = dropout;
        self
    }

    fn validate(&self) -> Result<()> {
        if self.d_model == 0 || self.d_ff == 0 {
            return Err(MjBurnError::InvalidConfig(
                "feed-forward widths must be greater than zero".into(),
            ));
        }
        if !self.dropout.is_finite() || !(0.0..1.0).contains(&self.dropout) {
            return Err(MjBurnError::InvalidConfig(
                "feed-forward dropout must be finite and in [0, 1)".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Module, Debug)]
pub struct FeedForward {
    feed_forward: PositionWiseFeedForward,
    d_model: usize,
}

impl FeedForward {
    pub fn new(config: FeedForwardConfig, device: &Device) -> Result<Self> {
        config.validate()?;
        let feed_forward = PositionWiseFeedForwardConfig::new(config.d_model, config.d_ff)
            .with_dropout(config.dropout)
            .init(device);
        info!(
            d_model = config.d_model,
            d_ff = config.d_ff,
            dropout = config.dropout,
            "burn feed-forward block created"
        );
        Ok(Self {
            feed_forward,
            d_model: config.d_model,
        })
    }

    pub fn d_model(&self) -> usize {
        self.d_model
    }

    pub fn forward(&self, input: Tensor<3>) -> Result<Tensor<3>> {
        let [batch, sequence, width] = input.dims();
        if batch == 0 {
            return Err(MjBurnError::EmptyBatch);
        }
        if sequence == 0 {
            return Err(MjBurnError::EmptyTensor {
                context: "feed-forward sequence",
            });
        }
        if width != self.d_model {
            return Err(MjBurnError::InputWidthMismatch {
                expected: self.d_model,
                actual: width,
            });
        }

        let output = self.feed_forward.forward(input);
        debug!(
            batch,
            sequence,
            d_model = self.d_model,
            "burn feed-forward forward pass"
        );
        Ok(output)
    }
}

pub fn residual<const D: usize>(input: Tensor<D>, update: Tensor<D>) -> Result<Tensor<D>> {
    let input_shape = input.dims();
    let update_shape = update.dims();
    if input_shape != update_shape {
        return Err(MjBurnError::ShapeMismatch {
            context: "residual connection",
            expected: input_shape.to_vec(),
            actual: update_shape.to_vec(),
        });
    }
    Ok(input + update)
}
