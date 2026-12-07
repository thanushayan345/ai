use crate::components::{
    residual, FeedForward, FeedForwardConfig, SelfAttention, SelfAttentionConfig, TokenEmbedding,
    TokenEmbeddingConfig,
};
use crate::error::{MjBurnError, Result};
use crate::normalization::{LayerNorm, LayerNormConfig};
use crate::positional::{PositionalEncoding, PositionalEncodingConfig};
use burn::nn::{Dropout, DropoutConfig, Linear, LinearConfig};
use burn::prelude::*;
use tracing::{debug, info};

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TransformerBlockConfig {
    pub d_model: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    pub dropout: f64,
}

impl TransformerBlockConfig {
    pub fn new(d_model: usize, n_heads: usize, d_ff: usize) -> Self {
        Self {
            d_model,
            n_heads,
            d_ff,
            dropout: 0.0,
        }
    }

    pub fn with_dropout(mut self, dropout: f64) -> Self {
        self.dropout = dropout;
        self
    }

    fn validate(&self) -> Result<()> {
        if self.d_model == 0 || self.n_heads == 0 || self.d_ff == 0 {
            return Err(MjBurnError::InvalidConfig(
                "transformer block dimensions must be greater than zero".into(),
            ));
        }
        if !self.d_model.is_multiple_of(self.n_heads) {
            return Err(MjBurnError::InvalidConfig(format!(
                "transformer width {} must be divisible by head count {}",
                self.d_model, self.n_heads
            )));
        }
        if !self.dropout.is_finite() || !(0.0..1.0).contains(&self.dropout) {
            return Err(MjBurnError::InvalidConfig(
                "transformer block dropout must be finite and in [0, 1)".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Module, Debug)]
pub struct TransformerBlock {
    norm_1: LayerNorm,
    attention: SelfAttention,
    norm_2: LayerNorm,
    feed_forward: FeedForward,
    dropout: Dropout,
    d_model: usize,
}

impl TransformerBlock {
    pub fn new(config: TransformerBlockConfig, device: &Device) -> Result<Self> {
        config.validate()?;
        let norm_1 = LayerNorm::new(LayerNormConfig::new(config.d_model), device)?;
        let attention = SelfAttention::new(
            SelfAttentionConfig::new(config.d_model, config.n_heads)
                .with_dropout(config.dropout)
                .with_causal(true),
            device,
        )?;
        let norm_2 = LayerNorm::new(LayerNormConfig::new(config.d_model), device)?;
        let feed_forward = FeedForward::new(
            FeedForwardConfig::new(config.d_model, config.d_ff).with_dropout(config.dropout),
            device,
        )?;
        let dropout = DropoutConfig::new(config.dropout).init();
        info!(
            d_model = config.d_model,
            n_heads = config.n_heads,
            d_ff = config.d_ff,
            dropout = config.dropout,
            "burn pre-norm transformer block created"
        );
        Ok(Self {
            norm_1,
            attention,
            norm_2,
            feed_forward,
            dropout,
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
                context: "transformer block sequence",
            });
        }
        if width != self.d_model {
            return Err(MjBurnError::InputWidthMismatch {
                expected: self.d_model,
                actual: width,
            });
        }

        let normalized = self.norm_1.forward(input.clone())?;
        let attention = self.attention.forward(normalized)?.context;
        let hidden = residual(input, self.dropout.forward(attention))?;

        let normalized = self.norm_2.forward(hidden.clone())?;
        let feed_forward = self.feed_forward.forward(normalized)?;
        let output = residual(hidden, self.dropout.forward(feed_forward))?;

        debug!(
            batch,
            sequence,
            d_model = self.d_model,
            "burn transformer block forward pass"
        );
        Ok(output)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LanguageModelHeadConfig {
    pub d_model: usize,
    pub vocab_size: usize,
}

impl LanguageModelHeadConfig {
    pub fn new(d_model: usize, vocab_size: usize) -> Self {
        Self {
            d_model,
            vocab_size,
        }
    }

    fn validate(&self) -> Result<()> {
        if self.d_model == 0 || self.vocab_size == 0 {
            return Err(MjBurnError::InvalidConfig(
                "language-model head dimensions must be greater than zero".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Module, Debug)]
pub struct LanguageModelHead {
    linear: Linear,
    d_model: usize,
    vocab_size: usize,
}

impl LanguageModelHead {
    pub fn new(config: LanguageModelHeadConfig, device: &Device) -> Result<Self> {
        config.validate()?;
        Ok(Self {
            linear: LinearConfig::new(config.d_model, config.vocab_size).init(device),
            d_model: config.d_model,
            vocab_size: config.vocab_size,
        })
    }

    pub fn d_model(&self) -> usize {
        self.d_model
    }

    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    pub fn forward(&self, hidden_states: Tensor<3>) -> Result<Tensor<3>> {
        let [batch, sequence, width] = hidden_states.dims();
        if batch == 0 {
            return Err(MjBurnError::EmptyBatch);
        }
        if sequence == 0 {
            return Err(MjBurnError::EmptyTensor {
                context: "language-model hidden states",
            });
        }
        if width != self.d_model {
            return Err(MjBurnError::InputWidthMismatch {
                expected: self.d_model,
                actual: width,
            });
        }

        let logits = self.linear.forward(hidden_states);
        debug!(
            batch,
            sequence,
            vocab_size = self.vocab_size,
            "burn language-model head forward pass"
        );
        Ok(logits)
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TransformerConfig {
    pub vocab_size: usize,
    pub d_model: usize,
    pub n_layers: usize,
    pub n_heads: usize,
    pub d_ff: usize,
    pub max_seq_len: usize,
    pub dropout: f64,
}

impl TransformerConfig {
    pub fn new(
        vocab_size: usize,
        d_model: usize,
        n_layers: usize,
        n_heads: usize,
        d_ff: usize,
        max_seq_len: usize,
    ) -> Self {
        Self {
            vocab_size,
            d_model,
            n_layers,
            n_heads,
            d_ff,
            max_seq_len,
            dropout: 0.1,
        }
    }

    pub fn small() -> Self {
        Self::new(1024, 128, 2, 4, 512, 128)
    }

    pub fn with_dropout(mut self, dropout: f64) -> Self {
        self.dropout = dropout;
        self
    }

    fn validate(&self) -> Result<()> {
        if self.vocab_size == 0
            || self.d_model == 0
            || self.n_layers == 0
            || self.n_heads == 0
            || self.d_ff == 0
            || self.max_seq_len == 0
        {
            return Err(MjBurnError::InvalidConfig(
                "transformer dimensions must be greater than zero".into(),
            ));
        }
        if !self.d_model.is_multiple_of(self.n_heads) {
            return Err(MjBurnError::InvalidConfig(format!(
                "transformer width {} must be divisible by head count {}",
                self.d_model, self.n_heads
            )));
        }
        if !self.dropout.is_finite() || !(0.0..1.0).contains(&self.dropout) {
            return Err(MjBurnError::InvalidConfig(
                "transformer dropout must be finite and in [0, 1)".into(),
            ));
        }
        Ok(())
    }
}

#[derive(Module, Debug)]
pub struct Transformer {
    #[module(skip)]
    config: TransformerConfig,
    embedding: TokenEmbedding,
    positional: PositionalEncoding,
    blocks: Vec<TransformerBlock>,
    final_norm: LayerNorm,
    lm_head: LanguageModelHead,
}

impl Transformer {
    pub fn new(config: TransformerConfig, device: &Device) -> Result<Self> {
        config.validate()?;
        let embedding = TokenEmbedding::new(
            TokenEmbeddingConfig::new(config.vocab_size, config.d_model),
            device,
        )?;
        let positional = PositionalEncoding::new(PositionalEncodingConfig::new(
            config.max_seq_len,
            config.d_model,
        ))?;
        let blocks = (0..config.n_layers)
            .map(|_| {
                TransformerBlock::new(
                    TransformerBlockConfig::new(config.d_model, config.n_heads, config.d_ff)
                        .with_dropout(config.dropout),
                    device,
                )
            })
            .collect::<Result<Vec<_>>>()?;
        let final_norm = LayerNorm::new(LayerNormConfig::new(config.d_model), device)?;
        let lm_head = LanguageModelHead::new(
            LanguageModelHeadConfig::new(config.d_model, config.vocab_size),
            device,
        )?;

        info!(
            vocab_size = config.vocab_size,
            d_model = config.d_model,
            n_layers = config.n_layers,
            n_heads = config.n_heads,
            d_ff = config.d_ff,
            max_seq_len = config.max_seq_len,
            dropout = config.dropout,
            "burn decoder-only transformer created"
        );
        Ok(Self {
            config,
            embedding,
            positional,
            blocks,
            final_norm,
            lm_head,
        })
    }

    pub fn config(&self) -> TransformerConfig {
        self.config
    }

    pub fn vocab_size(&self) -> usize {
        self.config.vocab_size
    }

    pub fn d_model(&self) -> usize {
        self.config.d_model
    }

    pub fn n_layers(&self) -> usize {
        self.config.n_layers
    }

    pub fn n_heads(&self) -> usize {
        self.config.n_heads
    }

    pub fn d_ff(&self) -> usize {
        self.config.d_ff
    }

    pub fn max_seq_len(&self) -> usize {
        self.config.max_seq_len
    }

    pub fn language_model_head(&self) -> &LanguageModelHead {
        &self.lm_head
    }

    pub fn forward(&self, tokens: Tensor<2, Int>) -> Result<Tensor<3>> {
        self.validate_input_tokens(&tokens)?;

        let embedded = self.embedding.forward(tokens)?;
        let mut hidden = self.positional.forward(embedded)?;
        for block in &self.blocks {
            hidden = block.forward(hidden)?;
        }
        let hidden = self.final_norm.forward(hidden)?;
        let logits = self.lm_head.forward(hidden)?;
        debug!(
            batch = logits.dims()[0],
            sequence = logits.dims()[1],
            vocab_size = logits.dims()[2],
            "burn transformer language-model forward pass"
        );
        Ok(logits)
    }

    pub(crate) fn validate_input_tokens(&self, tokens: &Tensor<2, Int>) -> Result<()> {
        let [batch, sequence] = tokens.dims();
        if batch == 0 {
            return Err(MjBurnError::EmptyBatch);
        }
        if sequence == 0 {
            return Err(MjBurnError::EmptyTensor {
                context: "transformer token sequence",
            });
        }
        if sequence > self.config.max_seq_len {
            return Err(MjBurnError::ContextLengthExceeded {
                requested: sequence,
                max: self.config.max_seq_len,
            });
        }

        let values = tokens
            .clone()
            .try_into_vec_as::<i64>()
            .map_err(|err| MjBurnError::TensorData(err.to_string()))?;
        for token in values {
            if token < 0 || token as usize >= self.config.vocab_size {
                return Err(MjBurnError::InvalidTokenId {
                    token,
                    vocab_size: self.config.vocab_size,
                });
            }
        }
        Ok(())
    }
}
