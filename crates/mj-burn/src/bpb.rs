use crate::error::{MjBurnError, Result};
use crate::language_model::causal_language_model_loss;
use crate::tokenizer::{LanguageModelTokenizer, TokenizerFingerprint};
use crate::transformer::Transformer;
use burn::prelude::*;
use mj_dataset::TokenizerKind;
use tracing::info;

const LN_2: f64 = std::f64::consts::LN_2;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BitsPerByteConfig {
    pub max_seq_len: usize,
}

impl BitsPerByteConfig {
    pub const fn new(max_seq_len: usize) -> Self {
        Self { max_seq_len }
    }

    pub fn validate(&self, model: &Transformer) -> Result<()> {
        if self.max_seq_len == 0 {
            return Err(MjBurnError::InvalidConfig(
                "bits-per-byte maximum sequence length must be greater than zero".into(),
            ));
        }
        if self.max_seq_len > model.max_seq_len() {
            return Err(MjBurnError::ContextLengthExceeded {
                requested: self.max_seq_len,
                max: model.max_seq_len(),
            });
        }
        Ok(())
    }
}

impl Default for BitsPerByteConfig {
    fn default() -> Self {
        Self::new(128)
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct BitsPerByteReport {
    pub mean_loss: f64,
    pub bits_per_token: f64,
    pub bits_per_byte: f64,
    pub total_nll_bits: f64,
    pub content_tokens: usize,
    pub utf8_bytes: usize,
    pub windows: usize,
    pub documents: usize,
    pub tokenizer_kind: TokenizerKind,
    pub tokenizer_vocab_size: usize,
    pub tokenizer_fingerprint: TokenizerFingerprint,
}

/// Evaluates a causal language model with a comparable bits-per-byte metric.
///
/// Each document is tokenized with one BOS token and no EOS token. Windows use
/// every non-overlapping group of target tokens exactly once while retaining
/// the preceding token as context. The denominator is the original UTF-8 byte
/// length of the evaluated documents. Content-token byte lengths and decoded
/// text are checked for exact coverage before any metric is returned.
pub fn evaluate_bits_per_byte(
    model: &Transformer,
    tokenizer: &dyn LanguageModelTokenizer,
    documents: &[&str],
    config: BitsPerByteConfig,
) -> Result<BitsPerByteReport> {
    config.validate(model)?;
    if tokenizer.vocab_size() != model.vocab_size() {
        return Err(MjBurnError::InvalidConfig(format!(
            "tokenizer vocabulary size {} does not match model vocabulary size {}",
            tokenizer.vocab_size(),
            model.vocab_size()
        )));
    }

    let device = model
        .devices()
        .into_iter()
        .next()
        .ok_or_else(|| MjBurnError::InvalidConfig("model has no parameter device".into()))?;
    let valid_model = model.clone().valid();
    let special = tokenizer.special_tokens();
    let mut total_nll_nats = 0.0;
    let mut content_tokens = 0;
    let mut utf8_bytes = 0;
    let mut windows = 0;
    let mut evaluated_documents = 0;

    for text in documents {
        if text.is_empty() {
            continue;
        }

        let tokens = tokenizer.encode_with_boundaries(text, true, false);
        if tokens.first().copied() != Some(special.bos()) {
            return Err(MjBurnError::ByteAccounting(format!(
                "tokenizer did not prepend BOS (expected {}, got {:?})",
                special.bos(),
                tokens.first()
            )));
        }
        let content = &tokens[1..];
        if content.is_empty() {
            return Err(MjBurnError::ByteAccounting(
                "non-empty document produced no content tokens".into(),
            ));
        }

        let mut document_bytes = 0;
        for &id in content {
            if special.is_special(id) {
                return Err(MjBurnError::ByteAccounting(format!(
                    "content sequence contains special token id {id}"
                )));
            }
            if id as usize >= tokenizer.vocab_size() {
                return Err(MjBurnError::InvalidTokenId {
                    token: id as i64,
                    vocab_size: tokenizer.vocab_size(),
                });
            }
            let byte_len = tokenizer.token_byte_len(id)?.ok_or_else(|| {
                MjBurnError::ByteAccounting(format!(
                    "content token id {id} has no source byte length"
                ))
            })?;
            document_bytes += byte_len;
        }

        let decoded = tokenizer.decode(content)?;
        if decoded != *text {
            return Err(MjBurnError::ByteAccounting(format!(
                "decoded content does not match source text: decoded {} UTF-8 bytes, source {} bytes",
                decoded.len(),
                text.len()
            )));
        }
        if document_bytes != text.len() {
            return Err(MjBurnError::ByteAccounting(format!(
                "token byte lengths cover {document_bytes} bytes but source text has {} bytes",
                text.len()
            )));
        }

        let mut target_start = 1;
        while target_start < tokens.len() {
            let target_len = (tokens.len() - target_start).min(config.max_seq_len);
            let input_start = target_start - 1;
            let input_end = input_start + target_len;
            let target_end = target_start + target_len;

            let input = tokens[input_start..input_end]
                .iter()
                .map(|&token| token as i64)
                .collect::<Vec<_>>();
            let target = tokens[target_start..target_end]
                .iter()
                .map(|&token| token as i64)
                .collect::<Vec<_>>();
            let input =
                Tensor::<2, Int>::from_data(TensorData::new(input, [1, target_len]), &device);
            let target =
                Tensor::<2, Int>::from_data(TensorData::new(target, [1, target_len]), &device);
            let logits = valid_model.forward(input)?;
            if !logits.clone().is_finite().all().into_scalar::<bool>() {
                return Err(MjBurnError::NonFinite {
                    context: "bits-per-byte evaluation logits",
                });
            }
            let loss = causal_language_model_loss(logits, target)?;
            let loss_value = loss.into_scalar::<f32>() as f64;
            if !loss_value.is_finite() {
                return Err(MjBurnError::NonFinite {
                    context: "bits-per-byte evaluation loss",
                });
            }

            total_nll_nats += loss_value * target_len as f64;
            windows += 1;
            target_start = target_end;
        }

        content_tokens += content.len();
        utf8_bytes += text.len();
        evaluated_documents += 1;
    }

    if content_tokens == 0 || utf8_bytes == 0 || windows == 0 {
        return Err(MjBurnError::EmptyDataset);
    }

    let mean_loss = total_nll_nats / content_tokens as f64;
    let total_nll_bits = total_nll_nats / LN_2;
    let bits_per_token = total_nll_bits / content_tokens as f64;
    let bits_per_byte = total_nll_bits / utf8_bytes as f64;
    if !mean_loss.is_finite() || !total_nll_bits.is_finite() || !bits_per_byte.is_finite() {
        return Err(MjBurnError::NonFinite {
            context: "bits-per-byte metric",
        });
    }

    let report = BitsPerByteReport {
        mean_loss,
        bits_per_token,
        bits_per_byte,
        total_nll_bits,
        content_tokens,
        utf8_bytes,
        windows,
        documents: evaluated_documents,
        tokenizer_kind: tokenizer.kind(),
        tokenizer_vocab_size: tokenizer.vocab_size(),
        tokenizer_fingerprint: tokenizer.fingerprint(),
    };
    info!(
        tokenizer = report.tokenizer_kind.as_str(),
        bits_per_byte = report.bits_per_byte,
        bits_per_token = report.bits_per_token,
        content_tokens = report.content_tokens,
        utf8_bytes = report.utf8_bytes,
        documents = report.documents,
        windows = report.windows,
        "bits-per-byte evaluation complete"
    );
    Ok(report)
}
