use crate::error::{MjBurnError, Result};
use burn::prelude::*;
use burn::tensor::activation::log_softmax;

pub fn causal_language_model_loss(logits: Tensor<3>, targets: Tensor<2, Int>) -> Result<Tensor<1>> {
    let [batch, sequence, vocab_size] = logits.dims();
    if batch == 0 {
        return Err(MjBurnError::EmptyBatch);
    }
    if sequence == 0 {
        return Err(MjBurnError::EmptyTensor {
            context: "language-model target sequence",
        });
    }
    if vocab_size == 0 {
        return Err(MjBurnError::EmptyTensor {
            context: "language-model vocabulary",
        });
    }

    let target_dims = targets.dims();
    if target_dims != [batch, sequence] {
        return Err(MjBurnError::ShapeMismatch {
            context: "language-model targets",
            expected: vec![batch, sequence],
            actual: target_dims.to_vec(),
        });
    }

    let target_values = targets
        .clone()
        .try_into_vec_as::<i64>()
        .map_err(|err| MjBurnError::TensorData(err.to_string()))?;
    for token in target_values {
        if token < 0 || token as usize >= vocab_size {
            return Err(MjBurnError::InvalidTokenId { token, vocab_size });
        }
    }

    let token_count = batch
        .checked_mul(sequence)
        .ok_or_else(|| MjBurnError::InvalidConfig("language-model token count overflow".into()))?;
    let logits = logits.reshape([token_count, vocab_size]);
    let targets = targets.reshape([token_count, 1]);
    let token_log_probs = log_softmax(logits, 1)
        .gather(1, targets)
        .reshape([token_count]);

    Ok(token_log_probs.mean().neg())
}

pub fn language_model_loss(logits: Tensor<3>, targets: Tensor<2, Int>) -> Result<Tensor<1>> {
    causal_language_model_loss(logits, targets)
}
