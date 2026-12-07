use crate::error::{MjBurnError, Result};
use crate::transformer::Transformer;
use burn::prelude::*;
use tracing::debug;

impl Transformer {
    pub fn generate(
        &self,
        input_tokens: Tensor<2, Int>,
        max_new_tokens: usize,
    ) -> Result<Tensor<2, Int>> {
        let model = self.clone().valid();
        model.validate_input_tokens(&input_tokens)?;

        let [batch, sequence] = input_tokens.dims();
        let requested =
            sequence
                .checked_add(max_new_tokens)
                .ok_or(MjBurnError::ContextLengthExceeded {
                    requested: usize::MAX,
                    max: model.max_seq_len(),
                })?;
        if requested > model.max_seq_len() {
            return Err(MjBurnError::ContextLengthExceeded {
                requested,
                max: model.max_seq_len(),
            });
        }

        let mut tokens = input_tokens;
        for _ in 0..max_new_tokens {
            let logits = model.forward(tokens.clone())?;
            let sequence = logits.dims()[1];
            let vocab_size = logits.dims()[2];
            let last_logits = logits
                .narrow(1, sequence - 1, 1)
                .reshape([batch, vocab_size]);
            let next_token = last_logits.argmax(1).unsqueeze::<2>();
            tokens = Tensor::cat(vec![tokens, next_token], 1);
        }

        debug!(
            batch,
            sequence = tokens.dims()[1],
            max_new_tokens,
            "burn greedy generation complete"
        );
        Ok(tokens)
    }
}
