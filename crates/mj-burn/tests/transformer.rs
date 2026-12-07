use burn::prelude::*;
use mj_burn::{
    cpu_device, cpu_training_device, LayerNorm, LayerNormConfig, MjBurnError, PositionalEncoding,
    PositionalEncodingConfig, SelfAttention, SelfAttentionConfig, Transformer, TransformerBlock,
    TransformerBlockConfig, TransformerConfig,
};

fn tiny_config() -> TransformerConfig {
    TransformerConfig::new(16, 8, 2, 2, 16, 8).with_dropout(0.0)
}

#[test]
fn positional_encoding_has_expected_shape_and_pattern() {
    let device = cpu_device();
    let positional = PositionalEncoding::new(PositionalEncodingConfig::new(8, 4)).unwrap();

    let encoding = positional.encoding(4, &device).unwrap();
    let values = encoding.into_data().try_to_vec::<f32>().unwrap();

    assert_eq!(values.len(), 16);
    assert!((values[0] - 0.0).abs() < 1e-6);
    assert!((values[1] - 1.0).abs() < 1e-6);
    assert!((values[2] - 0.0).abs() < 1e-6);
    assert!((values[3] - 1.0).abs() < 1e-6);
    assert!((values[0] - values[4]).abs() > 1e-3);

    let input = Tensor::<3>::zeros([2, 4, 4], &device);
    let output = positional.forward(input).unwrap();

    assert_eq!(output.dims(), [2, 4, 4]);
    let output_values = output.into_data().try_to_vec::<f32>().unwrap();
    for (expected, actual) in values.iter().zip(output_values.iter()) {
        assert!((expected - actual).abs() < 1e-6);
    }
}

#[test]
fn layer_normalization_normalizes_last_axis() {
    let device = cpu_device();
    let norm = LayerNorm::new(LayerNormConfig::new(4), &device).unwrap();
    let input = Tensor::<2>::from_floats([[1.0, 2.0, 3.0, 4.0], [5.0, 5.0, 5.0, 5.0]], &device);

    let output = norm.forward(input).unwrap();
    let values = output.into_data().try_to_vec::<f32>().unwrap();
    let expected = [
        -1.341_640_8,
        -0.447_213_6,
        0.447_213_6,
        1.341_640_8,
        0.0,
        0.0,
        0.0,
        0.0,
    ];

    assert_eq!(norm.d_model(), 4);
    assert!(norm.has_bias());
    for (actual, expected) in values.iter().zip(expected.iter()) {
        assert!((actual - expected).abs() < 1e-4);
    }
}

#[test]
fn layer_normalization_rejects_wrong_width() {
    let device = cpu_device();
    let norm = LayerNorm::new(LayerNormConfig::new(4), &device).unwrap();
    let input = Tensor::<3>::zeros([1, 2, 3], &device);

    let err = norm.forward(input).unwrap_err();

    assert!(matches!(
        err,
        MjBurnError::InputWidthMismatch {
            expected: 4,
            actual: 3
        }
    ));
}

#[test]
fn causal_attention_masks_future_positions() {
    let device = cpu_device();
    let attention = SelfAttention::new(
        SelfAttentionConfig::new(8, 2)
            .with_causal(true)
            .with_dropout(0.0),
        &device,
    )
    .unwrap();
    let input = Tensor::<3>::zeros([1, 4, 8], &device);

    let output = attention.forward(input).unwrap();
    let weights = output.weights.into_data().try_to_vec::<f32>().unwrap();

    assert!(attention.is_causal());
    assert_eq!(output.context.dims(), [1, 4, 8]);
    for head in 0..2 {
        for row in 0..4 {
            for column in 0..4 {
                let offset = head * 16 + row * 4 + column;
                if column > row {
                    assert!(weights[offset].abs() < 1e-5);
                } else {
                    assert!(weights[offset] > 0.0);
                }
            }
        }
    }
}

#[test]
fn future_tokens_do_not_change_earlier_logits() {
    let device = cpu_device();
    let model = Transformer::new(tiny_config(), &device).unwrap().valid();
    let original = Tensor::<2, Int>::from_ints([[1, 2, 3, 4, 5]], &device);
    let changed = Tensor::<2, Int>::from_ints([[1, 2, 3, 9, 10]], &device);

    let original_logits = model
        .forward(original)
        .unwrap()
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    let changed_logits = model
        .forward(changed)
        .unwrap()
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();

    let unchanged_prefix = 3 * model.vocab_size();
    for index in 0..unchanged_prefix {
        assert!(
            (original_logits[index] - changed_logits[index]).abs() < 1e-5,
            "logit {index} changed after modifying future tokens"
        );
    }
}

#[test]
fn transformer_block_preserves_shape() {
    let device = cpu_device();
    let block = TransformerBlock::new(
        TransformerBlockConfig::new(8, 2, 16).with_dropout(0.0),
        &device,
    )
    .unwrap();
    let input = Tensor::<3>::zeros([2, 4, 8], &device);

    let output = block.forward(input).unwrap();

    assert_eq!(block.d_model(), 8);
    assert_eq!(output.dims(), [2, 4, 8]);
}

#[test]
fn multiple_transformer_blocks_and_lm_head_produce_logits() {
    let device = cpu_device();
    let model = Transformer::new(tiny_config(), &device).unwrap();
    let tokens = Tensor::<2, Int>::from_ints([[1, 2, 3], [4, 5, 6]], &device);

    let logits = model.forward(tokens).unwrap();

    assert_eq!(model.n_layers(), 2);
    assert_eq!(model.n_heads(), 2);
    assert_eq!(model.d_ff(), 16);
    assert_eq!(model.max_seq_len(), 8);
    assert_eq!(model.language_model_head().vocab_size(), 16);
    assert_eq!(logits.dims(), [2, 3, 16]);
}

#[test]
fn invalid_token_ids_are_rejected() {
    let device = cpu_device();
    let model = Transformer::new(tiny_config(), &device).unwrap();

    let too_large = Tensor::<2, Int>::from_ints([[1, 16]], &device);
    let err = model.forward(too_large).unwrap_err();
    assert!(matches!(
        err,
        MjBurnError::InvalidTokenId {
            token: 16,
            vocab_size: 16
        }
    ));

    let negative = Tensor::<2, Int>::from_ints([[1, -1]], &device);
    let err = model.forward(negative).unwrap_err();
    assert!(matches!(
        err,
        MjBurnError::InvalidTokenId {
            token: -1,
            vocab_size: 16
        }
    ));
}

#[test]
fn context_length_is_validated() {
    let device = cpu_device();
    let model = Transformer::new(
        TransformerConfig::new(16, 8, 1, 2, 16, 4).with_dropout(0.0),
        &device,
    )
    .unwrap();
    let too_long = Tensor::<2, Int>::from_ints([[1, 2, 3, 4, 5]], &device);

    let err = model.forward(too_long).unwrap_err();
    assert!(matches!(
        err,
        MjBurnError::ContextLengthExceeded {
            requested: 5,
            max: 4
        }
    ));

    let prompt = Tensor::<2, Int>::from_ints([[1, 2, 3]], &device);
    let err = model.generate(prompt, 2).unwrap_err();
    assert!(matches!(
        err,
        MjBurnError::ContextLengthExceeded {
            requested: 5,
            max: 4
        }
    ));
}

#[test]
fn greedy_generation_appends_valid_tokens() {
    let device = cpu_device();
    let model = Transformer::new(tiny_config(), &device).unwrap();
    let prompt = Tensor::<2, Int>::from_ints([[1, 2, 3]], &device);

    let generated = model.generate(prompt.clone(), 3).unwrap();
    let repeated = model.generate(prompt, 3).unwrap();
    let generated_values = generated.clone().try_into_vec_as::<i64>().unwrap();
    let repeated_values = repeated.try_into_vec_as::<i64>().unwrap();

    assert_eq!(generated.dims(), [1, 6]);
    assert_eq!(generated_values, repeated_values);
    assert!(generated_values
        .iter()
        .all(|token| *token >= 0 && (*token as usize) < model.vocab_size()));
}

#[test]
fn inference_mode_disables_dropout() {
    let device = cpu_training_device();
    device.seed(21);
    let block = TransformerBlock::new(
        TransformerBlockConfig::new(8, 2, 16).with_dropout(0.5),
        &device,
    )
    .unwrap();
    let input = Tensor::<3>::from_floats(
        [
            [
                [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0],
                [2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0],
                [3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0],
            ],
            [
                [4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0],
                [5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0],
                [6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0],
            ],
        ],
        &device,
    );
    let validation = block.clone().valid();

    let first = validation
        .forward(input.clone())
        .unwrap()
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    let second = validation
        .forward(input.clone())
        .unwrap()
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    let training_first = block
        .forward(input.clone())
        .unwrap()
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    let training_second = block
        .forward(input)
        .unwrap()
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();

    for (first, second) in first.iter().zip(second.iter()) {
        assert!((first - second).abs() < 1e-6);
    }
    let max_difference = training_first
        .iter()
        .zip(training_second.iter())
        .map(|(first, second)| (first - second).abs())
        .fold(0.0f32, f32::max);
    assert!(max_difference > 1e-6);
}
