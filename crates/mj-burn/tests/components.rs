use burn::prelude::*;
use mj_burn::{
    cpu_device, residual, FeedForward, FeedForwardConfig, MjBurnError, SelfAttention,
    SelfAttentionConfig, TokenEmbedding, TokenEmbeddingConfig,
};

#[test]
fn token_embedding_produces_sequence_vectors() {
    let device = cpu_device();
    let embedding = TokenEmbedding::new(TokenEmbeddingConfig::new(16, 8), &device).unwrap();
    let tokens = Tensor::<2, Int>::from_ints([[1, 2, 3], [4, 5, 6]], &device);

    let output = embedding.forward(tokens).unwrap();

    assert_eq!(embedding.vocab_size(), 16);
    assert_eq!(embedding.d_model(), 8);
    assert_eq!(output.dims(), [2, 3, 8]);
}

#[test]
fn self_attention_produces_context_and_weights() {
    let device = cpu_device();
    let attention = SelfAttention::new(SelfAttentionConfig::new(8, 2), &device).unwrap();
    let input = Tensor::<3>::zeros([2, 4, 8], &device);

    let output = attention.forward(input).unwrap();

    assert_eq!(attention.d_model(), 8);
    assert_eq!(attention.n_heads(), 2);
    assert_eq!(output.context.dims(), [2, 4, 8]);
    assert_eq!(output.weights.dims(), [2, 2, 4, 4]);
}

#[test]
fn feed_forward_preserves_sequence_shape() {
    let device = cpu_device();
    let feed_forward = FeedForward::new(FeedForwardConfig::new(8, 16), &device).unwrap();
    let input = Tensor::<3>::zeros([2, 4, 8], &device);

    let output = feed_forward.forward(input).unwrap();

    assert_eq!(feed_forward.d_model(), 8);
    assert_eq!(output.dims(), [2, 4, 8]);
}

#[test]
fn residual_adds_matching_tensors() {
    let device = cpu_device();
    let input = Tensor::<3>::zeros([2, 4, 8], &device);
    let update = Tensor::<3>::ones([2, 4, 8], &device);

    let output = residual(input, update).unwrap();
    let values = output.into_data().try_to_vec::<f32>().unwrap();

    assert_eq!(values.len(), 64);
    assert!(values.iter().all(|value| (*value - 1.0).abs() < 1e-6));
}

#[test]
fn residual_rejects_shape_mismatch() {
    let device = cpu_device();
    let input = Tensor::<3>::zeros([2, 4, 8], &device);
    let update = Tensor::<3>::ones([2, 3, 8], &device);

    let err = residual(input, update).unwrap_err();

    assert!(matches!(err, MjBurnError::ShapeMismatch { .. }));
}

#[test]
fn invalid_attention_head_count_is_rejected() {
    let device = cpu_device();
    let err = SelfAttention::new(SelfAttentionConfig::new(10, 3), &device).unwrap_err();

    assert!(matches!(err, MjBurnError::InvalidConfig(_)));
}

#[test]
fn empty_sequences_are_rejected() {
    let device = cpu_device();
    let embedding = TokenEmbedding::new(TokenEmbeddingConfig::new(8, 4), &device).unwrap();
    let tokens = Tensor::<2, Int>::zeros([2, 0], &device);

    let err = embedding.forward(tokens).unwrap_err();

    assert!(matches!(err, MjBurnError::EmptyTensor { .. }));
}
