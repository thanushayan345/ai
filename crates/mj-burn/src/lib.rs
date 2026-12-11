//! Burn-backed neural-network building blocks for MiniJarvis.
//!
//! Burn's pure-Rust Flex backend is the default for CPU development and Android.
//! Enable the `cuda` feature to explicitly select an NVIDIA GPU.

mod backend;
pub mod baseline_training;
pub mod bpb;
pub mod components;
pub mod error;
pub mod evaluation;
pub mod experiment;
pub mod generation;
pub mod inference;
pub mod language_model;
pub mod lm_training;
pub mod model;
pub mod model_evaluation;
pub mod normalization;
pub mod positional;
pub mod tokenizer;
pub mod training;
pub mod training_run;
pub mod transformer;
pub mod validation;

pub use backend::{device_for_kind, training_device_for_kind, BackendKind, BackendUnavailable};
pub use baseline_training::{
    resume_baseline_training, resume_baseline_training_on_device, run_baseline_training,
    run_baseline_training_on_device, safe_checkpoint_dir, BaselineConfig, BaselineRunReport,
};
pub use bpb::{evaluate_bits_per_byte, BitsPerByteConfig, BitsPerByteReport};
pub use components::{
    residual, AttentionOutput, FeedForward, FeedForwardConfig, SelfAttention, SelfAttentionConfig,
    TokenEmbedding, TokenEmbeddingConfig,
};
pub use error::{MjBurnError, Result};
pub use evaluation::{
    compare_evaluation_reports, evaluate_language_model_logits, perplexity_from_loss,
    validate_disjoint_documents, EvaluationComparison, EvaluationConfig, EvaluationReport,
    LanguageModelEvaluator,
};
pub use experiment::{synthetic_classification_batches, SYNTHETIC_CLASSES, SYNTHETIC_FEATURES};
pub use inference::{
    GenerationConfig, GenerationOutput, GenerationStats, LanguageModelInference, SamplingStrategy,
};
pub use language_model::{causal_language_model_loss, language_model_loss};
pub use lm_training::{
    build_tokenized_dataset, load_checkpoint_tokenizer, load_language_model_checkpoint_model,
    load_language_model_checkpoint_with_tokenizer, read_language_model_checkpoint_metadata,
    LanguageModelCheckpointInfo, LanguageModelCheckpointMetadata, LanguageModelTrainer,
    LanguageModelTrainerConfig, LanguageModelTrainingReport, LANGUAGE_MODEL_CHECKPOINT_VERSION,
    LANGUAGE_MODEL_LEGACY_CHECKPOINT_VERSION, LANGUAGE_MODEL_METADATA_FILE,
    LANGUAGE_MODEL_MODEL_FILE, LANGUAGE_MODEL_OPTIMIZER_FILE,
    LANGUAGE_MODEL_TOKENIZER_ARTIFACT_FILE, LANGUAGE_MODEL_TOKENIZER_DIR,
};
pub use model::{Mlp, MlpConfig};
pub use model_evaluation::{
    analyze_repetition, EvaluationPrompt, GenerationEvalSummary, ModelEvaluationConfig,
    ModelEvaluationReport, ModelEvaluator, PromptGenerationEval, RepetitionConfig,
    RepetitionMetrics, SubsetEvaluationReport,
};
pub use normalization::{LayerNorm, LayerNormConfig};
pub use positional::{PositionalEncoding, PositionalEncodingConfig};
pub use tokenizer::{
    identity_from_artifact, LanguageModelTokenizer, TokenizerFingerprint, TokenizerIdentity,
};
pub use training::{
    load_model, save_model, Batch, CheckpointInfo, Classifier, Trainer, TrainerConfig,
    TrainingReport,
};
pub use transformer::{
    LanguageModelHead, LanguageModelHeadConfig, Transformer, TransformerBlock,
    TransformerBlockConfig, TransformerConfig,
};

/// The device used by MiniJarvis: Burn's pure-Rust CPU backend.
pub fn cpu_device() -> burn::prelude::Device {
    burn::prelude::Device::flex()
}

pub fn cpu_training_device() -> burn::prelude::Device {
    cpu_device().autodiff()
}
