use burn::optim::{AdamConfig, GradientsParams};
use burn::prelude::*;
use mj_burn::{
    causal_language_model_loss, cpu_device, cpu_training_device, LanguageModelTrainer,
    LanguageModelTrainerConfig, MjBurnError, Transformer, TransformerConfig,
};
use mj_dataset::{Dataset, DatasetConfig, NextTokenBatch, SplitConfig, TextDocument};
use mj_tokenizer::Tokenizer;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

fn tiny_config(vocab_size: usize) -> TransformerConfig {
    TransformerConfig::new(vocab_size, 32, 2, 2, 64, 8).with_dropout(0.0)
}

fn training_config(epochs: usize, learning_rate: f64) -> LanguageModelTrainerConfig {
    LanguageModelTrainerConfig::new(epochs, learning_rate)
        .with_grad_clip_norm(1.0)
        .with_batch_size(2)
}

fn tiny_batch() -> NextTokenBatch {
    NextTokenBatch {
        input: vec![
            vec![4, 5, 6, 7, 8, 9, 10, 11],
            vec![5, 6, 7, 8, 9, 10, 11, 4],
        ],
        target: vec![
            vec![5, 6, 7, 8, 9, 10, 11, 4],
            vec![6, 7, 8, 9, 10, 11, 4, 5],
        ],
    }
}

#[test]
fn cross_entropy_matches_expected_values() {
    let device = cpu_device();
    let logits = Tensor::<3>::zeros([1, 2, 3], &device);
    let targets = Tensor::<2, Int>::from_ints([[0, 2]], &device);

    let loss = causal_language_model_loss(logits, targets).unwrap();
    let value = loss.into_scalar::<f32>() as f64;

    assert!((value - 3.0f64.ln()).abs() < 1e-6);
}

#[test]
fn cross_entropy_is_numerically_stable_for_large_logits() {
    let device = cpu_device();
    let logits = Tensor::<3>::from_floats([[[10_000.0, 0.0, 0.0]]], &device);
    let targets = Tensor::<2, Int>::from_ints([[1]], &device);

    let loss = causal_language_model_loss(logits, targets).unwrap();
    let value = loss.into_scalar::<f32>();

    assert!(value.is_finite());
    assert!(value > 9_000.0);
}

#[test]
fn cross_entropy_rejects_mismatched_target_shape() {
    let device = cpu_device();
    let logits = Tensor::<3>::zeros([1, 2, 3], &device);
    let targets = Tensor::<2, Int>::from_ints([[0], [1], [2]], &device);

    let err = causal_language_model_loss(logits, targets).unwrap_err();

    assert!(matches!(
        err,
        MjBurnError::ShapeMismatch {
            context: "language-model targets",
            expected,
            actual
        } if expected == vec![1, 2] && actual == vec![3, 1]
    ));
}

#[test]
fn cross_entropy_rejects_invalid_target_ids() {
    let device = cpu_device();
    let logits = Tensor::<3>::zeros([1, 2, 3], &device);
    let targets = Tensor::<2, Int>::from_ints([[0, 3]], &device);

    let err = causal_language_model_loss(logits, targets).unwrap_err();

    assert!(matches!(
        err,
        MjBurnError::InvalidTokenId {
            token: 3,
            vocab_size: 3
        }
    ));
}

#[test]
fn loss_backpropagates_through_full_transformer() {
    let device = cpu_training_device();
    device.seed(31);
    let model = Transformer::new(tiny_config(12), &device).unwrap();
    let batch = tiny_batch();
    let input = Tensor::<2, Int>::from_ints([[4, 5, 6, 7, 8, 9, 10, 11]], &device);
    let target = Tensor::<2, Int>::from_ints([[5, 6, 7, 8, 9, 10, 11, 4]], &device);
    let baseline = model.clone().valid().forward(input.clone()).unwrap();

    let logits = model.forward(input.clone()).unwrap();
    let loss = causal_language_model_loss(logits, target).unwrap();
    let grads = GradientsParams::from_grads(loss.backward(), &model);
    let mut optimizer = AdamConfig::new().init();
    let updated = optimizer.step(0.01, model, grads);
    let changed = updated.valid().forward(input).unwrap();

    let before = baseline.into_data().try_to_vec::<f32>().unwrap();
    let after = changed.into_data().try_to_vec::<f32>().unwrap();
    let max_difference = before
        .iter()
        .zip(after.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    assert!(batch.batch_size() == 2);
    assert!(max_difference > 1e-7);
}

#[test]
fn training_overfits_a_tiny_deterministic_batch() {
    let device = cpu_training_device();
    device.seed(7);
    let model = Transformer::new(tiny_config(12), &device).unwrap();
    let mut trainer = LanguageModelTrainer::new(model, training_config(120, 0.01)).unwrap();

    let report = trainer.fit(&[tiny_batch()]).unwrap();

    assert_eq!(report.epochs, 120);
    assert_eq!(report.steps, 120);
    assert_eq!(report.epoch_losses.len(), 120);
    assert_eq!(report.train_tokens, 120 * 16);
    assert!(report.initial_loss.is_finite());
    assert!(report.final_loss.is_finite());
    assert!(report.final_loss < report.initial_loss * 0.5);
    assert!(report.final_loss < 0.5);
}

#[test]
fn trainer_updates_parameters_and_counts_optimizer_steps() {
    let device = cpu_training_device();
    device.seed(13);
    let model = Transformer::new(tiny_config(12), &device).unwrap();
    let input = Tensor::<2, Int>::from_ints([[4, 5, 6, 7, 8, 9, 10, 11]], &device);
    let before = model
        .clone()
        .valid()
        .forward(input.clone())
        .unwrap()
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    let mut trainer = LanguageModelTrainer::new(model, training_config(3, 0.01)).unwrap();

    let report = trainer.fit(&[tiny_batch()]).unwrap();
    let after = trainer
        .model()
        .clone()
        .valid()
        .forward(input)
        .unwrap()
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    let max_difference = before
        .iter()
        .zip(after.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max);

    assert_eq!(report.steps, 3);
    assert_eq!(trainer.steps(), 3);
    assert_eq!(report.epoch_losses.len(), 3);
    assert!(max_difference > 1e-6);

    let next = trainer.fit(&[tiny_batch()]).unwrap();
    assert_eq!(next.steps, 3);
    assert_eq!(trainer.steps(), 6);
}

#[test]
fn validation_loss_is_deterministic_with_dropout() {
    let device = cpu_training_device();
    device.seed(23);
    let model = Transformer::new(
        TransformerConfig::new(12, 32, 2, 2, 64, 8).with_dropout(0.5),
        &device,
    )
    .unwrap();
    let mut trainer = LanguageModelTrainer::new(model, training_config(2, 0.01)).unwrap();
    let batches = [tiny_batch()];

    let first = trainer.evaluate_loss(&batches).unwrap();
    let second = trainer.evaluate_loss(&batches).unwrap();
    assert!((first - second).abs() < 1e-9);

    let report = trainer.fit_with_validation(&batches, &batches).unwrap();
    assert_eq!(report.validation_losses.len(), 2);
    assert_eq!(report.epoch_losses.len(), 2);
    assert!(report.initial_validation_loss.is_some());
    assert!(report.final_validation_loss.is_some());
    assert!((report.initial_validation_loss.unwrap() - first).abs() < 1e-9);
}

#[test]
fn checkpoint_round_trip_restores_model_step_config_and_optimizer() {
    let device = cpu_training_device();
    device.seed(17);
    let model = Transformer::new(tiny_config(12), &device).unwrap();
    let config = training_config(2, 0.01);
    let mut trainer = LanguageModelTrainer::new(model, config).unwrap();
    trainer.fit(&[tiny_batch()]).unwrap();
    let saved_steps = trainer.steps();

    let directory = temp_checkpoint_dir();
    let info = trainer.save_checkpoint(&directory).unwrap();
    assert_eq!(info.steps, saved_steps);
    assert!(info.model_bytes > 0);
    assert!(info.optimizer_bytes > 0);
    assert!(info.metadata_bytes > 0);
    assert!(directory.join("metadata.txt").exists());

    let fresh_model = Transformer::new(tiny_config(12), &device).unwrap();
    let fresh_config = LanguageModelTrainerConfig::new(1, 0.5);
    let mut loaded = LanguageModelTrainer::new(fresh_model, fresh_config)
        .unwrap()
        .load_checkpoint(&directory)
        .unwrap();

    assert_eq!(loaded.steps(), saved_steps);
    assert_eq!(loaded.config(), config);
    assert!(
        (loaded.evaluate_loss(&[tiny_batch()]).unwrap()
            - trainer.evaluate_loss(&[tiny_batch()]).unwrap())
        .abs()
            < 1e-9
    );

    let original_report = trainer.fit(&[tiny_batch()]).unwrap();
    let loaded_report = loaded.fit(&[tiny_batch()]).unwrap();
    assert!((original_report.final_loss - loaded_report.final_loss).abs() < 1e-9);
    assert_eq!(loaded.steps(), saved_steps + loaded_report.steps);

    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn trains_on_tamil_and_english_text() {
    let device = cpu_training_device();
    device.seed(29);
    let texts = [
        "தமிழ் மொழி அழகானது.",
        "Tamil is a beautiful language.",
        "MiniJarvis learns locally.",
        "Tamil and English mix well.",
        "வணக்கம் உலகம்.",
        "Hello world.",
        "நான் தமிழ் கற்பேன்.",
        "I learn Tamil.",
        "The model reads local text.",
        "இது ஒரு சிறிய சோதனை.",
    ];
    let tokenizer = Tokenizer::build_from_texts(texts);
    assert!(tokenizer.vocab_size() > 4);
    let documents = texts
        .iter()
        .enumerate()
        .map(|(index, text)| TextDocument::new(format!("doc-{index}"), "fixture", index, *text));
    let dataset = Dataset::from_documents(
        documents,
        &tokenizer,
        &DatasetConfig::new(8)
            .with_stride(4)
            .with_split(SplitConfig::new(0.0, 42)),
    )
    .unwrap();
    assert!(!dataset.train().is_empty());

    let config = TransformerConfig::new(tokenizer.vocab_size(), 32, 2, 2, 64, 8).with_dropout(0.0);
    let model = Transformer::new(config, &device).unwrap();
    let mut trainer = LanguageModelTrainer::new(model, training_config(12, 0.02)).unwrap();

    let report = trainer.fit_dataset(&dataset).unwrap();

    assert!(report.steps > 0);
    assert!(report.train_tokens > 0);
    assert!(report.initial_loss.is_finite());
    assert!(report.final_loss.is_finite());
    assert!(report.final_loss < report.initial_loss);
    assert!(report.initial_validation_loss.is_none());

    let prompt = tokenizer.encode("தமிழ்");
    let prompt = Tensor::<2, Int>::from_data(
        TensorData::new(
            prompt.iter().map(|token| *token as i64).collect::<Vec<_>>(),
            [1, prompt.len()],
        ),
        &device,
    );
    let generated = trainer.model().generate(prompt, 2).unwrap();
    let ids = generated
        .try_into_vec_as::<i64>()
        .unwrap()
        .into_iter()
        .map(|token| token as u32)
        .collect::<Vec<_>>();
    assert!(tokenizer.decode(&ids).is_ok());
}

fn temp_checkpoint_dir() -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "mj-burn-lm-checkpoint-{}-{nanos}",
        std::process::id()
    ))
}
