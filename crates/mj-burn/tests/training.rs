use burn::prelude::*;
use mj_burn::{
    cpu_device, cpu_training_device, synthetic_classification_batches, MjBurnError, Mlp, MlpConfig,
    Trainer, TrainerConfig,
};
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

fn build_trainer(device: &Device) -> Trainer<Mlp> {
    let model = Mlp::new(MlpConfig::new(4, 12, 3), device).unwrap();
    let config = TrainerConfig::new(80, 0.03).with_grad_clip_norm(1.0);
    Trainer::new(model, config).unwrap()
}

#[test]
fn training_reduces_synthetic_classification_loss() {
    let device = cpu_training_device();
    device.seed(7);
    let batches = synthetic_classification_batches(&device, 8, 8).unwrap();
    let mut trainer = build_trainer(&device);

    let report = trainer.fit(&batches).unwrap();

    assert_eq!(report.epoch_losses.len(), 80);
    assert_eq!(report.steps, 80 * batches.len());
    assert!(report.initial_loss.is_finite());
    assert!(report.final_loss.is_finite());
    assert!(report.final_loss < report.initial_loss * 0.5);
    assert!(report.final_loss < 0.5);
    assert!(trainer.steps() >= report.steps);
}

#[test]
fn model_and_optimizer_checkpoint_round_trip() {
    let device = cpu_training_device();
    device.seed(11);
    let batches = synthetic_classification_batches(&device, 8, 8).unwrap();
    let model = Mlp::new(MlpConfig::new(4, 12, 3), &device).unwrap();
    let config = TrainerConfig::new(3, 0.03);
    let mut trainer = Trainer::new(model, config).unwrap();
    trainer.fit(&batches[..1]).unwrap();

    let expected = trainer
        .predict(batches[0].inputs.clone())
        .unwrap()
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();

    let dir = temp_checkpoint_dir();
    let model_path = dir.join("model.bpk");
    let optimizer_path = dir.join("optimizer.bpk");
    let info = trainer
        .save_checkpoint(&model_path, &optimizer_path)
        .unwrap();
    assert!(info.model_bytes > 0);
    assert!(info.optimizer_bytes > 0);

    let fresh = Mlp::new(MlpConfig::new(4, 12, 3), &device).unwrap();
    let loaded = Trainer::new(fresh, config)
        .unwrap()
        .load_checkpoint(&model_path, &optimizer_path)
        .unwrap();
    let actual = loaded
        .predict(batches[0].inputs.clone())
        .unwrap()
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();

    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected.iter()) {
        assert!((actual - expected).abs() < 1e-6);
    }

    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn trainer_rejects_a_plain_device() {
    let device = cpu_device();
    let model = Mlp::new(MlpConfig::new(4, 12, 3), &device).unwrap();

    let result = Trainer::new(model, TrainerConfig::new(1, 0.1));

    assert!(matches!(result, Err(MjBurnError::InvalidConfig(_))));
}

#[test]
fn trainer_rejects_invalid_config() {
    let device = cpu_training_device();
    let model = Mlp::new(MlpConfig::new(4, 12, 3), &device).unwrap();

    let result = Trainer::new(model, TrainerConfig::new(0, 0.1));

    assert!(matches!(result, Err(MjBurnError::InvalidConfig(_))));
}

fn temp_checkpoint_dir() -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!("mj-burn-checkpoint-{}-{nanos}", std::process::id()))
}
