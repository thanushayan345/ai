#![cfg(feature = "cuda")]

use burn::prelude::*;
use mj_burn::{
    cpu_device, device_for_kind, training_device_for_kind, BackendKind, LanguageModelTrainer,
    LanguageModelTrainerConfig, Transformer, TransformerConfig,
};
use mj_dataset::NextTokenBatch;
use std::time::{SystemTime, UNIX_EPOCH};

#[test]
#[ignore = "requires an NVIDIA GPU and CUDA runtime"]
fn cuda_transformer_smoke() -> Result<(), Box<dyn std::error::Error>> {
    let index = std::env::var("MJ_CUDA_DEVICE")
        .unwrap_or_else(|_| "0".into())
        .parse()?;
    let kind = BackendKind::Cuda(index);
    let device = device_for_kind(kind)?;
    let training = training_device_for_kind(kind)?;
    assert_ne!(device, cpu_device());
    assert_eq!(device, Device::cuda(index));
    assert_eq!(training, device);
    assert!(training.is_autodiff());
    eprintln!("Running CUDA smoke test on {device:?}");

    let matrix = Tensor::<2>::from_floats([[1.0, 2.0], [3.0, 4.0]], &training).require_grad();
    let product = matrix.clone().matmul(matrix.clone());
    assert_eq!(product.device(), device);
    assert_eq!(
        product.clone().try_into_vec_as::<f32>()?,
        [7.0, 10.0, 15.0, 22.0]
    );
    let gradient = matrix
        .grad(&product.sum().backward())
        .expect("matmul gradient");
    assert_eq!(gradient.device(), device);
    assert_eq!(gradient.try_into_vec_as::<f32>()?, [7.0, 11.0, 9.0, 13.0]);

    let config = TransformerConfig::new(8, 16, 1, 2, 32, 8);
    let trainer_config = LanguageModelTrainerConfig::new(1, 0.01);
    let model = Transformer::new(config, &training)?;
    let prompt = Tensor::<2, Int>::from_data([[1, 2, 3]], &device);
    let logits = |model: &Transformer| {
        let logits = model.forward(prompt.clone()).unwrap();
        assert_eq!(logits.device(), device);
        assert_eq!(logits.dims(), [1, 3, 8]);
        let values = logits.try_into_vec_as::<f32>().unwrap();
        assert!(values.iter().all(|value| value.is_finite()));
        values
    };
    let before = logits(&model.clone().valid());
    let mut trainer = LanguageModelTrainer::new(model, trainer_config)?;
    let report = trainer.fit(&[NextTokenBatch {
        input: vec![vec![1, 2, 3]],
        target: vec![vec![2, 3, 4]],
    }])?;
    assert_eq!(report.steps, 1);
    assert!(report.final_loss.is_finite());
    let after = logits(&trainer.model().clone().valid());
    assert_ne!(before, after);

    let nonce = SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos();
    let directory =
        std::env::temp_dir().join(format!("mj-cuda-smoke-{}-{nonce}", std::process::id()));
    std::fs::create_dir(&directory)?;
    trainer.save_checkpoint(&directory)?;
    let restored = LanguageModelTrainer::new(Transformer::new(config, &training)?, trainer_config)?
        .load_checkpoint(&directory)?;
    assert_eq!(restored.steps(), 1);
    let reloaded = logits(&restored.model().clone().valid());
    assert!(after
        .iter()
        .zip(&reloaded)
        .all(|(a, b)| (a - b).abs() < 1e-4));
    let generated = restored.model().generate(prompt, 1)?;
    assert_eq!(generated.device(), device);
    assert_eq!(generated.dims(), [1, 4]);
    let generated = generated.try_into_vec_as::<i64>()?;
    assert_eq!(&generated[..3], &[1, 2, 3]);
    assert!((0..8).contains(&generated[3]));
    std::fs::remove_dir_all(directory)?;

    Ok(())
}
