use mj_burn::{
    cpu_training_device, synthetic_classification_batches, Batch, Mlp, MlpConfig, Trainer,
    TrainerConfig,
};
use std::time::Instant;
use tracing::info;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    init_logging();
    let device = cpu_training_device();
    device.seed(42);

    let batches = synthetic_classification_batches(&device, 24, 8)?;
    let samples = batches.iter().map(Batch::batch_size).sum::<usize>();
    let model = Mlp::new(MlpConfig::new(4, 16, 3), &device)?;
    let config = TrainerConfig::new(120, 0.03).with_grad_clip_norm(1.0);
    let mut trainer = Trainer::new(model, config)?;

    let started = Instant::now();
    let report = trainer.fit(&batches)?;
    let elapsed = started.elapsed();
    let accuracy = accuracy(&trainer, &batches)?;

    let checkpoint_dir =
        std::env::temp_dir().join(format!("mj-burn-experiment-{}", std::process::id()));
    let model_path = checkpoint_dir.join("model.bpk");
    let optimizer_path = checkpoint_dir.join("optimizer.bpk");
    let checkpoint = trainer.save_checkpoint(&model_path, &optimizer_path)?;

    info!(
        samples,
        epochs = report.epoch_losses.len(),
        steps = report.steps,
        initial_loss = report.initial_loss,
        final_loss = report.final_loss,
        accuracy,
        elapsed_ms = elapsed.as_millis(),
        model_bytes = checkpoint.model_bytes,
        optimizer_bytes = checkpoint.optimizer_bytes,
        "mj-burn synthetic training experiment"
    );

    std::fs::remove_dir_all(checkpoint_dir)?;
    Ok(())
}

fn accuracy(trainer: &Trainer<Mlp>, batches: &[Batch]) -> Result<f64, Box<dyn std::error::Error>> {
    let mut correct = 0;
    let mut total = 0;
    for batch in batches {
        let predictions = trainer
            .predict(batch.inputs.clone())?
            .argmax(1)
            .into_data()
            .try_to_vec::<i32>()?;
        let targets = batch.targets.clone().into_data().try_to_vec::<i32>()?;
        correct += predictions
            .iter()
            .zip(targets.iter())
            .filter(|(prediction, target)| prediction == target)
            .count();
        total += targets.len();
    }
    Ok(correct as f64 / total as f64)
}

fn init_logging() {
    use tracing_subscriber::{fmt, EnvFilter};
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = fmt().with_env_filter(filter).with_target(false).try_init();
}
