mod common;

use std::path::Path;

use common::{CliResult, Options};
use mj_burn::training_run::{
    apply_checkpoint_data_settings, train_on_device, TrainingControls, TrainingRun,
};
use mj_burn::{
    read_language_model_checkpoint_metadata, training_device_for_kind, BackendKind, BaselineConfig,
};
use mj_dataset::{CorpusPreparationConfig, PreparedCorpus, TokenizerKind};
use mj_tokenizer::load_tokenizer_artifact;

const HELP: &str = "Usage: train_lm --dataset PATH --output-dir NEW_DIR [OPTIONS]
  --tokenizer PATH           Existing tokenizer artifact
  --tokenizer-kind bpe|char   Train a tokenizer on the training split (default bpe)
  --resume DIR              Restore a v2 checkpoint with a packaged tokenizer
                            Part 11 checkpoints also supply saved data settings
  --backend cpu|cuda        Default cpu. CUDA requires --features cuda
  --gpu-index N             Visible CUDA GPU index (default 0)
  --batch-size N --epochs N --max-steps N
                            Defaults: 4, 2, 40 steps per invocation
  --learning-rate FLOAT --seed N --grad-clip FLOAT
                            Defaults: 0.003, 42, 1.0. Use 'off' to disable clipping
  --sequence-length N --stride N
                            Defaults: 64 and half the sequence length
  --checkpoint-interval N   Also save at every N global optimizer steps
  --patience N              Stop after N completed epochs without validation improvement
  --min-improvement FLOAT   Minimum decrease to reset patience (default 0)
  --metrics-dir NEW_DIR     Defaults to --output-dir
  --monitor-gpu             Sample nvidia-smi at metric boundaries on CUDA";

fn main() -> std::process::ExitCode {
    common::entry(HELP, run)
}

fn run(args: Vec<String>) -> CliResult<()> {
    let opts = Options::parse(
        args,
        &[
            "--dataset",
            "--output-dir",
            "--tokenizer",
            "--tokenizer-kind",
            "--resume",
            "--batch-size",
            "--epochs",
            "--max-steps",
            "--learning-rate",
            "--seed",
            "--grad-clip",
            "--sequence-length",
            "--stride",
            "--checkpoint-interval",
            "--patience",
            "--min-improvement",
            "--metrics-dir",
        ],
        &["--monitor-gpu"],
    )?;
    let kind = opts.backend()?;
    let device = training_device_for_kind(kind)?;
    let dataset = opts.required("--dataset")?;
    let output_dir = Path::new(opts.required("--output-dir")?);
    let resume = opts.get("--resume").map(Path::new);
    let metadata = resume
        .map(read_language_model_checkpoint_metadata)
        .transpose()?;
    let mut config = BaselineConfig::default();
    if let Some(metadata) = &metadata {
        config.sequence_length = metadata.model.max_seq_len;
        config.batch_size = metadata.config.batch_size;
        config.learning_rate = metadata.config.learning_rate;
        config.grad_clip_norm = metadata.config.grad_clip_norm;
    }
    let sequence_length = opts.optional("--sequence-length")?;
    config.stride = (sequence_length.unwrap_or(config.sequence_length) / 2).max(1);
    if let Some(checkpoint) = resume {
        apply_checkpoint_data_settings(checkpoint, &mut config)?;
    }
    config.sequence_length = sequence_length.unwrap_or(config.sequence_length);
    config.stride = opts.optional("--stride")?.unwrap_or(config.stride);
    config.batch_size = opts.optional("--batch-size")?.unwrap_or(config.batch_size);
    config.epochs = opts.optional("--epochs")?.unwrap_or(config.epochs);
    config.max_steps = opts.optional("--max-steps")?.or(config.max_steps);
    config.learning_rate = opts
        .optional("--learning-rate")?
        .unwrap_or(config.learning_rate);
    config.seed = opts.optional("--seed")?.unwrap_or(config.seed);
    if let Some(value) = opts.get("--grad-clip") {
        config.grad_clip_norm = if value == "off" {
            None
        } else {
            Some(value.parse()?)
        };
    }
    if let Some(value) = opts.get("--tokenizer-kind") {
        if resume.is_some() || opts.get("--tokenizer").is_some() {
            return Err("--tokenizer-kind is only for fresh runs without --tokenizer".into());
        }
        config.tokenizer_kind = match value {
            "bpe" => TokenizerKind::ByteBpe,
            "char" => TokenizerKind::Character,
            _ => return Err("--tokenizer-kind expects bpe or char".into()),
        };
    }
    let controls = TrainingControls {
        checkpoint_interval: opts.optional("--checkpoint-interval")?,
        patience: opts.optional("--patience")?,
        min_improvement: opts.optional("--min-improvement")?.unwrap_or(0.0),
        monitor_gpu: opts.get("--monitor-gpu").is_some() && matches!(kind, BackendKind::Cuda(_)),
    };
    let metrics_dir = opts
        .get("--metrics-dir")
        .map(Path::new)
        .unwrap_or(output_dir);
    let tokenizer = opts
        .get("--tokenizer")
        .map(load_tokenizer_artifact)
        .transpose()?;
    let mut preparation = CorpusPreparationConfig::default();
    preparation.split.seed = config.seed;
    let corpus = PreparedCorpus::from_path(dataset, preparation)?;
    let report = train_on_device(
        TrainingRun {
            corpus: &corpus,
            config: &config,
            controls,
            checkpoint_dir: output_dir,
            metrics_dir,
            resume,
            tokenizer,
        },
        &device,
    )?;
    println!("latest checkpoint: {}", report.latest_checkpoint.display());
    if let Some(best) = report.best_checkpoint {
        println!("best validation checkpoint: {}", best.display());
    }
    Ok(())
}
