use std::error::Error;
use std::fs::{self, File};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use burn::prelude::Device;
use mj_dataset::{PreparedCorpus, ThreeWaySplit};
use mj_tokenizer::LoadedTokenizer;
use serde::{Deserialize, Serialize};

use crate::baseline_training::{encode_batches, train_tokenizer};
use crate::{
    perplexity_from_loss, read_language_model_checkpoint_metadata, BaselineConfig,
    EvaluationConfig, LanguageModelEvaluator, LanguageModelTrainer, LanguageModelTrainerConfig,
    Transformer, TransformerConfig,
};

type RunResult<T> = Result<T, Box<dyn Error>>;
const RUN_STATE_FILE: &str = "part11-state.json";

#[derive(Clone, Copy, Debug, Default)]
pub struct TrainingControls {
    pub checkpoint_interval: Option<usize>,
    pub patience: Option<usize>,
    pub min_improvement: f64,
    pub monitor_gpu: bool,
}

#[derive(Debug, Serialize)]
pub struct EpochMetrics {
    pub epoch: usize,
    pub epoch_complete: bool,
    pub global_step: usize,
    pub training_loss: f64,
    pub validation_loss: Option<f64>,
    pub perplexity: Option<f64>,
    pub token_accuracy: Option<f64>,
    pub learning_rate: f64,
    pub elapsed_seconds: f64,
    pub tokens_processed: usize,
    pub tokens_per_second: Option<f64>,
    pub checkpoint_path: PathBuf,
    pub best_validation_epoch: Option<usize>,
    pub gpu: Option<Vec<GpuMetrics>>,
}

#[derive(Debug, Serialize)]
pub struct TrainingRunReport {
    pub epochs: Vec<EpochMetrics>,
    pub latest_checkpoint: PathBuf,
    pub best_checkpoint: Option<PathBuf>,
    pub best_validation_loss: Option<f64>,
    pub best_validation_epoch: Option<usize>,
    pub early_stopped: bool,
}

#[derive(Debug, Serialize, Deserialize)]
struct BestCheckpoint {
    loss: f64,
    epoch: usize,
    path: PathBuf,
}

#[derive(Debug, Default, Serialize, Deserialize)]
struct RunState {
    global_step: usize,
    completed_epochs: usize,
    next_batch: usize,
    epoch_loss_sum: f64,
    epoch_tokens: usize,
    epoch_seconds: f64,
    best: Option<BestCheckpoint>,
    significant_loss: Option<f64>,
    stale_epochs: usize,
    patience: Option<usize>,
    min_improvement: f64,
    sequence_length: usize,
    stride: usize,
    batch_size: usize,
    seed: u64,
    training_data_fingerprint: u64,
}

impl RunState {
    fn load(checkpoint: &Path) -> RunResult<Option<Self>> {
        match fs::read(checkpoint.join(RUN_STATE_FILE)) {
            Ok(bytes) => Ok(Some(serde_json::from_slice(&bytes)?)),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
            Err(error) => Err(error.into()),
        }
    }

    fn observe_validation(&mut self, loss: f64, path: &Path, min_improvement: f64) {
        if self.best.as_ref().is_none_or(|best| loss < best.loss) {
            self.best = Some(BestCheckpoint {
                loss,
                epoch: self.completed_epochs,
                path: path.to_owned(),
            });
        }
        if self
            .significant_loss
            .is_none_or(|best| best - loss > min_improvement)
        {
            self.significant_loss = Some(loss);
            self.stale_epochs = 0;
        } else {
            self.stale_epochs += 1;
        }
    }
}

pub struct TrainingRun<'a> {
    pub corpus: &'a PreparedCorpus,
    pub config: &'a BaselineConfig,
    pub controls: TrainingControls,
    pub checkpoint_dir: &'a Path,
    pub metrics_dir: &'a Path,
    pub resume: Option<&'a Path>,
    pub tokenizer: Option<LoadedTokenizer>,
}

/// Applies the saved sequence length, stride and seed of a Part 11 checkpoint.
pub fn apply_checkpoint_data_settings(
    checkpoint: &Path,
    config: &mut BaselineConfig,
) -> RunResult<()> {
    if let Some(state) = RunState::load(checkpoint)? {
        config.sequence_length = state.sequence_length;
        config.stride = state.stride;
        config.seed = state.seed;
    }
    Ok(())
}

/// Runs bounded training using the existing Transformer, Adam and checkpoint format.
/// The checkpoint and metrics directories must be fresh, dedicated run directories.
pub fn train_on_device(run: TrainingRun<'_>, device: &Device) -> RunResult<TrainingRunReport> {
    let TrainingRun {
        corpus,
        config,
        controls,
        checkpoint_dir,
        metrics_dir,
        resume,
        tokenizer,
    } = run;
    config.validate()?;
    if controls.checkpoint_interval == Some(0)
        || controls.patience == Some(0)
        || !controls.min_improvement.is_finite()
        || controls.min_improvement < 0.0
    {
        return Err("checkpoint interval and patience must be positive, and minimum improvement must be finite and nonnegative".into());
    }
    if !device.is_autodiff() {
        return Err("training requires an autodiff device".into());
    }

    let trainer_config = LanguageModelTrainerConfig {
        epochs: 1,
        learning_rate: config.learning_rate,
        grad_clip_norm: config.grad_clip_norm,
        batch_size: config.batch_size,
    };
    trainer_config.validate()?;
    if [Some(config.learning_rate), config.grad_clip_norm]
        .into_iter()
        .flatten()
        .any(|value| !(value as f32).is_finite() || (value as f32) <= 0.0)
    {
        return Err(
            "learning rate and gradient clipping must be positive and representable in f32".into(),
        );
    }

    let train_docs = corpus.documents_for(ThreeWaySplit::Train);
    let validation_docs = corpus.documents_for(ThreeWaySplit::Validation);
    if train_docs.is_empty() {
        return Err("no documents in the training split".into());
    }

    device.seed(config.seed);
    let (mut trainer, tokenizer, mut state) = if let Some(path) = resume {
        let metadata = read_language_model_checkpoint_metadata(path)?;
        if metadata.config.learning_rate != config.learning_rate
            || metadata.config.grad_clip_norm != config.grad_clip_norm
            || metadata.config.batch_size != config.batch_size
        {
            return Err("resume learning rate, gradient clipping and batch size must match checkpoint metadata".into());
        }
        let mut trainer =
            LanguageModelTrainer::new(Transformer::new(metadata.model, device)?, trainer_config)?;
        if let Some(tokenizer) = tokenizer.as_ref() {
            trainer = trainer.with_tokenizer(tokenizer)?;
        }
        let (trainer, tokenizer) = trainer.load_checkpoint_with_artifact(path)?;
        let state = RunState::load(path)?;
        (trainer, tokenizer, state)
    } else {
        let tokenizer = match tokenizer {
            Some(tokenizer) => tokenizer,
            None => train_tokenizer(config, &train_docs)?,
        };
        let model_config = TransformerConfig::new(
            tokenizer.vocab_size(),
            config.d_model,
            config.n_layers,
            config.n_heads,
            config.d_ff,
            config.sequence_length,
        )
        .with_dropout(0.0);
        let trainer =
            LanguageModelTrainer::new(Transformer::new(model_config, device)?, trainer_config)?
                .with_tokenizer(&tokenizer)?;
        (trainer, tokenizer, None)
    };

    if config.sequence_length > trainer.model().max_seq_len() {
        return Err("sequence length exceeds the checkpoint model context".into());
    }
    let stride = config.stride.min(config.sequence_length);
    let train = encode_batches(
        &tokenizer,
        &train_docs,
        config.sequence_length,
        stride,
        config.batch_size,
    )?;
    let validation = encode_batches(
        &tokenizer,
        &validation_docs,
        config.sequence_length,
        stride,
        config.batch_size,
    )?;
    if train.is_empty() {
        return Err("no token batches in the training split".into());
    }
    if controls.patience.is_some() && validation.is_empty() {
        return Err("early stopping requires token batches in the validation split".into());
    }
    let fingerprint = batch_fingerprint(&train, &validation);
    let mut state = if let Some(mut state) = state.take() {
        if state.global_step != trainer.steps()
            || state.sequence_length != config.sequence_length
            || state.stride != stride
            || state.batch_size != config.batch_size
            || state.seed != config.seed
            || state.training_data_fingerprint != fingerprint
            || state.next_batch >= train.len()
            || !state.epoch_loss_sum.is_finite()
            || !state.epoch_seconds.is_finite()
        {
            return Err("resume dataset, sequence length, stride, seed or checkpoint cursor is incompatible".into());
        }
        if state.patience != controls.patience || state.min_improvement != controls.min_improvement
        {
            state.stale_epochs = 0;
            state.significant_loss = state.best.as_ref().map(|best| best.loss);
            state.patience = controls.patience;
            state.min_improvement = controls.min_improvement;
        } else if controls
            .patience
            .is_some_and(|limit| state.stale_epochs >= limit)
        {
            return Err("checkpoint has already early-stopped; change or disable patience to start a new stopping policy".into());
        }
        state
    } else {
        RunState {
            patience: controls.patience,
            min_improvement: controls.min_improvement,
            global_step: trainer.steps(),
            sequence_length: config.sequence_length,
            stride,
            batch_size: config.batch_size,
            seed: config.seed,
            training_data_fingerprint: fingerprint,
            ..RunState::default()
        }
    };

    let checkpoint_dir = create_run_dir(checkpoint_dir)?;
    let metrics_dir = if metrics_dir == run.checkpoint_dir {
        checkpoint_dir.clone()
    } else {
        create_run_dir(metrics_dir)?
    };

    let starting_step = trainer.steps();
    let mut rows = Vec::new();
    let mut early_stopped = false;
    let mut latest = None;
    for _ in 0..config.epochs {
        let epoch = state
            .completed_epochs
            .checked_add(1)
            .ok_or("epoch count overflow")?;
        while state.next_batch < train.len() {
            trainer
                .steps()
                .checked_add(1)
                .ok_or("training step overflow")?;
            let start = Instant::now();
            let (loss, tokens) = trainer.train_batch(&train[state.next_batch])?;
            state.epoch_seconds += start.elapsed().as_secs_f64();
            state.epoch_tokens = state
                .epoch_tokens
                .checked_add(tokens)
                .ok_or("token count overflow")?;
            state.epoch_loss_sum += loss * tokens as f64;
            state.next_batch += 1;
            state.global_step = trainer.steps();

            let complete = state.next_batch == train.len();
            let at_limit = config
                .max_steps
                .is_some_and(|max| trainer.steps() - starting_step >= max);
            let scheduled = controls
                .checkpoint_interval
                .is_some_and(|interval| trainer.steps().is_multiple_of(interval));
            if !complete && !at_limit && !scheduled {
                continue;
            }

            let drain = Instant::now();
            device.sync().map_err(|error| error.to_string())?;
            state.epoch_seconds += drain.elapsed().as_secs_f64();
            if !state.epoch_loss_sum.is_finite() || !state.epoch_seconds.is_finite() {
                return Err("training produced a non-finite metric".into());
            }
            let path = checkpoint_dir.join(format!("step_{:06}", trainer.steps()));
            if !complete && !at_limit {
                save_run_checkpoint(&trainer, &path, &state)?;
                continue;
            }

            let evaluated = if complete && !validation.is_empty() {
                Some(
                    LanguageModelEvaluator::new(
                        trainer.model().clone(),
                        EvaluationConfig::new(config.batch_size),
                    )?
                    .evaluate_batches(&validation)?,
                )
            } else {
                None
            };
            let mean_loss = state.epoch_loss_sum / state.epoch_tokens as f64;
            if !mean_loss.is_finite()
                || evaluated.as_ref().is_some_and(|report| {
                    !report.mean_loss.is_finite() || !report.token_accuracy.is_finite()
                })
            {
                return Err("training produced a non-finite metric".into());
            }
            if complete {
                state.completed_epochs = epoch;
                if let Some(report) = &evaluated {
                    state.observe_validation(report.mean_loss, &path, controls.min_improvement);
                    early_stopped = controls
                        .patience
                        .is_some_and(|limit| state.stale_epochs >= limit);
                }
            }

            let row = EpochMetrics {
                epoch,
                epoch_complete: complete,
                global_step: trainer.steps(),
                training_loss: mean_loss,
                validation_loss: evaluated.as_ref().map(|report| report.mean_loss),
                perplexity: match &evaluated {
                    Some(report) => report.perplexity,
                    None => perplexity_from_loss(mean_loss),
                },
                token_accuracy: evaluated.as_ref().map(|report| report.token_accuracy),
                learning_rate: config.learning_rate,
                elapsed_seconds: state.epoch_seconds,
                tokens_processed: state.epoch_tokens,
                tokens_per_second: (state.epoch_seconds > 0.0)
                    .then(|| state.epoch_tokens as f64 / state.epoch_seconds)
                    .filter(|rate| rate.is_finite()),
                checkpoint_path: path.clone(),
                best_validation_epoch: state.best.as_ref().map(|best| best.epoch),
                gpu: if controls.monitor_gpu {
                    gpu_metrics()
                } else {
                    None
                },
            };
            if complete {
                state.next_batch = 0;
                state.epoch_loss_sum = 0.0;
                state.epoch_tokens = 0;
                state.epoch_seconds = 0.0;
            }
            save_run_checkpoint(&trainer, &path, &state)?;
            latest = Some(path);
            rows.push(row);
            break;
        }
        if early_stopped
            || config
                .max_steps
                .is_some_and(|max| trainer.steps() - starting_step >= max)
        {
            break;
        }
    }

    let report = TrainingRunReport {
        epochs: rows,
        latest_checkpoint: latest.ok_or("no checkpoint was produced")?,
        best_checkpoint: state.best.as_ref().map(|best| best.path.clone()),
        best_validation_loss: state.best.as_ref().map(|best| best.loss),
        best_validation_epoch: state.best.as_ref().map(|best| best.epoch),
        early_stopped,
    };
    serde_json::to_writer_pretty(File::create_new(metrics_dir.join("metrics.json"))?, &report)?;
    write_metrics_csv(&metrics_dir.join("metrics.csv"), &report.epochs)?;
    Ok(report)
}

fn create_run_dir(path: &Path) -> RunResult<PathBuf> {
    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(Path::new("."));
    fs::create_dir_all(parent)?;
    fs::create_dir(path).map_err(|error| {
        format!(
            "cannot create new run directory {}: {error}",
            path.display()
        )
    })?;
    Ok(path.canonicalize()?)
}

fn save_run_checkpoint(
    trainer: &LanguageModelTrainer,
    path: &Path,
    state: &RunState,
) -> RunResult<()> {
    // Publish only after Burn and the run-state writer have both finished.
    let staging = path.with_extension("partial");
    fs::create_dir(&staging)?;
    trainer.save_checkpoint(&staging)?;
    let mut state_file = File::create_new(staging.join(RUN_STATE_FILE))?;
    serde_json::to_writer_pretty(&mut state_file, state)?;
    state_file.flush()?;
    fs::rename(staging, path)?;
    Ok(())
}

fn batch_fingerprint(
    train: &[mj_dataset::NextTokenBatch],
    validation: &[mj_dataset::NextTokenBatch],
) -> u64 {
    // Stable FNV-1a over the ordered batches so a saved batch cursor cannot
    // silently resume against a different tokenized corpus.
    let mut hash = 14695981039346656037u64;
    let mut push = |value: u64| {
        for byte in value.to_le_bytes() {
            hash = (hash ^ u64::from(byte)).wrapping_mul(1099511628211);
        }
    };
    for batches in [train, validation] {
        push(batches.len() as u64);
        for batch in batches {
            push(batch.batch_size() as u64);
            for row in batch.input.iter().chain(&batch.target) {
                push(row.len() as u64);
                for &token in row {
                    push(u64::from(token));
                }
            }
        }
    }
    hash
}

fn write_metrics_csv(path: &Path, rows: &[EpochMetrics]) -> RunResult<()> {
    const FIELDS: [&str; 14] = [
        "epoch",
        "epoch_complete",
        "global_step",
        "training_loss",
        "validation_loss",
        "perplexity",
        "token_accuracy",
        "learning_rate",
        "elapsed_seconds",
        "tokens_processed",
        "tokens_per_second",
        "checkpoint_path",
        "best_validation_epoch",
        "gpu",
    ];
    let mut writer = File::create_new(path)?;
    writeln!(writer, "{}", FIELDS.join(","))?;
    for row in rows {
        let object = serde_json::to_value(row)?;
        let fields = FIELDS.map(|key| csv_value(&object[key]));
        writeln!(writer, "{}", fields.join(","))?;
    }
    Ok(())
}

#[doc(hidden)]
pub fn csv_value(value: &serde_json::Value) -> String {
    match value {
        serde_json::Value::Null => String::new(),
        serde_json::Value::Bool(_) | serde_json::Value::Number(_) => value.to_string(),
        serde_json::Value::String(text) => format!("\"{}\"", text.replace('"', "\"\"")),
        _ => format!("\"{}\"", value.to_string().replace('"', "\"\"")),
    }
}

#[derive(Debug, Serialize)]
pub struct GpuMetrics {
    pub name: String,
    pub memory_used_mib: Option<u64>,
    pub memory_total_mib: Option<u64>,
    pub utilization_percent: Option<u64>,
    pub temperature_c: Option<u64>,
}

fn gpu_metrics() -> Option<Vec<GpuMetrics>> {
    capture_gpu_metrics(std::process::Command::new("nvidia-smi").args([
        "--query-gpu=name,memory.used,memory.total,utilization.gpu,temperature.gpu",
        "--format=csv,noheader,nounits",
    ]))
}

fn capture_gpu_metrics(command: &mut std::process::Command) -> Option<Vec<GpuMetrics>> {
    let output = command.output().ok()?;
    if !output.status.success() {
        return None;
    }
    let stdout = std::str::from_utf8(&output.stdout).ok()?;
    let rows: Vec<_> = stdout.lines().filter_map(parse_gpu_metrics).collect();
    (!rows.is_empty()).then_some(rows)
}

fn parse_gpu_metrics(line: &str) -> Option<GpuMetrics> {
    let mut fields = line.split(',').map(str::trim);
    Some(GpuMetrics {
        name: fields.next()?.to_owned(),
        memory_used_mib: fields.next()?.parse().ok(),
        memory_total_mib: fields.next()?.parse().ok(),
        utilization_percent: fields.next()?.parse().ok(),
        temperature_c: fields.next()?.parse().ok(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tracks_actual_best_and_patience_independently() {
        let mut state = RunState::default();
        for (epoch, loss) in [2.0, 1.95, 1.94, 1.8].into_iter().enumerate() {
            state.completed_epochs = epoch + 1;
            state.observe_validation(loss, Path::new("checkpoint"), 0.1);
            assert_eq!(state.stale_epochs, [0, 1, 2, 0][epoch]);
            assert_eq!(state.best.as_ref().unwrap().epoch, epoch + 1);
        }
    }

    #[test]
    fn unsupported_monitoring_values_are_missing() {
        let metrics = parse_gpu_metrics("Tesla T4, 0, 15360, N/A, [Not Supported]").unwrap();
        assert_eq!(metrics.memory_used_mib, Some(0));
        assert_eq!(metrics.memory_total_mib, Some(15360));
        assert_eq!(metrics.utilization_percent, None);
        assert_eq!(metrics.temperature_c, None);
        assert!(parse_gpu_metrics("malformed").is_none());
        let mut unavailable = std::process::Command::new("mj-part11-unavailable-nvidia-smi");
        assert!(capture_gpu_metrics(&mut unavailable).is_none());
    }
}
