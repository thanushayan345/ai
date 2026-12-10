use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::time::{SystemTime, UNIX_EPOCH};

use mj_burn::training_run::{train_on_device, TrainingControls, TrainingRun, TrainingRunReport};
use mj_burn::{
    cpu_device, cpu_training_device, read_language_model_checkpoint_metadata, BaselineConfig,
    LanguageModelInference, LANGUAGE_MODEL_MODEL_FILE, LANGUAGE_MODEL_OPTIMIZER_FILE,
};
use mj_dataset::{CorpusPreparationConfig, PreparedCorpus, TextDocument, TokenizerKind};

struct TempDir(PathBuf);

impl TempDir {
    fn new() -> Self {
        let now = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path = std::env::temp_dir().join(format!("mj-part11-{}-{now}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn path_arg(path: &Path) -> &str {
    path.to_str().unwrap()
}

#[track_caller]
fn success(output: Output) -> String {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout).unwrap()
}

fn fixture() -> PreparedCorpus {
    let documents = (0..16).map(|i| {
        TextDocument::new(
            format!("doc-{i}"),
            "fixture",
            i,
            format!("தமிழ் hello world {i}"),
        )
    });
    PreparedCorpus::from_documents(
        documents.collect(),
        Vec::new(),
        16,
        CorpusPreparationConfig::default(),
    )
    .unwrap()
}

fn config() -> BaselineConfig {
    BaselineConfig {
        tokenizer_kind: TokenizerKind::Character,
        d_model: 8,
        n_layers: 1,
        n_heads: 2,
        d_ff: 16,
        sequence_length: 8,
        stride: 8,
        batch_size: 2,
        epochs: 1,
        max_steps: Some(2),
        ..BaselineConfig::default()
    }
}

#[test]
fn bounded_resume_matches_uninterrupted_and_validation_stops() {
    let temp = TempDir::new();
    let corpus = fixture();
    let device = cpu_training_device();
    let base = config();
    let run = |name: &str,
               config: &BaselineConfig,
               resume: Option<&Path>,
               controls|
     -> TrainingRunReport {
        let directory = temp.0.join(name);
        train_on_device(
            TrainingRun {
                corpus: &corpus,
                config,
                controls,
                checkpoint_dir: &directory,
                metrics_dir: &directory,
                resume,
                tokenizer: None,
            },
            &device,
        )
        .unwrap()
    };

    let controls = TrainingControls {
        checkpoint_interval: Some(1),
        ..Default::default()
    };
    let uninterrupted = run("full", &base, None, controls);
    let one = BaselineConfig {
        max_steps: Some(1),
        ..base
    };
    let first = run("first", &one, None, controls);
    let interval = temp.0.join("full/step_000001");
    let resumed = run("resumed", &one, Some(&interval), controls);
    assert_eq!(resumed.epochs[0].global_step, 2);
    assert_eq!(resumed.epochs[0].epoch, 1);
    assert_eq!(
        resumed.epochs[0].tokens_processed,
        uninterrupted.epochs[0].tokens_processed
    );
    assert!(temp.0.join("full/step_000001/part11-state.json").is_file());

    let original_metadata =
        read_language_model_checkpoint_metadata(&first.latest_checkpoint).unwrap();
    let resumed_metadata =
        read_language_model_checkpoint_metadata(&resumed.latest_checkpoint).unwrap();
    assert_eq!(original_metadata.steps, 1);
    assert_eq!(resumed_metadata.steps, 2);
    assert_eq!(original_metadata.model, resumed_metadata.model);
    assert_eq!(original_metadata.config, resumed_metadata.config);
    assert_eq!(original_metadata.tokenizer, resumed_metadata.tokenizer);
    let full =
        LanguageModelInference::load_on_device(&uninterrupted.latest_checkpoint, &cpu_device())
            .unwrap();
    let restored =
        LanguageModelInference::load_on_device(&resumed.latest_checkpoint, &cpu_device()).unwrap();
    let ids = full.encode_prompt("தமிழ்", None).unwrap();
    let a = full.next_token_logits(&ids).unwrap();
    let b = restored.next_token_logits(&ids).unwrap();
    assert!(a.iter().zip(b).all(|(a, b)| (a - b).abs() < 1e-6));

    let stop = run(
        "stop",
        &BaselineConfig {
            epochs: 4,
            max_steps: Some(100),
            ..base
        },
        None,
        TrainingControls {
            patience: Some(1),
            min_improvement: 100.0,
            ..Default::default()
        },
    );
    assert!(stop.early_stopped);
    assert_eq!(stop.epochs.len(), 2);
    let min = stop
        .epochs
        .iter()
        .map(|row| row.validation_loss.unwrap())
        .reduce(f64::min)
        .unwrap();
    assert_eq!(stop.best_validation_loss, Some(min));
    assert!(stop.best_checkpoint.unwrap().is_dir());
    assert!(stop.latest_checkpoint.is_dir());
    let metrics: serde_json::Value =
        serde_json::from_slice(&fs::read(temp.0.join("stop/metrics.json")).unwrap()).unwrap();
    assert_eq!(metrics["epochs"][1]["epoch"], 2);
    assert!(metrics["epochs"][1]["token_accuracy"].is_number());
    assert_eq!(metrics["epochs"][1]["gpu"], serde_json::Value::Null);
    let csv = fs::read_to_string(temp.0.join("stop/metrics.csv")).unwrap();
    assert!(csv.starts_with("epoch,epoch_complete,global_step"));
    assert_eq!(csv.lines().count(), 3);

    let stopped_dir = temp.0.join("stopped-resume");
    let stopped_result = train_on_device(
        TrainingRun {
            corpus: &corpus,
            config: &one,
            controls: TrainingControls {
                patience: Some(1),
                min_improvement: 100.0,
                ..Default::default()
            },
            checkpoint_dir: &stopped_dir,
            metrics_dir: &stopped_dir,
            resume: Some(&stop.latest_checkpoint),
            tokenizer: None,
        },
        &device,
    );
    assert!(stopped_result
        .unwrap_err()
        .to_string()
        .contains("already early-stopped"));
    assert!(!stopped_dir.exists());
    let bad = train_on_device(
        TrainingRun {
            corpus: &corpus,
            config: &BaselineConfig {
                learning_rate: 0.6,
                ..one
            },
            controls,
            checkpoint_dir: &temp.0.join("bad-resume"),
            metrics_dir: &temp.0.join("bad-resume"),
            resume: Some(&first.latest_checkpoint),
            tokenizer: None,
        },
        &device,
    );
    assert!(bad
        .unwrap_err()
        .to_string()
        .contains("must match checkpoint"));
    assert!(!temp.0.join("bad-resume").exists());
}

#[test]
fn cli_cpu_workflow_evaluates_read_only_and_handles_bilingual_prompts() {
    let temp = TempDir::new();
    let dataset = temp.0.join("corpus");
    // The corpus reader loads a text file as one document, so use multiple files.
    fs::create_dir(&dataset).unwrap();
    for i in 0..12 {
        let text = if i % 2 == 0 {
            "தமிழ் வணக்கம்"
        } else {
            "English hello world"
        };
        fs::write(
            dataset.join(format!("{i}.txt")),
            format!("{text} {i} {text}"),
        )
        .unwrap();
    }
    let output_dir = temp.0.join("run");
    let train = env!("CARGO_BIN_EXE_train_lm");
    let eval = env!("CARGO_BIN_EXE_eval_lm");
    let infer = env!("CARGO_BIN_EXE_infer_lm");
    for binary in [train, eval, infer] {
        assert!(
            success(Command::new(binary).arg("--help").output().unwrap()).contains("--backend")
        );
    }
    let invalid = Command::new(train)
        .args(["--backend", "cpu", "--gpu-index", "0"])
        .output()
        .unwrap();
    assert!(!invalid.status.success());
    assert!(String::from_utf8_lossy(&invalid.stderr).contains("requires --backend cuda"));
    let missing = Command::new(train)
        .args(["--dataset", "--output-dir"])
        .output()
        .unwrap();
    assert!(!missing.status.success());
    #[cfg(not(feature = "cuda"))]
    {
        let cuda = Command::new(train)
            .args(["--backend", "cuda"])
            .output()
            .unwrap();
        assert!(!cuda.status.success());
        assert!(String::from_utf8_lossy(&cuda.stderr).contains("--features cuda"));
    }
    let invalid_run = temp.0.join("invalid");
    let bad_rate = Command::new(train)
        .args([
            "--dataset",
            path_arg(&dataset),
            "--output-dir",
            path_arg(&invalid_run),
            "--learning-rate",
            "NaN",
        ])
        .output()
        .unwrap();
    assert!(!bad_rate.status.success());
    assert!(String::from_utf8_lossy(&bad_rate.stderr).contains("learning rate"));
    assert!(!invalid_run.exists());
    success(
        Command::new(train)
            .args([
                "--dataset",
                path_arg(&dataset),
                "--output-dir",
                path_arg(&output_dir),
                "--sequence-length",
                "12",
                "--seed",
                "31",
                "--stride",
                "9",
                "--batch-size",
                "1",
                "--max-steps",
                "1",
                "--monitor-gpu",
            ])
            .output()
            .unwrap(),
    );
    let checkpoint = output_dir.join("step_000001");
    let resumed = temp.0.join("resumed-cli");
    success(
        Command::new(train)
            .args([
                "--dataset",
                path_arg(&dataset),
                "--output-dir",
                path_arg(&resumed),
                "--resume",
                path_arg(&checkpoint),
                "--max-steps",
                "1",
            ])
            .output()
            .unwrap(),
    );
    assert_eq!(
        read_language_model_checkpoint_metadata(resumed.join("step_000002"))
            .unwrap()
            .steps,
        2
    );

    let model = checkpoint.join(LANGUAGE_MODEL_MODEL_FILE);
    let optimizer = checkpoint.join(LANGUAGE_MODEL_OPTIMIZER_FILE);
    let before = (fs::read(&model).unwrap(), fs::read(&optimizer).unwrap());
    let other_artifact = temp.0.join("other-tokenizer");
    let other = mj_tokenizer::Tokenizer::build_from_texts(["unrelated"]);
    mj_tokenizer::save_character_artifact(&other, &other_artifact).unwrap();
    let rejected = Command::new(eval)
        .args([
            "--checkpoint",
            path_arg(&checkpoint),
            "--dataset",
            path_arg(&dataset),
            "--tokenizer",
            path_arg(&other_artifact),
        ])
        .output()
        .unwrap();
    assert!(!rejected.status.success());
    assert!(String::from_utf8_lossy(&rejected.stderr).contains("tokenizer mismatch"));
    let eval_json = temp.0.join("eval.json");
    let eval_csv = temp.0.join("eval.csv");
    success(
        Command::new(eval)
            .args([
                "--checkpoint",
                path_arg(&checkpoint),
                "--dataset",
                path_arg(&dataset),
                "--backend",
                "cpu",
                "--batch-size",
                "1",
                "--sequence-length",
                "2",
                "--tokenizer",
                path_arg(&checkpoint.join("tokenizer/artifact.txt")),
                "--prompt",
                "hello",
                "--max-new-tokens",
                "1",
                "--json",
                path_arg(&eval_json),
                "--csv",
                path_arg(&eval_csv),
            ])
            .output()
            .unwrap(),
    );
    assert_eq!(
        before,
        (fs::read(model).unwrap(), fs::read(optimizer).unwrap())
    );
    let eval: serde_json::Value = serde_json::from_slice(&fs::read(eval_json).unwrap()).unwrap();
    for key in ["mean_loss", "perplexity", "token_accuracy", "bits_per_byte"] {
        assert!(eval[key].is_number(), "missing {key}: {eval}");
    }
    assert_eq!(eval["repetition"].as_array().unwrap().len(), 1);
    assert!(fs::read_to_string(eval_csv)
        .unwrap()
        .contains("bits_per_byte"));

    for prompt in ["தமிழ்", "hello"] {
        success(
            Command::new(infer)
                .args([
                    "--checkpoint",
                    path_arg(&checkpoint),
                    "--prompt",
                    prompt,
                    "--max-new-tokens",
                    "1",
                ])
                .output()
                .unwrap(),
        );
    }
}
