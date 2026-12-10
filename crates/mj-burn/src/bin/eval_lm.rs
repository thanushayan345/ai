mod common;

use std::fs::File;
use std::io::Write;

use common::{CliResult, Options};
use mj_burn::training_run::csv_value;
use mj_burn::{
    device_for_kind, identity_from_artifact, EvaluationPrompt, ModelEvaluationConfig,
    ModelEvaluator,
};
use mj_dataset::{CorpusPreparationConfig, PreparedCorpus};
use mj_tokenizer::load_artifact;
use serde_json::json;

const HELP: &str = "Usage: eval_lm --checkpoint DIR --dataset PATH [OPTIONS]
  --tokenizer PATH          Verify an external artifact against the checkpoint
  --backend cpu|cuda        Default cpu. CUDA requires --features cuda
  --gpu-index N             Visible CUDA GPU index (default 0)
  --batch-size N            Default 2
  --sequence-length N       Default 16, bounded by checkpoint context
  --prompt TEXT             Optional generation prompt for repetition metrics
  --max-new-tokens N        Prompt generation limit (default 8)
  --json PATH --csv PATH    Create reports at new paths";

fn main() -> std::process::ExitCode {
    common::entry(HELP, run)
}

fn run(args: Vec<String>) -> CliResult<()> {
    let opts = Options::parse(
        args,
        &[
            "--checkpoint",
            "--dataset",
            "--tokenizer",
            "--batch-size",
            "--sequence-length",
            "--prompt",
            "--max-new-tokens",
            "--json",
            "--csv",
        ],
        &[],
    )?;
    let device = device_for_kind(opts.backend()?)?;
    let evaluator =
        ModelEvaluator::from_checkpoint_on_device(opts.required("--checkpoint")?, &device)?;
    if let Some(path) = opts.get("--tokenizer") {
        identity_from_artifact(&load_artifact(path)?)
            .ensure_matches(&evaluator.inference().identity())?;
    }
    let corpus = PreparedCorpus::from_path(
        opts.required("--dataset")?,
        CorpusPreparationConfig::default(),
    )?;
    let documents: Vec<_> = corpus
        .documents()
        .iter()
        .map(|document| document.to_text_document())
        .collect();
    let prompts: Vec<_> = opts
        .get("--prompt")
        .map(|text| EvaluationPrompt::new("prompt", text))
        .into_iter()
        .collect();
    let sequence_length = opts.optional("--sequence-length")?.unwrap_or(16);
    let config = ModelEvaluationConfig {
        batch_size: opts.optional("--batch-size")?.unwrap_or(2),
        sequence_length,
        stride: sequence_length,
        max_new_tokens: opts.optional("--max-new-tokens")?.unwrap_or(8),
        ..ModelEvaluationConfig::default()
    };
    let (report, generation) = evaluator.evaluate_documents(&documents, &prompts, &config)?;
    let loss = &report.loss_report;
    let bpb = report.bpb_report.as_ref().map(|value| value.bits_per_byte);
    if !loss.mean_loss.is_finite()
        || !loss.token_accuracy.is_finite()
        || bpb.is_some_and(|v| !v.is_finite())
    {
        return Err("evaluation produced a non-finite metric".into());
    }
    let repetition: Vec<_> = generation.iter().flat_map(|generation| &generation.prompt_results)
        .map(|prompt| {
            let metrics = &prompt.repetition;
            json!({
                "prompt": prompt.prompt, "generated_text": prompt.generated_text,
                "total_tokens": metrics.total_tokens, "unique_tokens": metrics.unique_tokens,
                "distinct_1": metrics.distinct_1, "distinct_2": metrics.distinct_2,
                "max_consecutive_repeat": metrics.max_consecutive_repeat,
                "repeated_3gram_rate": metrics.repeated_3gram_rate, "is_degenerate": metrics.is_degenerate,
                "degeneracy_reasons": metrics.degeneracy_reasons,
            })
        }).collect();
    let object = json!({
        "documents": report.documents, "mean_loss": loss.mean_loss,
        "perplexity": loss.perplexity, "token_accuracy": loss.token_accuracy,
        "bits_per_byte": bpb, "tokens": loss.tokens, "batches": loss.batches, "repetition": repetition,
    });
    if let Some(path) = opts.get("--json") {
        serde_json::to_writer_pretty(File::create_new(path)?, &object)?;
    }
    if let Some(path) = opts.get("--csv") {
        let mut file = File::create_new(path)?;
        let names = [
            "documents",
            "mean_loss",
            "perplexity",
            "token_accuracy",
            "bits_per_byte",
            "tokens",
            "batches",
            "repetition",
        ];
        writeln!(file, "{}", names.join(","))?;
        writeln!(
            file,
            "{}",
            names.map(|key| csv_value(&object[key])).join(",")
        )?;
    }
    println!("{}", serde_json::to_string_pretty(&object)?);
    Ok(())
}
