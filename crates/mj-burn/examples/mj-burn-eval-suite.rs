use std::env;
use std::fs;
use std::path::{Path, PathBuf};
use std::process;

use mj_burn::{EvaluationPrompt, ModelEvaluationConfig, ModelEvaluator, SamplingStrategy};
use mj_dataset::TextDocument;

const DEFAULT_TAMIL_HELDOUT: [&str; 2] = [
    "தமிழ் மொழி அழகானது. வணக்கம் உலகம்.",
    "நான் தமிழ் மற்றும் ஆங்கிலம் கற்பேன்.",
];

const DEFAULT_ENGLISH_HELDOUT: [&str; 2] = [
    "MiniJarvis evaluates language models locally on CPU.",
    "Evaluation measures loss, perplexity, bits per byte, and throughput.",
];

struct CliArgs {
    checkpoint: PathBuf,
    tamil_file: Option<PathBuf>,
    english_file: Option<PathBuf>,
    batch_size: usize,
    sequence_length: usize,
    stride: usize,
    max_new_tokens: usize,
    strategy: String,
    temperature: f64,
    top_k: usize,
    seed: u64,
    compute_bpb: bool,
}

fn print_usage() {
    eprintln!(
        "Usage: mj-burn-eval-suite --checkpoint <DIR> [OPTIONS]\n\n\
         Options:\n  \
           --checkpoint <DIR>      Path to v2 checkpoint directory with tokenizer/artifact.txt\n  \
           --tamil-file <FILE>     Optional UTF-8 text file of held-out Tamil lines\n  \
           --english-file <FILE>   Optional UTF-8 text file of held-out English lines\n  \
           --batch-size <N>        Evaluation batch size (default: 2)\n  \
           --seq-len <N>           Evaluation sequence length (default: 16)\n  \
           --stride <N>            Evaluation window stride (default: 16)\n  \
           --max-new-tokens <N>    Generation tokens per prompt (default: 16)\n  \
           --strategy <NAME>       greedy | temperature | top-k (default: greedy)\n  \
           --temperature <FLOAT>   Sampling temperature > 0 (default: 1.0)\n  \
           --top-k <N>             Top-k candidate count > 0 (default: 10)\n  \
           --seed <U64>            Deterministic evaluation seed (default: 42)\n  \
           --no-bpb                Skip bits-per-byte evaluation\n  \
           --help                  Show this help message"
    );
}

fn parse_args() -> Result<CliArgs, String> {
    let mut checkpoint: Option<PathBuf> = None;
    let mut tamil_file: Option<PathBuf> = None;
    let mut english_file: Option<PathBuf> = None;
    let mut batch_size = 2usize;
    let mut sequence_length = 16usize;
    let mut stride = 16usize;
    let mut max_new_tokens = 16usize;
    let mut strategy = String::from("greedy");
    let mut temperature = 1.0f64;
    let mut top_k = 10usize;
    let mut seed = 42u64;
    let mut compute_bpb = true;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                print_usage();
                process::exit(0);
            }
            "--checkpoint" => {
                checkpoint =
                    Some(PathBuf::from(args.next().ok_or_else(|| {
                        "--checkpoint requires a directory".to_string()
                    })?));
            }
            "--tamil-file" => {
                tamil_file =
                    Some(PathBuf::from(args.next().ok_or_else(|| {
                        "--tamil-file requires a file path".to_string()
                    })?));
            }
            "--english-file" => {
                english_file =
                    Some(PathBuf::from(args.next().ok_or_else(|| {
                        "--english-file requires a file path".to_string()
                    })?));
            }
            "--batch-size" => {
                let v = args
                    .next()
                    .ok_or_else(|| "--batch-size requires an integer".to_string())?;
                batch_size = v
                    .parse()
                    .map_err(|_| format!("invalid --batch-size {v:?}"))?;
            }
            "--seq-len" => {
                let v = args
                    .next()
                    .ok_or_else(|| "--seq-len requires an integer".to_string())?;
                sequence_length = v.parse().map_err(|_| format!("invalid --seq-len {v:?}"))?;
            }
            "--stride" => {
                let v = args
                    .next()
                    .ok_or_else(|| "--stride requires an integer".to_string())?;
                stride = v.parse().map_err(|_| format!("invalid --stride {v:?}"))?;
            }
            "--max-new-tokens" => {
                let v = args
                    .next()
                    .ok_or_else(|| "--max-new-tokens requires an integer".to_string())?;
                max_new_tokens = v
                    .parse()
                    .map_err(|_| format!("invalid --max-new-tokens {v:?}"))?;
            }
            "--strategy" => {
                strategy = args.next().ok_or_else(|| {
                    "--strategy requires greedy, temperature, or top-k".to_string()
                })?;
            }
            "--temperature" => {
                let v = args
                    .next()
                    .ok_or_else(|| "--temperature requires a float".to_string())?;
                temperature = v
                    .parse()
                    .map_err(|_| format!("invalid --temperature {v:?}"))?;
            }
            "--top-k" => {
                let v = args
                    .next()
                    .ok_or_else(|| "--top-k requires an integer".to_string())?;
                top_k = v.parse().map_err(|_| format!("invalid --top-k {v:?}"))?;
            }
            "--seed" => {
                let v = args
                    .next()
                    .ok_or_else(|| "--seed requires an integer".to_string())?;
                seed = v.parse().map_err(|_| format!("invalid --seed {v:?}"))?;
            }
            "--no-bpb" => compute_bpb = false,
            other => return Err(format!("unknown argument {other:?}")),
        }
    }

    let checkpoint = checkpoint.ok_or_else(|| "missing required --checkpoint <DIR>".to_string())?;
    Ok(CliArgs {
        checkpoint,
        tamil_file,
        english_file,
        batch_size,
        sequence_length,
        stride,
        max_new_tokens,
        strategy,
        temperature,
        top_k,
        seed,
        compute_bpb,
    })
}

fn load_lines_as_docs(
    path: Option<&Path>,
    default_lines: &[&str],
    prefix: &str,
) -> Result<Vec<TextDocument>, Box<dyn std::error::Error>> {
    match path {
        Some(file_path) => {
            let content = fs::read_to_string(file_path)?;
            let docs: Vec<TextDocument> = content
                .lines()
                .map(str::trim)
                .filter(|line| !line.is_empty())
                .enumerate()
                .map(|(i, line)| {
                    TextDocument::new(
                        format!("{prefix}-{i}"),
                        file_path.to_path_buf(),
                        i,
                        line.to_string(),
                    )
                })
                .collect();
            Ok(docs)
        }
        None => Ok(default_lines
            .iter()
            .enumerate()
            .map(|(i, line)| TextDocument::new(format!("{prefix}-{i}"), "builtin", i, *line))
            .collect()),
    }
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args = parse_args().inspect_err(|_| print_usage())?;

    let sampling = match args.strategy.as_str() {
        "greedy" => SamplingStrategy::Greedy,
        "temperature" => SamplingStrategy::Temperature {
            temperature: args.temperature,
        },
        "top-k" | "top_k" => SamplingStrategy::TopK {
            k: args.top_k,
            temperature: args.temperature,
        },
        other => {
            return Err(format!("unsupported --strategy {other:?}").into());
        }
    };

    let config = ModelEvaluationConfig {
        batch_size: args.batch_size,
        sequence_length: args.sequence_length,
        stride: args.stride,
        max_new_tokens: args.max_new_tokens,
        sampling,
        seed: args.seed,
        compute_bpb: args.compute_bpb,
        ..ModelEvaluationConfig::default()
    };

    let tamil_docs = load_lines_as_docs(args.tamil_file.as_deref(), &DEFAULT_TAMIL_HELDOUT, "ta")?;
    let english_docs =
        load_lines_as_docs(args.english_file.as_deref(), &DEFAULT_ENGLISH_HELDOUT, "en")?;
    let prompts = vec![
        EvaluationPrompt::new("tamil", "வணக்கம்"),
        EvaluationPrompt::new("english", "MiniJarvis"),
    ];

    let evaluator = ModelEvaluator::from_checkpoint(&args.checkpoint)?;
    let report = evaluator.evaluate(&tamil_docs, &english_docs, &prompts, &config)?;
    print!("{}", report.render_summary());
    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err}");
        process::exit(1);
    }
}
