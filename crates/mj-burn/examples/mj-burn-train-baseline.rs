use std::env;
use std::path::PathBuf;
use std::process;

use mj_burn::{resume_baseline_training, run_baseline_training, BaselineConfig};
use mj_dataset::{CorpusPreparationConfig, PreparedCorpus, TokenizerKind};

struct CliArgs {
    corpus: PathBuf,
    checkpoint_dir: PathBuf,
    run_name: String,
    resume: Option<PathBuf>,
    config: BaselineConfig,
}

fn print_usage() {
    eprintln!(
        "Usage: mj-burn-train-baseline [OPTIONS]\n\n\
         Options:\n  \
           --corpus <PATH>         Corpus .jsonl/.txt file or directory (default: datasets/starter_ta_en.jsonl)\n  \
           --checkpoint-dir <DIR>  Base directory for checkpoints (default: checkpoints)\n  \
           --run-name <NAME>       Run name prefix for safe checkpoint naming (default: baseline)\n  \
           --resume <DIR>          Resume from an existing v2 checkpoint directory\n  \
           --tokenizer <bpe|char>  Tokenizer kind (default: bpe)\n  \
           --vocab-size <N>        Target BPE vocab size (default: 512)\n  \
           --d-model <N>           Embedding width (default: 128)\n  \
           --n-layers <N>          Transformer layers (default: 2)\n  \
           --n-heads <N>           Attention heads (default: 4)\n  \
           --d-ff <N>              Feed-forward width (default: 256)\n  \
           --seq-len <N>           Sequence length (default: 64)\n  \
           --batch-size <N>        Batch size (default: 4)\n  \
           --lr <FLOAT>            Learning rate (default: 0.003)\n  \
           --epochs <N>            Training epochs (default: 2)\n  \
           --max-steps <N>         Maximum optimizer steps (default: 40)\n  \
           --seed <U64>            Deterministic seed (default: 42)\n  \
           --help                  Show this help message"
    );
}

fn parse_args() -> Result<CliArgs, String> {
    let mut corpus = PathBuf::from("datasets/starter_ta_en.jsonl");
    let mut checkpoint_dir = PathBuf::from("checkpoints");
    let mut run_name = String::from("baseline");
    let mut resume: Option<PathBuf> = None;
    let mut config = BaselineConfig::default();

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                print_usage();
                process::exit(0);
            }
            "--corpus" => {
                corpus = PathBuf::from(args.next().ok_or("--corpus requires a path")?);
            }
            "--checkpoint-dir" => {
                checkpoint_dir =
                    PathBuf::from(args.next().ok_or("--checkpoint-dir requires a path")?);
            }
            "--run-name" => {
                run_name = args.next().ok_or("--run-name requires a value")?;
            }
            "--resume" => {
                resume = Some(PathBuf::from(
                    args.next().ok_or("--resume requires a path")?,
                ));
            }
            "--tokenizer" => {
                let v = args.next().ok_or("--tokenizer requires bpe or char")?;
                config.tokenizer_kind = match v.as_str() {
                    "bpe" | "byte_bpe" => TokenizerKind::ByteBpe,
                    "char" | "character" => TokenizerKind::Character,
                    _ => return Err(format!("unknown --tokenizer {v:?}")),
                };
            }
            "--vocab-size" => {
                config.vocab_size = args
                    .next()
                    .ok_or("--vocab-size requires an integer")?
                    .parse()
                    .map_err(|_| "invalid --vocab-size")?;
            }
            "--d-model" => {
                config.d_model = args
                    .next()
                    .ok_or("--d-model requires an integer")?
                    .parse()
                    .map_err(|_| "invalid --d-model")?;
            }
            "--n-layers" => {
                config.n_layers = args
                    .next()
                    .ok_or("--n-layers requires an integer")?
                    .parse()
                    .map_err(|_| "invalid --n-layers")?;
            }
            "--n-heads" => {
                config.n_heads = args
                    .next()
                    .ok_or("--n-heads requires an integer")?
                    .parse()
                    .map_err(|_| "invalid --n-heads")?;
            }
            "--d-ff" => {
                config.d_ff = args
                    .next()
                    .ok_or("--d-ff requires an integer")?
                    .parse()
                    .map_err(|_| "invalid --d-ff")?;
            }
            "--seq-len" => {
                config.sequence_length = args
                    .next()
                    .ok_or("--seq-len requires an integer")?
                    .parse()
                    .map_err(|_| "invalid --seq-len")?;
            }
            "--batch-size" => {
                config.batch_size = args
                    .next()
                    .ok_or("--batch-size requires an integer")?
                    .parse()
                    .map_err(|_| "invalid --batch-size")?;
            }
            "--lr" => {
                config.learning_rate = args
                    .next()
                    .ok_or("--lr requires a float")?
                    .parse()
                    .map_err(|_| "invalid --lr")?;
            }
            "--epochs" => {
                config.epochs = args
                    .next()
                    .ok_or("--epochs requires an integer")?
                    .parse()
                    .map_err(|_| "invalid --epochs")?;
            }
            "--max-steps" => {
                let steps: usize = args
                    .next()
                    .ok_or("--max-steps requires an integer")?
                    .parse()
                    .map_err(|_| "invalid --max-steps")?;
                config.max_steps = Some(steps);
            }
            "--seed" => {
                config.seed = args
                    .next()
                    .ok_or("--seed requires an integer")?
                    .parse()
                    .map_err(|_| "invalid --seed")?;
            }
            other => return Err(format!("unknown argument {other:?}")),
        }
    }

    Ok(CliArgs {
        corpus,
        checkpoint_dir,
        run_name,
        resume,
        config,
    })
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args = parse_args().inspect_err(|_| print_usage())?;
    let corpus = PreparedCorpus::from_path(&args.corpus, CorpusPreparationConfig::default())?;
    let report = match &args.resume {
        Some(existing) => resume_baseline_training(
            existing,
            &corpus,
            &args.config,
            &args.checkpoint_dir,
            &args.run_name,
        )?,
        None => run_baseline_training(&corpus, &args.config, &args.checkpoint_dir, &args.run_name)?,
    };
    print!("{}", report.render_summary());
    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err}");
        process::exit(1);
    }
}
