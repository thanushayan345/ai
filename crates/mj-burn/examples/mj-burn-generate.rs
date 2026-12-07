use std::env;
use std::path::PathBuf;
use std::process;

use mj_burn::{GenerationConfig, LanguageModelInference, SamplingStrategy};

struct CliArgs {
    checkpoint: PathBuf,
    prompt: String,
    max_new_tokens: usize,
    strategy: String,
    temperature: f64,
    top_k: usize,
    seed: u64,
    stop_on_eos: bool,
}

fn print_usage() {
    eprintln!(
        "Usage: mj-burn-generate --checkpoint <DIR> --prompt <TEXT> [OPTIONS]\n\n\
         Options:\n  \
           --checkpoint <DIR>      Path to v2 checkpoint directory with tokenizer/artifact.txt\n  \
           --prompt <TEXT>         Prompt text (Tamil, English, or mixed)\n  \
           --max-new-tokens <N>    Maximum tokens to generate (default: 32)\n  \
           --strategy <NAME>       greedy | temperature | top-k (default: greedy)\n  \
           --temperature <FLOAT>   Sampling temperature > 0 (default: 1.0)\n  \
           --top-k <N>             Top-k candidate count > 0 (default: 10)\n  \
           --seed <U64>            Deterministic PRNG seed (default: 42)\n  \
           --no-eos-stop           Continue generating even if EOS is predicted\n  \
           --help                  Show this help message"
    );
}

fn parse_args() -> Result<CliArgs, String> {
    let mut checkpoint: Option<PathBuf> = None;
    let mut prompt: Option<String> = None;
    let mut max_new_tokens: usize = 32;
    let mut strategy = String::from("greedy");
    let mut temperature: f64 = 1.0;
    let mut top_k: usize = 10;
    let mut seed: u64 = 42;
    let mut stop_on_eos = true;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--help" | "-h" => {
                print_usage();
                process::exit(0);
            }
            "--checkpoint" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--checkpoint requires a directory path".to_string())?;
                checkpoint = Some(PathBuf::from(value));
            }
            "--prompt" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--prompt requires a string value".to_string())?;
                prompt = Some(value);
            }
            "--max-new-tokens" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--max-new-tokens requires an integer".to_string())?;
                max_new_tokens = value
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --max-new-tokens value {value:?}"))?;
            }
            "--strategy" => {
                let value = args.next().ok_or_else(|| {
                    "--strategy requires greedy, temperature, or top-k".to_string()
                })?;
                strategy = value;
            }
            "--temperature" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--temperature requires a float".to_string())?;
                temperature = value
                    .parse::<f64>()
                    .map_err(|_| format!("invalid --temperature value {value:?}"))?;
            }
            "--top-k" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--top-k requires an integer".to_string())?;
                top_k = value
                    .parse::<usize>()
                    .map_err(|_| format!("invalid --top-k value {value:?}"))?;
            }
            "--seed" => {
                let value = args
                    .next()
                    .ok_or_else(|| "--seed requires an integer".to_string())?;
                seed = value
                    .parse::<u64>()
                    .map_err(|_| format!("invalid --seed value {value:?}"))?;
            }
            "--no-eos-stop" => {
                stop_on_eos = false;
            }
            other => {
                return Err(format!("unknown argument {other:?}"));
            }
        }
    }

    let checkpoint = checkpoint.ok_or_else(|| "missing required --checkpoint <DIR>".to_string())?;
    let prompt = prompt.ok_or_else(|| "missing required --prompt <TEXT>".to_string())?;

    Ok(CliArgs {
        checkpoint,
        prompt,
        max_new_tokens,
        strategy,
        temperature,
        top_k,
        seed,
        stop_on_eos,
    })
}

fn run() -> Result<(), Box<dyn std::error::Error>> {
    let args = parse_args().map_err(|msg| {
        print_usage();
        msg
    })?;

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
            return Err(format!(
                "unsupported --strategy {other:?}; expected greedy, temperature, or top-k"
            )
            .into());
        }
    };

    let config = GenerationConfig::new(args.max_new_tokens)
        .with_sampling(sampling)
        .with_seed(args.seed)
        .with_stop_on_eos(args.stop_on_eos);

    let engine = LanguageModelInference::load(&args.checkpoint)?;
    let output = engine.generate(&args.prompt, &config)?;

    println!("Checkpoint: {}", args.checkpoint.display());
    println!(
        "Tokenizer:  {} (vocab {}, fingerprint {})",
        engine.identity().kind.as_str(),
        engine.identity().vocab_size,
        engine.identity().fingerprint
    );
    println!("Prompt:     {:?}", output.prompt);
    println!("Generated:  {:?}", output.generated_text);
    println!(
        "Tokens:     prompt={}, generated={}, total={}, stopped_on_eos={}",
        output.stats.prompt_tokens,
        output.stats.generated_tokens,
        output.stats.total_tokens,
        output.stats.stopped_on_eos
    );
    println!(
        "Timing:     encode={:.4}s, forward={:.4}s, total={:.4}s ({:.2} tok/s)",
        output.stats.prompt_encoding_seconds,
        output.stats.forward_seconds,
        output.stats.total_seconds,
        output.stats.tokens_per_second
    );
    Ok(())
}

fn main() {
    if let Err(err) = run() {
        eprintln!("error: {err}");
        process::exit(1);
    }
}
