mod common;

use common::{CliResult, Options};
use mj_burn::{device_for_kind, GenerationConfig, LanguageModelInference};

const HELP: &str = "Usage: infer_lm --checkpoint DIR --prompt TEXT [OPTIONS]
  --backend cpu|cuda      Default cpu. CUDA requires --features cuda
  --gpu-index N           Visible CUDA GPU index (default 0)
  --max-new-tokens N      Default 16
  --temperature FLOAT     Use temperature sampling (default greedy)
  --top-k N               Restrict sampling to N tokens (default temperature 1)
  --seed N                Sampling seed (default 42)
  --ignore-eos            Keep generating after an EOS token";

fn main() -> std::process::ExitCode {
    common::entry(HELP, run)
}

fn run(args: Vec<String>) -> CliResult<()> {
    let options = Options::parse(
        args,
        &[
            "--checkpoint",
            "--prompt",
            "--max-new-tokens",
            "--temperature",
            "--top-k",
            "--seed",
        ],
        &["--ignore-eos"],
    )?;
    let device = device_for_kind(options.backend()?)?;
    let inference =
        LanguageModelInference::load_on_device(options.required("--checkpoint")?, &device)?;
    let mut config = GenerationConfig::new(options.optional("--max-new-tokens")?.unwrap_or(16))
        .with_seed(options.optional("--seed")?.unwrap_or(42))
        .with_stop_on_eos(options.get("--ignore-eos").is_none());
    let temperature = options.optional("--temperature")?;
    if let Some(k) = options.optional("--top-k")? {
        config = config.with_top_k(k, temperature.unwrap_or(1.0));
    } else if let Some(temperature) = temperature {
        config = config.with_temperature(temperature);
    }
    let output = inference.generate(options.required("--prompt")?, &config)?;
    println!("{}", output.generated_text);
    Ok(())
}
