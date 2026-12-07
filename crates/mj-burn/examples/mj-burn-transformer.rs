use burn::prelude::*;
use mj_burn::{cpu_device, Transformer, TransformerConfig};
use tracing::info;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    init_logging();
    let device = cpu_device();
    device.seed(42);

    let model = Transformer::new(TransformerConfig::small(), &device)?;
    let prompt = Tensor::<2, Int>::from_ints([[1, 2, 3, 4]], &device);

    let logits = model.forward(prompt.clone())?;
    let generated = model.generate(prompt, 8)?;

    info!(
        config = ?model.config(),
        logits_dims = ?logits.dims(),
        generated_dims = ?generated.dims(),
        generated = ?generated.try_into_vec_as::<i64>()?,
        "mj-burn transformer forward and greedy generation"
    );

    Ok(())
}

fn init_logging() {
    use tracing_subscriber::{fmt, EnvFilter};
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = fmt().with_env_filter(filter).with_target(false).try_init();
}
