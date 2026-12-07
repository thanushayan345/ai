use burn::prelude::*;
use mj_burn::{cpu_device, Mlp, MlpConfig};
use tracing::info;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    init_logging();
    info!("running mj-burn smoke example");

    let device = cpu_device();
    let model = Mlp::new(MlpConfig::new(4, 8, 3), &device)?;
    let input = Tensor::<2>::from_floats([[0.1, 0.2, 0.3, 0.4], [1.0, 0.0, -1.0, 0.5]], &device);
    let logits = model.forward(input)?;

    info!(
        dims = ?logits.dims(),
        logits = ?logits.to_data().try_to_vec::<f32>()?,
        "mj-burn forward pass"
    );

    Ok(())
}

fn init_logging() {
    use tracing_subscriber::{fmt, EnvFilter};
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = fmt().with_env_filter(filter).with_target(false).try_init();
}
