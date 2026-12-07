use mj_pure::{softmax_rows, Dense, Matrix, Mlp};
use tracing::info;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    init_logging();
    info!("running mj-pure smoke example");

    let hidden = Dense::new(
        Matrix::from_rows(&[&[0.5, -0.25, 0.75], &[1.0, 0.0, -1.0]])?,
        vec![0.1, -0.2, 0.05],
    )?;
    let output = Dense::new(
        Matrix::from_rows(&[&[1.0, 0.0], &[0.0, 1.0], &[1.0, 1.0]])?,
        vec![0.0, 0.0],
    )?;
    let model = Mlp::new(hidden, output)?;

    let input = Matrix::from_rows(&[&[1.0, 2.0]])?;
    let logits = model.forward(&input)?;
    let probabilities = softmax_rows(&logits)?;

    info!(
        input = ?input.data(),
        logits = ?logits.data(),
        probabilities = ?probabilities.data(),
        "mj-pure forward pass"
    );

    Ok(())
}

fn init_logging() {
    use tracing_subscriber::{fmt, EnvFilter};
    let filter = EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info"));
    let _ = fmt().with_env_filter(filter).with_target(false).try_init();
}
