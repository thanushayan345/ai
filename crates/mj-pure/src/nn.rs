//! Hand-written dense layers and activations.

use crate::error::{MjPureError, Result};
use crate::matrix::Matrix;
use tracing::{debug, trace};

/// Fully connected layer: `y = xW + b`.
#[derive(Clone, Debug, PartialEq)]
pub struct Dense {
    weight: Matrix,
    bias: Vec<f32>,
}

impl Dense {
    /// Create a layer from a `[input_dim, output_dim]` weight matrix and a
    /// bias vector of length `output_dim`.
    pub fn new(weight: Matrix, bias: Vec<f32>) -> Result<Self> {
        let (weight_rows, weight_cols) = weight.dims();
        if bias.len() != weight_cols {
            return Err(MjPureError::BiasLengthMismatch {
                weight_rows,
                weight_cols,
                bias: bias.len(),
            });
        }
        weight.ensure_finite()?;
        if bias.iter().any(|value| !value.is_finite()) {
            return Err(MjPureError::NonFiniteValue {
                row: 0,
                col: 0,
                value: f32::NAN,
            });
        }

        debug!(
            input_dim = weight_rows,
            output_dim = weight_cols,
            "dense layer created"
        );
        Ok(Self { weight, bias })
    }

    /// Input width expected by this layer.
    pub fn input_dim(&self) -> usize {
        self.weight.dims().0
    }

    /// Output width produced by this layer.
    pub fn output_dim(&self) -> usize {
        self.weight.dims().1
    }

    /// Apply the affine transformation to a `[batch, input_dim]` matrix.
    pub fn forward(&self, input: &Matrix) -> Result<Matrix> {
        let (_, input_width) = input.dims();
        if input_width != self.input_dim() {
            return Err(MjPureError::InputWidthMismatch {
                expected: self.input_dim(),
                actual: input_width,
            });
        }
        input.ensure_finite()?;

        let linear = input.matmul(&self.weight)?;
        let (rows, cols) = linear.dims();
        let mut data = linear.data().to_vec();
        for row in 0..rows {
            for col in 0..cols {
                data[row * cols + col] += self.bias[col];
            }
        }

        let output = Matrix::from_vec(rows, cols, data)?;
        trace!(rows, cols, "dense forward completed");
        Ok(output)
    }
}

/// Rectified linear unit, applied element-wise.
pub fn relu(input: &Matrix) -> Matrix {
    let (rows, cols) = input.dims();
    let data = input.data().iter().map(|value| value.max(0.0)).collect();
    Matrix::from_vec(rows, cols, data).expect("relu preserves a valid matrix shape")
}

/// Numerically stable softmax over each row.
pub fn softmax_rows(input: &Matrix) -> Result<Matrix> {
    input.ensure_finite()?;
    let (rows, cols) = input.dims();
    let mut data = Vec::with_capacity(rows * cols);

    for row in 0..rows {
        let values = input.row(row)?;
        let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0_f32;
        let mut row_exp = Vec::with_capacity(cols);
        for value in values {
            let exp = (value - max).exp();
            sum += exp;
            row_exp.push(exp);
        }
        for exp in row_exp {
            data.push(exp / sum);
        }
    }

    Matrix::from_vec(rows, cols, data)
}

/// Numerically stable log-softmax over each row.
pub fn log_softmax_rows(input: &Matrix) -> Result<Matrix> {
    input.ensure_finite()?;
    let (rows, cols) = input.dims();
    let mut data = Vec::with_capacity(rows * cols);

    for row in 0..rows {
        let values = input.row(row)?;
        let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum_exp: f32 = values.iter().map(|value| (value - max).exp()).sum();
        let log_sum_exp = max + sum_exp.ln();

        for value in values {
            data.push(value - log_sum_exp);
        }
    }

    Matrix::from_vec(rows, cols, data)
}

/// GELU activation using the common tanh approximation.
///
/// `0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))`
pub fn gelu(input: &Matrix) -> Matrix {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    const CUBIC_COEFFICIENT: f32 = 0.044_715;

    let (rows, cols) = input.dims();
    let data = input
        .data()
        .iter()
        .map(|value| {
            let x = *value;
            let inner = SQRT_2_OVER_PI * (x + CUBIC_COEFFICIENT * x * x * x);
            0.5 * x * (1.0 + inner.tanh())
        })
        .collect();
    Matrix::from_vec(rows, cols, data).expect("gelu preserves a valid matrix shape")
}

/// Derivative of the tanh-approximated GELU.
pub fn gelu_grad(input: &Matrix) -> Matrix {
    const SQRT_2_OVER_PI: f32 = 0.797_884_6;
    const CUBIC_COEFFICIENT: f32 = 0.044_715;

    let (rows, cols) = input.dims();
    let data = input
        .data()
        .iter()
        .map(|value| {
            let x = *value;
            let inner = SQRT_2_OVER_PI * (x + CUBIC_COEFFICIENT * x * x * x);
            let tanh = inner.tanh();
            let inner_grad = SQRT_2_OVER_PI * (1.0 + 3.0 * CUBIC_COEFFICIENT * x * x);
            0.5 * (1.0 + tanh) + 0.5 * x * (1.0 - tanh * tanh) * inner_grad
        })
        .collect();
    Matrix::from_vec(rows, cols, data).expect("gelu_grad preserves a valid matrix shape")
}

/// Layer normalization over the last axis.
///
/// `gamma` and `beta` must both have shape `[1, input_cols]`. The biased
/// variance (`1/N`) is used, matching the standard Transformer definition.
pub fn layer_norm_rows(input: &Matrix, gamma: &Matrix, beta: &Matrix, eps: f32) -> Result<Matrix> {
    let (rows, cols) = input.dims();
    let (gamma_rows, gamma_cols) = gamma.dims();
    let (beta_rows, beta_cols) = beta.dims();

    if gamma_rows != 1 || gamma_cols != cols || beta_rows != 1 || beta_cols != cols {
        return Err(MjPureError::LayerNormShape {
            cols,
            gamma_rows,
            gamma_cols,
            beta_rows,
            beta_cols,
        });
    }
    if !(eps.is_finite() && eps > 0.0) {
        return Err(MjPureError::InvalidHyperparameter {
            name: "layer_norm_eps",
            value: eps,
        });
    }

    input.ensure_finite()?;
    gamma.ensure_finite()?;
    beta.ensure_finite()?;

    let mut output = Vec::with_capacity(rows * cols);
    for row in 0..rows {
        let values = input.row(row)?;
        let mean = values.iter().copied().sum::<f32>() / cols as f32;
        let variance = values
            .iter()
            .map(|value| {
                let centered = value - mean;
                centered * centered
            })
            .sum::<f32>()
            / cols as f32;
        let inv_std = 1.0 / (variance + eps).sqrt();

        for (col, value) in values.iter().enumerate() {
            let normalized = (*value - mean) * inv_std;
            output.push(normalized * gamma.data()[col] + beta.data()[col]);
        }
    }

    Matrix::from_vec(rows, cols, output)
}

/// Mean cross-entropy between logits and integer class targets.
///
/// The log-sum-exp form is used for numerical stability.
pub fn cross_entropy_with_logits(logits: &Matrix, targets: &[usize]) -> Result<f32> {
    let (rows, cols) = logits.dims();
    if targets.len() != rows {
        return Err(MjPureError::TargetCountMismatch {
            rows,
            targets: targets.len(),
        });
    }
    logits.ensure_finite()?;

    let mut total = 0.0_f32;
    for (row, target) in targets.iter().copied().enumerate() {
        if target >= cols {
            return Err(MjPureError::InvalidTarget {
                index: target,
                classes: cols,
            });
        }

        let values = logits.row(row)?;
        let max = values.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let sum_exp: f32 = values.iter().map(|value| (value - max).exp()).sum();
        let log_sum_exp = max + sum_exp.ln();
        total += log_sum_exp - values[target];
    }

    Ok(total / rows as f32)
}

/// A minimal two-layer perceptron.
#[derive(Clone, Debug, PartialEq)]
pub struct Mlp {
    hidden: Dense,
    output: Dense,
}

impl Mlp {
    /// Create an MLP, validating that the hidden and output widths line up.
    pub fn new(hidden: Dense, output: Dense) -> Result<Self> {
        if hidden.output_dim() != output.input_dim() {
            return Err(MjPureError::LayerWidthMismatch {
                previous: hidden.output_dim(),
                next: output.input_dim(),
            });
        }
        debug!(
            input_dim = hidden.input_dim(),
            hidden_dim = hidden.output_dim(),
            output_dim = output.output_dim(),
            "mlp created"
        );
        Ok(Self { hidden, output })
    }

    /// Run `relu(xW1 + b1)W2 + b2`.
    pub fn forward(&self, input: &Matrix) -> Result<Matrix> {
        let hidden = self.hidden.forward(input)?;
        let activated = relu(&hidden);
        self.output.forward(&activated)
    }

    /// Input width expected by the MLP.
    pub fn input_dim(&self) -> usize {
        self.hidden.input_dim()
    }

    /// Output width produced by the MLP.
    pub fn output_dim(&self) -> usize {
        self.output.output_dim()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dense_identity() -> Dense {
        let weight = Matrix::from_rows(&[&[1.0, 0.0], &[0.0, 1.0]]).unwrap();
        Dense::new(weight, vec![0.5, -0.5]).unwrap()
    }

    #[test]
    fn dense_forward_adds_bias() {
        let layer = dense_identity();
        let input = Matrix::from_rows(&[&[1.0, 2.0]]).unwrap();
        let output = layer.forward(&input).unwrap();
        assert_eq!(output.data(), &[1.5, 1.5]);
    }

    #[test]
    fn dense_rejects_wrong_input_width() {
        let layer = dense_identity();
        let input = Matrix::from_rows(&[&[1.0, 2.0, 3.0]]).unwrap();
        assert!(matches!(
            layer.forward(&input),
            Err(MjPureError::InputWidthMismatch { .. })
        ));
    }

    #[test]
    fn relu_clamps_negatives() {
        let input = Matrix::from_rows(&[&[-1.0, 0.0, 2.0]]).unwrap();
        assert_eq!(relu(&input).data(), &[0.0, 0.0, 2.0]);
    }

    #[test]
    fn softmax_rows_are_probabilities() {
        let input = Matrix::from_rows(&[&[1.0, 1.0], &[1.0, 3.0]]).unwrap();
        let output = softmax_rows(&input).unwrap();
        let rows = [output.row(0).unwrap(), output.row(1).unwrap()];
        for row in rows {
            let sum: f32 = row.iter().sum();
            assert!((sum - 1.0).abs() < 1e-6);
            assert!(row.iter().all(|value| *value >= 0.0 && *value <= 1.0));
        }
        assert!(output.row(1).unwrap()[1] > output.row(1).unwrap()[0]);
    }

    #[test]
    fn mlp_runs_end_to_end() {
        let hidden = Dense::new(
            Matrix::from_rows(&[&[1.0, 0.0], &[0.0, 1.0]]).unwrap(),
            vec![0.0, 0.0],
        )
        .unwrap();
        let output = Dense::new(
            Matrix::from_rows(&[&[1.0, 0.0], &[0.0, 1.0]]).unwrap(),
            vec![0.0, 0.0],
        )
        .unwrap();
        let model = Mlp::new(hidden, output).unwrap();
        let input = Matrix::from_rows(&[&[-1.0, 2.0]]).unwrap();
        let prediction = model.forward(&input).unwrap();
        assert_eq!(prediction.data(), &[0.0, 2.0]);
    }

    #[test]
    fn log_softmax_matches_log_of_softmax() {
        let input = Matrix::from_rows(&[&[1.0, 2.0, 3.0], &[-1.0, 0.0, 1.0]]).unwrap();
        let log_probs = log_softmax_rows(&input).unwrap();
        let probs = softmax_rows(&input).unwrap();

        for (log_prob, prob) in log_probs.data().iter().zip(probs.data()) {
            assert!((log_prob - prob.ln()).abs() < 1e-5);
        }
        for row in 0..2 {
            let sum: f32 = log_probs.row(row).unwrap().iter().map(|v| v.exp()).sum();
            assert!((sum - 1.0).abs() < 1e-5);
        }
    }

    #[test]
    fn softmax_is_stable_for_large_logits() {
        let input = Matrix::from_rows(&[&[1000.0, 1000.0], &[-1000.0, -1000.0]]).unwrap();
        let probs = softmax_rows(&input).unwrap();
        for row in 0..2 {
            let values = probs.row(row).unwrap();
            assert!(values.iter().all(|value| value.is_finite()));
            assert!((values[0] - 0.5).abs() < 1e-6);
        }

        let log_probs = log_softmax_rows(&input).unwrap();
        assert!(log_probs.data().iter().all(|value| value.is_finite()));
    }

    #[test]
    fn gelu_matches_known_values_and_derivative() {
        let input = Matrix::from_rows(&[&[-1.0, 0.0, 1.0]]).unwrap();
        let values = gelu(&input);
        assert!((values.data()[0] - -0.158_808).abs() < 1e-4);
        assert!((values.data()[1] - 0.0).abs() < 1e-6);
        assert!((values.data()[2] - 0.841_192).abs() < 1e-4);

        let grad = gelu_grad(&input);
        for (x, analytic) in [-1.0_f32, 0.0, 1.0].iter().zip(grad.data()) {
            let eps = 1e-3;
            let plus = gelu(&Matrix::from_vec(1, 1, vec![x + eps]).unwrap());
            let minus = gelu(&Matrix::from_vec(1, 1, vec![x - eps]).unwrap());
            let numeric = (plus.data()[0] - minus.data()[0]) / (2.0 * eps);
            assert!((analytic - numeric).abs() < 2e-3);
        }
    }

    #[test]
    fn layer_norm_normalizes_each_row() {
        let input = Matrix::from_rows(&[&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]]).unwrap();
        let gamma = Matrix::from_rows(&[&[1.0, 1.0, 1.0]]).unwrap();
        let beta = Matrix::from_rows(&[&[0.0, 0.0, 0.0]]).unwrap();
        let output = layer_norm_rows(&input, &gamma, &beta, 1e-5).unwrap();

        for row in 0..2 {
            let values = output.row(row).unwrap();
            let mean = values.iter().sum::<f32>() / 3.0;
            let variance = values
                .iter()
                .map(|value| (value - mean).powi(2))
                .sum::<f32>()
                / 3.0;
            assert!(mean.abs() < 1e-5);
            assert!((variance - 1.0).abs() < 1e-4);
        }
    }

    #[test]
    fn layer_norm_applies_gamma_and_beta() {
        let input = Matrix::from_rows(&[&[1.0, 2.0, 3.0]]).unwrap();
        let gamma = Matrix::from_rows(&[&[2.0, 2.0, 2.0]]).unwrap();
        let beta = Matrix::from_rows(&[&[10.0, 10.0, 10.0]]).unwrap();
        let output = layer_norm_rows(&input, &gamma, &beta, 1e-5).unwrap();
        let mean = output.data().iter().sum::<f32>() / 3.0;
        assert!((mean - 10.0).abs() < 1e-4);
        assert!(output.data()[0] < output.data()[1]);
        assert!(output.data()[1] < output.data()[2]);
    }

    #[test]
    fn layer_norm_rejects_wrong_shapes_and_eps() {
        let input = Matrix::from_rows(&[&[1.0, 2.0]]).unwrap();
        let bad_gamma = Matrix::from_rows(&[&[1.0]]).unwrap();
        let beta = Matrix::from_rows(&[&[0.0, 0.0]]).unwrap();
        assert!(matches!(
            layer_norm_rows(&input, &bad_gamma, &beta, 1e-5),
            Err(MjPureError::LayerNormShape { .. })
        ));

        let good_gamma = Matrix::from_rows(&[&[1.0, 1.0]]).unwrap();
        assert!(matches!(
            layer_norm_rows(&input, &good_gamma, &beta, 0.0),
            Err(MjPureError::InvalidHyperparameter {
                name: "layer_norm_eps",
                ..
            })
        ));
    }

    #[test]
    fn cross_entropy_matches_known_values() {
        let uniform = Matrix::from_rows(&[&[0.0, 0.0]]).unwrap();
        assert!((cross_entropy_with_logits(&uniform, &[0]).unwrap() - 2.0_f32.ln()).abs() < 1e-6);

        let confident = Matrix::from_rows(&[&[1.0, 0.0]]).unwrap();
        let expected = (1.0_f32 + 1.0_f32.exp()).ln() - 1.0;
        assert!((cross_entropy_with_logits(&confident, &[0]).unwrap() - expected).abs() < 1e-6);

        let batch = Matrix::from_rows(&[&[0.0, 0.0], &[0.0, 0.0]]).unwrap();
        assert!((cross_entropy_with_logits(&batch, &[0, 1]).unwrap() - 2.0_f32.ln()).abs() < 1e-6);
    }

    #[test]
    fn cross_entropy_rejects_bad_targets() {
        let logits = Matrix::from_rows(&[&[0.0, 0.0]]).unwrap();
        assert!(matches!(
            cross_entropy_with_logits(&logits, &[2]),
            Err(MjPureError::InvalidTarget { .. })
        ));
        assert!(matches!(
            cross_entropy_with_logits(&logits, &[0, 1]),
            Err(MjPureError::TargetCountMismatch { .. })
        ));
    }
}
