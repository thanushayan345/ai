//! Optimizers and gradient clipping for [`Var`] parameters.

use std::collections::HashMap;

use crate::error::{MjPureError, Result};
use crate::matrix::Matrix;
use crate::Var;

fn validate_positive(name: &'static str, value: f32) -> Result<()> {
    if value.is_finite() && value > 0.0 {
        Ok(())
    } else {
        Err(MjPureError::InvalidHyperparameter { name, value })
    }
}

fn validate_non_negative(name: &'static str, value: f32) -> Result<()> {
    if value.is_finite() && value >= 0.0 {
        Ok(())
    } else {
        Err(MjPureError::InvalidHyperparameter { name, value })
    }
}

fn validate_probability(name: &'static str, value: f32) -> Result<()> {
    if value.is_finite() && (0.0..1.0).contains(&value) {
        Ok(())
    } else {
        Err(MjPureError::InvalidHyperparameter { name, value })
    }
}

/// Plain stochastic gradient descent.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Sgd {
    lr: f32,
}

impl Sgd {
    /// Create SGD with the given learning rate.
    pub fn new(lr: f32) -> Result<Self> {
        validate_positive("sgd_lr", lr)?;
        Ok(Self { lr })
    }

    /// Learning rate.
    pub fn lr(&self) -> f32 {
        self.lr
    }

    /// Apply one update to every parameter that has a gradient.
    pub fn step(&self, params: &[Var]) -> Result<()> {
        for param in params {
            let Some(grad) = param.grad() else {
                continue;
            };
            let value = param.data();
            let (rows, cols) = value.dims();
            let (grad_rows, grad_cols) = grad.dims();
            if (rows, cols) != (grad_rows, grad_cols) {
                return Err(MjPureError::GradientShapeMismatch {
                    param_rows: rows,
                    param_cols: cols,
                    grad_rows,
                    grad_cols,
                });
            }

            let data = value
                .data()
                .iter()
                .zip(grad.data())
                .map(|(param, grad)| param - self.lr * grad)
                .collect();
            param.set_data(Matrix::from_vec(rows, cols, data)?)?;
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
struct AdamState {
    m: Matrix,
    v: Matrix,
}

#[derive(Debug)]
struct AdamCore {
    lr: f32,
    beta1: f32,
    beta2: f32,
    eps: f32,
    t: u64,
    state: HashMap<usize, AdamState>,
}

impl AdamCore {
    fn new(lr: f32, beta1: f32, beta2: f32, eps: f32) -> Result<Self> {
        validate_positive("adam_lr", lr)?;
        validate_probability("adam_beta1", beta1)?;
        validate_probability("adam_beta2", beta2)?;
        validate_positive("adam_eps", eps)?;
        Ok(Self {
            lr,
            beta1,
            beta2,
            eps,
            t: 0,
            state: HashMap::new(),
        })
    }

    fn step(&mut self, params: &[Var], weight_decay: f32, decoupled: bool) -> Result<()> {
        self.t += 1;
        let lr = self.lr;
        let beta1 = self.beta1;
        let beta2 = self.beta2;
        let eps = self.eps;
        let bias_correction1 = 1.0 - beta1.powf(self.t as f32);
        let bias_correction2 = 1.0 - beta2.powf(self.t as f32);

        for param in params {
            let Some(grad) = param.grad() else {
                continue;
            };
            let value = param.data();
            let (rows, cols) = value.dims();
            let (grad_rows, grad_cols) = grad.dims();
            if (rows, cols) != (grad_rows, grad_cols) {
                return Err(MjPureError::GradientShapeMismatch {
                    param_rows: rows,
                    param_cols: cols,
                    grad_rows,
                    grad_cols,
                });
            }

            let state = self.state.entry(param.id()).or_insert_with(|| AdamState {
                m: Matrix::zeros(rows, cols).expect("parameter shape is non-empty"),
                v: Matrix::zeros(rows, cols).expect("parameter shape is non-empty"),
            });
            let (state_rows, state_cols) = state.m.dims();
            if (state_rows, state_cols) != (rows, cols) {
                return Err(MjPureError::OptimizerStateShapeMismatch {
                    param_rows: rows,
                    param_cols: cols,
                    state_rows,
                    state_cols,
                });
            }

            let mut new_params = Vec::with_capacity(rows * cols);
            let mut new_m = Vec::with_capacity(rows * cols);
            let mut new_v = Vec::with_capacity(rows * cols);

            for index in 0..rows * cols {
                let parameter = value.data()[index];
                let mut gradient = grad.data()[index];
                if !decoupled && weight_decay != 0.0 {
                    gradient += weight_decay * parameter;
                }

                let m = beta1 * state.m.data()[index] + (1.0 - beta1) * gradient;
                let v = beta2 * state.v.data()[index] + (1.0 - beta2) * gradient * gradient;
                let m_hat = m / bias_correction1;
                let v_hat = v / bias_correction2;
                let mut update = m_hat / (v_hat.sqrt() + eps);
                if decoupled {
                    update += weight_decay * parameter;
                }

                new_m.push(m);
                new_v.push(v);
                new_params.push(parameter - lr * update);
            }

            state.m = Matrix::from_vec(rows, cols, new_m)?;
            state.v = Matrix::from_vec(rows, cols, new_v)?;
            param.set_data(Matrix::from_vec(rows, cols, new_params)?)?;
        }
        Ok(())
    }
}

/// Adam with L2-style weight decay (decay is added to the gradient).
#[derive(Debug)]
pub struct Adam {
    core: AdamCore,
}

impl Adam {
    /// Create Adam with the usual defaults: `beta1=0.9`, `beta2=0.999`,
    /// `eps=1e-8`.
    pub fn new(lr: f32) -> Result<Self> {
        Self::with_params(lr, 0.9, 0.999, 1e-8)
    }

    /// Create Adam with explicit hyperparameters.
    pub fn with_params(lr: f32, beta1: f32, beta2: f32, eps: f32) -> Result<Self> {
        Ok(Self {
            core: AdamCore::new(lr, beta1, beta2, eps)?,
        })
    }

    /// Apply one Adam update.
    pub fn step(&mut self, params: &[Var]) -> Result<()> {
        self.core.step(params, 0.0, false)
    }
}

/// AdamW with decoupled weight decay.
#[derive(Debug)]
pub struct AdamW {
    core: AdamCore,
    weight_decay: f32,
}

impl AdamW {
    /// Create AdamW with the usual Adam defaults and the given weight decay.
    pub fn new(lr: f32, weight_decay: f32) -> Result<Self> {
        Self::with_params(lr, 0.9, 0.999, 1e-8, weight_decay)
    }

    /// Create AdamW with explicit hyperparameters.
    pub fn with_params(
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
    ) -> Result<Self> {
        validate_non_negative("adamw_weight_decay", weight_decay)?;
        Ok(Self {
            core: AdamCore::new(lr, beta1, beta2, eps)?,
            weight_decay,
        })
    }

    /// Apply one AdamW update.
    pub fn step(&mut self, params: &[Var]) -> Result<()> {
        self.core.step(params, self.weight_decay, true)
    }
}

/// Scale gradients so their global L2 norm is at most `max_norm`.
///
/// Returns the norm measured before clipping.
pub fn clip_grad_global_norm(params: &[Var], max_norm: f32) -> Result<f32> {
    validate_non_negative("clip_max_norm", max_norm)?;

    let mut sum_squares = 0.0_f32;
    for param in params {
        if let Some(grad) = param.grad() {
            for value in grad.data() {
                sum_squares += value * value;
            }
        }
    }
    let norm = sum_squares.sqrt();

    if norm > max_norm && norm > 0.0 {
        let scale = max_norm / norm;
        for param in params {
            if let Some(grad) = param.grad() {
                param.set_grad(grad.scale(scale))?;
            }
        }
    }

    Ok(norm)
}

/// Clamp every gradient element into `[-max_value, max_value]`.
pub fn clip_grad_value(params: &[Var], max_value: f32) -> Result<()> {
    validate_non_negative("clip_max_value", max_value)?;

    for param in params {
        if let Some(grad) = param.grad() {
            let (rows, cols) = grad.dims();
            let data = grad
                .data()
                .iter()
                .map(|value| value.clamp(-max_value, max_value))
                .collect();
            param.set_grad(Matrix::from_vec(rows, cols, data)?)?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scalar(value: f32) -> Var {
        Var::leaf(Matrix::from_vec(1, 1, vec![value]).unwrap(), true)
    }

    fn square_loss(param: &Var) -> Var {
        param.mul(param).unwrap()
    }

    #[test]
    fn sgd_moves_against_the_gradient() {
        let param = scalar(2.0);
        let loss = square_loss(&param);
        loss.backward().unwrap();

        let optimizer = Sgd::new(0.1).unwrap();
        optimizer.step(std::slice::from_ref(&param)).unwrap();

        assert!((param.item().unwrap() - 1.6).abs() < 1e-6);
        assert_eq!(optimizer.lr(), 0.1);
    }

    #[test]
    fn adam_first_step_matches_sign_update() {
        let param = scalar(2.0);
        let loss = square_loss(&param);
        loss.backward().unwrap();

        let mut optimizer = Adam::new(0.1).unwrap();
        optimizer.step(std::slice::from_ref(&param)).unwrap();

        assert!((param.item().unwrap() - 1.9).abs() < 1e-4);
    }

    #[test]
    fn adamw_applies_decoupled_weight_decay() {
        let param = scalar(1.0);
        param
            .set_grad(Matrix::from_vec(1, 1, vec![0.0]).unwrap())
            .unwrap();

        let mut optimizer = AdamW::new(0.1, 0.1).unwrap();
        optimizer.step(std::slice::from_ref(&param)).unwrap();

        assert!((param.item().unwrap() - 0.99).abs() < 1e-5);
    }

    #[test]
    fn gradient_clipping_scales_the_global_norm() {
        let param = scalar(10.0);
        let loss = square_loss(&param);
        loss.backward().unwrap();
        assert!((param.grad().unwrap().data()[0] - 20.0).abs() < 1e-5);

        let norm = clip_grad_global_norm(std::slice::from_ref(&param), 1.0).unwrap();
        assert!((norm - 20.0).abs() < 1e-4);
        assert!((param.grad().unwrap().data()[0] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn value_clipping_limits_each_element() {
        let param = Var::leaf(Matrix::from_rows(&[&[1.0, 2.0]]).unwrap(), true);
        param
            .set_grad(Matrix::from_rows(&[&[-5.0, 2.0]]).unwrap())
            .unwrap();

        clip_grad_value(std::slice::from_ref(&param), 1.0).unwrap();
        assert_eq!(param.grad().unwrap().data(), &[-1.0, 1.0]);
    }

    #[test]
    fn invalid_hyperparameters_are_rejected() {
        assert!(matches!(
            Sgd::new(0.0),
            Err(MjPureError::InvalidHyperparameter { name: "sgd_lr", .. })
        ));
        assert!(matches!(
            Adam::with_params(0.1, 1.0, 0.999, 1e-8),
            Err(MjPureError::InvalidHyperparameter {
                name: "adam_beta1",
                ..
            })
        ));
        assert!(matches!(
            AdamW::new(0.1, -1.0),
            Err(MjPureError::InvalidHyperparameter {
                name: "adamw_weight_decay",
                ..
            })
        ));
    }
}
