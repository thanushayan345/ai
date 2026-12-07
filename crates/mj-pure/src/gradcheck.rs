//! Finite-difference gradient checking for [`Var`] graphs.

use crate::error::{MjPureError, Result};
use crate::matrix::Matrix;
use crate::Var;

/// Summary of a successful gradient check.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GradientCheck {
    /// Largest absolute difference between analytic and numeric gradients.
    pub max_abs_error: f32,
    /// Largest relative difference between analytic and numeric gradients.
    pub max_rel_error: f32,
    /// Number of parameter elements compared.
    pub elements: usize,
}

/// Compare analytic gradients with central finite differences.
///
/// `loss_fn` is called repeatedly and must construct a fresh graph from the
/// current parameter values each time. Parameters are restored before the
/// function returns, and their analytic gradients remain available.
pub fn check_gradients<F>(
    params: &[Var],
    loss_fn: F,
    eps: f32,
    tolerance: f32,
) -> Result<GradientCheck>
where
    F: Fn() -> Result<Var>,
{
    if params.is_empty() {
        return Err(MjPureError::EmptyParameters);
    }
    if !(eps.is_finite() && eps > 0.0) {
        return Err(MjPureError::InvalidHyperparameter {
            name: "gradient_check_eps",
            value: eps,
        });
    }
    if !(tolerance.is_finite() && tolerance >= 0.0) {
        return Err(MjPureError::InvalidHyperparameter {
            name: "gradient_check_tolerance",
            value: tolerance,
        });
    }

    let originals: Vec<Matrix> = params.iter().map(Var::data).collect();

    let result = (|| -> Result<GradientCheck> {
        for param in params {
            param.zero_grad();
        }
        let loss = loss_fn()?;
        loss.backward()?;

        let analytic: Vec<Matrix> = params
            .iter()
            .enumerate()
            .map(|(index, param)| param.grad().ok_or(MjPureError::MissingGradient { index }))
            .collect::<Result<_>>()?;

        let mut max_abs_error = 0.0_f32;
        let mut max_rel_error = 0.0_f32;
        let mut elements = 0_usize;

        for (index, (param, base)) in params.iter().zip(originals.iter()).enumerate() {
            let (rows, cols) = base.dims();
            let grad = &analytic[index];
            let (grad_rows, grad_cols) = grad.dims();
            if (grad_rows, grad_cols) != (rows, cols) {
                return Err(MjPureError::GradientShapeMismatch {
                    param_rows: rows,
                    param_cols: cols,
                    grad_rows,
                    grad_cols,
                });
            }

            for row in 0..rows {
                for col in 0..cols {
                    let original = base
                        .get(row, col)
                        .expect("row and column are within the saved parameter shape");

                    let mut plus = base.clone();
                    plus.set(row, col, original + eps)?;
                    param.set_data(plus)?;
                    let plus_loss = loss_fn()?.item()?;

                    let mut minus = base.clone();
                    minus.set(row, col, original - eps)?;
                    param.set_data(minus)?;
                    let minus_loss = loss_fn()?.item()?;

                    param.set_data(base.clone())?;

                    let numeric = (plus_loss - minus_loss) / (2.0 * eps);
                    let analytic_value = grad.data()[row * cols + col];
                    let abs_error = (analytic_value - numeric).abs();
                    let denominator = analytic_value.abs().max(numeric.abs()).max(1.0);
                    let rel_error = abs_error / denominator;

                    max_abs_error = max_abs_error.max(abs_error);
                    max_rel_error = max_rel_error.max(rel_error);
                    elements += 1;
                }
            }
        }

        if max_abs_error > tolerance && max_rel_error > tolerance {
            return Err(MjPureError::GradientCheckFailed {
                max_abs_error,
                max_rel_error,
                tolerance,
            });
        }

        Ok(GradientCheck {
            max_abs_error,
            max_rel_error,
            elements,
        })
    })();

    for (param, original) in params.iter().zip(originals) {
        param.set_data(original)?;
    }

    result
}

#[cfg(test)]
mod tests {
    use std::cell::Cell;

    use super::*;

    fn leaf(rows: &[&[f32]]) -> Var {
        Var::leaf(Matrix::from_rows(rows).unwrap(), true)
    }

    #[test]
    fn empty_parameters_and_invalid_options_are_rejected() {
        assert!(matches!(
            check_gradients(&[], || unreachable!(), 1e-2, 1e-2),
            Err(MjPureError::EmptyParameters)
        ));

        let x = leaf(&[&[1.0]]);
        assert!(matches!(
            check_gradients(std::slice::from_ref(&x), || Ok(x.mul(&x)?.sum()), 0.0, 1e-2),
            Err(MjPureError::InvalidHyperparameter {
                name: "gradient_check_eps",
                ..
            })
        ));
        assert!(matches!(
            check_gradients(
                std::slice::from_ref(&x),
                || Ok(x.mul(&x)?.sum()),
                1e-2,
                -1.0
            ),
            Err(MjPureError::InvalidHyperparameter {
                name: "gradient_check_tolerance",
                ..
            })
        ));
    }

    #[test]
    fn successful_check_restores_parameters_and_keeps_analytic_gradients() {
        let x = leaf(&[&[0.7, -1.2]]);
        let original = x.data();

        let report = check_gradients(
            std::slice::from_ref(&x),
            || Ok(x.mul(&x)?.sum()),
            1e-2,
            5e-2,
        )
        .unwrap();

        assert_eq!(x.data(), original);
        assert_eq!(report.elements, 2);
        assert!(x.grad().is_some());
    }

    #[test]
    fn parameters_are_restored_when_the_loss_function_errors() {
        let x = leaf(&[&[1.5]]);
        let original = x.data();
        let calls = Cell::new(0_usize);

        let result = check_gradients(
            std::slice::from_ref(&x),
            || {
                calls.set(calls.get() + 1);
                if calls.get() == 1 {
                    Ok(x.mul(&x)?.sum())
                } else {
                    Err(MjPureError::EmptyParameters)
                }
            },
            1e-2,
            1e-1,
        );

        assert!(result.is_err());
        assert_eq!(x.data(), original);
    }
}
