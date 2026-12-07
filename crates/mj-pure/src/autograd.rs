//! A small reverse-mode automatic differentiation engine.
//!
//! Values are [`Var`] handles backed by `Rc<RefCell<..>>`. Every non-leaf
//! operation stores a closure that receives the upstream gradient and returns
//! one gradient per parent. [`Var::backward`] walks a topological ordering of
//! the graph and accumulates gradients into each node.
//!
//! The design favours clarity over speed: graphs are tiny during development
//! and the target device has only 4 GB of RAM. No external autograd or tensor
//! framework is used.

use std::{
    cell::RefCell,
    collections::{hash_map::Entry, HashMap, HashSet},
    rc::Rc,
};

use crate::error::{MjPureError, Result};
use crate::matrix::Matrix;
use crate::nn;

type BackwardFn = Rc<dyn Fn(&Matrix) -> Result<Vec<Matrix>>>;

struct Node {
    data: Matrix,
    grad: Option<Matrix>,
    requires_grad: bool,
    parents: Vec<Var>,
    backward: Option<BackwardFn>,
}

/// A differentiable value in the computation graph.
#[derive(Clone)]
pub struct Var(Rc<RefCell<Node>>);

impl std::fmt::Debug for Var {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let node = self.0.borrow();
        f.debug_struct("Var")
            .field("dims", &node.data.dims())
            .field("requires_grad", &node.requires_grad)
            .field("has_grad", &node.grad.is_some())
            .finish()
    }
}

impl Var {
    /// Create a leaf value. Leaves are where gradients are stored.
    pub fn leaf(data: Matrix, requires_grad: bool) -> Self {
        Self(Rc::new(RefCell::new(Node {
            data,
            grad: None,
            requires_grad,
            parents: Vec::new(),
            backward: None,
        })))
    }

    /// Create a non-differentiable constant.
    pub fn constant(data: Matrix) -> Self {
        Self::leaf(data, false)
    }

    /// Clone the current value.
    pub fn data(&self) -> Matrix {
        self.0.borrow().data.clone()
    }

    /// Shape of the value.
    pub fn dims(&self) -> (usize, usize) {
        self.0.borrow().data.dims()
    }

    /// Whether this value participates in gradient computation.
    pub fn requires_grad(&self) -> bool {
        self.0.borrow().requires_grad
    }

    /// Current accumulated gradient, if any.
    pub fn grad(&self) -> Option<Matrix> {
        self.0.borrow().grad.clone()
    }

    /// Stable identity used for optimizer state.
    pub(crate) fn id(&self) -> usize {
        Rc::as_ptr(&self.0) as usize
    }

    /// Replace the stored value without touching its gradient.
    pub fn set_data(&self, data: Matrix) -> Result<()> {
        let (expected_rows, expected_cols) = self.dims();
        let (actual_rows, actual_cols) = data.dims();
        if (expected_rows, expected_cols) != (actual_rows, actual_cols) {
            return Err(MjPureError::ShapeMismatch {
                op: "set_data",
                expected_rows,
                expected_cols,
                actual_rows,
                actual_cols,
            });
        }
        self.0.borrow_mut().data = data;
        Ok(())
    }

    /// Replace the accumulated gradient.
    pub fn set_grad(&self, grad: Matrix) -> Result<()> {
        let (param_rows, param_cols) = self.dims();
        let (grad_rows, grad_cols) = grad.dims();
        if (param_rows, param_cols) != (grad_rows, grad_cols) {
            return Err(MjPureError::GradientShapeMismatch {
                param_rows,
                param_cols,
                grad_rows,
                grad_cols,
            });
        }
        self.0.borrow_mut().grad = Some(grad);
        Ok(())
    }

    /// Clear the accumulated gradient of this value.
    pub fn zero_grad(&self) {
        self.0.borrow_mut().grad = None;
    }

    /// Read a scalar value.
    pub fn item(&self) -> Result<f32> {
        let node = self.0.borrow();
        let (rows, cols) = node.data.dims();
        if (rows, cols) != (1, 1) {
            return Err(MjPureError::ExpectedScalar { rows, cols });
        }
        Ok(node.data.data()[0])
    }

    fn from_op(
        data: Matrix,
        parents: Vec<Var>,
        backward: impl Fn(&Matrix) -> Result<Vec<Matrix>> + 'static,
    ) -> Self {
        let requires_grad = parents.iter().any(Var::requires_grad);
        let (parents, backward) = if requires_grad {
            (parents, Some(Rc::new(backward) as BackwardFn))
        } else {
            (Vec::new(), None)
        };

        Self(Rc::new(RefCell::new(Node {
            data,
            grad: None,
            requires_grad,
            parents,
            backward,
        })))
    }

    /// Element-wise addition.
    pub fn add(&self, other: &Var) -> Result<Var> {
        let lhs = self.data();
        let rhs = other.data();
        let output = lhs.add(&rhs)?;
        Ok(Self::from_op(
            output,
            vec![self.clone(), other.clone()],
            |up| Ok(vec![up.clone(), up.clone()]),
        ))
    }

    /// Element-wise subtraction (`self - other`).
    pub fn sub(&self, other: &Var) -> Result<Var> {
        let lhs = self.data();
        let rhs = other.data();
        let output = lhs.sub(&rhs)?;
        Ok(Self::from_op(
            output,
            vec![self.clone(), other.clone()],
            |up| Ok(vec![up.clone(), up.scale(-1.0)]),
        ))
    }

    /// Element-wise (Hadamard) multiplication.
    pub fn mul(&self, other: &Var) -> Result<Var> {
        let lhs = self.data();
        let rhs = other.data();
        let output = lhs.hadamard(&rhs)?;
        Ok(Self::from_op(
            output,
            vec![self.clone(), other.clone()],
            move |up| Ok(vec![up.hadamard(&rhs)?, up.hadamard(&lhs)?]),
        ))
    }

    /// Matrix multiplication.
    pub fn matmul(&self, other: &Var) -> Result<Var> {
        let lhs = self.data();
        let rhs = other.data();
        let output = lhs.matmul(&rhs)?;
        Ok(Self::from_op(
            output,
            vec![self.clone(), other.clone()],
            move |up| {
                Ok(vec![
                    up.matmul(&rhs.transpose())?,
                    lhs.transpose().matmul(up)?,
                ])
            },
        ))
    }

    /// Matrix transpose.
    pub fn transpose(&self) -> Var {
        let output = self.data().transpose();
        Self::from_op(output, vec![self.clone()], |up| Ok(vec![up.transpose()]))
    }

    /// Multiply every element by a scalar.
    pub fn scale(&self, factor: f32) -> Var {
        let output = self.data().scale(factor);
        Self::from_op(output, vec![self.clone()], move |up| {
            Ok(vec![up.scale(factor)])
        })
    }

    /// Element-wise ReLU.
    pub fn relu(&self) -> Var {
        let input = self.data();
        let (rows, cols) = input.dims();
        let mask = Matrix::from_vec(
            rows,
            cols,
            input
                .data()
                .iter()
                .map(|value| if *value > 0.0 { 1.0 } else { 0.0 })
                .collect(),
        )
        .expect("relu mask preserves a valid matrix shape");
        let output = nn::relu(&input);
        Self::from_op(output, vec![self.clone()], move |up| {
            Ok(vec![up.hadamard(&mask)?])
        })
    }

    /// Element-wise GELU (tanh approximation).
    pub fn gelu(&self) -> Var {
        let input = self.data();
        let grad = nn::gelu_grad(&input);
        let output = nn::gelu(&input);
        Self::from_op(output, vec![self.clone()], move |up| {
            Ok(vec![up.hadamard(&grad)?])
        })
    }

    /// Numerically stable softmax over each row.
    pub fn softmax_rows(&self) -> Result<Var> {
        let input = self.data();
        let output = nn::softmax_rows(&input)?;
        let softmax = output.clone();
        Ok(Self::from_op(output, vec![self.clone()], move |up| {
            softmax_backward(up, &softmax)
        }))
    }

    /// Numerically stable log-softmax over each row.
    pub fn log_softmax_rows(&self) -> Result<Var> {
        let input = self.data();
        let output = nn::log_softmax_rows(&input)?;
        let softmax = nn::softmax_rows(&input)?;
        Ok(Self::from_op(output, vec![self.clone()], move |up| {
            log_softmax_backward(up, &softmax)
        }))
    }

    /// Layer normalization over the last axis.
    pub fn layer_norm(&self, gamma: &Var, beta: &Var, eps: f32) -> Result<Var> {
        let input = self.data();
        let gamma_data = gamma.data();
        let beta_data = beta.data();
        let output = nn::layer_norm_rows(&input, &gamma_data, &beta_data, eps)?;

        Ok(Self::from_op(
            output,
            vec![self.clone(), gamma.clone(), beta.clone()],
            move |up| layer_norm_backward(&input, &gamma_data, up, eps),
        ))
    }

    /// Mean cross-entropy between logits and integer class targets.
    pub fn cross_entropy_with_logits(&self, targets: &[usize]) -> Result<Var> {
        let logits = self.data();
        let loss = nn::cross_entropy_with_logits(&logits, targets)?;
        let output = Matrix::from_vec(1, 1, vec![loss])?;
        let softmax = nn::softmax_rows(&logits)?;
        let targets = targets.to_vec();
        let (rows, cols) = logits.dims();

        Ok(Self::from_op(output, vec![self.clone()], move |up| {
            let upstream = up.scalar()?;
            let mut data = vec![0.0_f32; rows * cols];
            for row in 0..rows {
                for col in 0..cols {
                    let mut value = softmax.data()[row * cols + col];
                    if col == targets[row] {
                        value -= 1.0;
                    }
                    data[row * cols + col] = value * upstream / rows as f32;
                }
            }
            Ok(vec![Matrix::from_vec(rows, cols, data)?])
        }))
    }

    /// Sum of every element, as a `1x1` tensor.
    pub fn sum(&self) -> Var {
        let input = self.data();
        let output = Matrix::from_vec(1, 1, vec![input.sum()])
            .expect("a 1x1 scalar is always a valid matrix");
        let (rows, cols) = input.dims();
        Self::from_op(output, vec![self.clone()], move |up| {
            let upstream = up.scalar()?;
            Ok(vec![Matrix::from_vec(
                rows,
                cols,
                vec![upstream; rows * cols],
            )?])
        })
    }

    /// Mean of every element, as a `1x1` tensor.
    pub fn mean(&self) -> Var {
        let input = self.data();
        let (rows, cols) = input.dims();
        let count = (rows * cols) as f32;
        let output = Matrix::from_vec(1, 1, vec![input.mean()])
            .expect("a 1x1 scalar is always a valid matrix");
        Self::from_op(output, vec![self.clone()], move |up| {
            let upstream = up.scalar()? / count;
            Ok(vec![Matrix::from_vec(
                rows,
                cols,
                vec![upstream; rows * cols],
            )?])
        })
    }

    /// Run reverse-mode differentiation from this scalar value.
    ///
    /// Gradients are accumulated: call [`Var::zero_grad`] on leaves before a
    /// fresh pass when accumulation is not desired.
    pub fn backward(&self) -> Result<()> {
        if !self.requires_grad() {
            return Ok(());
        }

        let (rows, cols) = self.dims();
        if (rows, cols) != (1, 1) {
            return Err(MjPureError::ExpectedScalar { rows, cols });
        }

        let mut visited = HashSet::new();
        let mut order = Vec::new();
        collect_postorder(self, &mut visited, &mut order);

        let mut grads: HashMap<usize, Matrix> = HashMap::new();
        grads.insert(self.id(), Matrix::from_vec(1, 1, vec![1.0])?);

        for var in order.iter().rev() {
            let key = var.id();
            let Some(upstream) = grads.get(&key).cloned() else {
                continue;
            };
            let (parents, backward) = {
                let node = var.0.borrow();
                (node.parents.clone(), node.backward.clone())
            };
            let Some(backward) = backward else {
                continue;
            };

            let parent_grads = backward(&upstream)?;
            if parent_grads.len() != parents.len() {
                return Err(MjPureError::BackwardArity {
                    expected: parents.len(),
                    actual: parent_grads.len(),
                });
            }

            for (parent, grad) in parents.into_iter().zip(parent_grads) {
                if !parent.requires_grad() {
                    continue;
                }
                match grads.entry(parent.id()) {
                    Entry::Occupied(mut entry) => {
                        let sum = entry.get().add(&grad)?;
                        entry.insert(sum);
                    }
                    Entry::Vacant(entry) => {
                        entry.insert(grad);
                    }
                }
            }
        }

        for var in &order {
            if let Some(grad) = grads.remove(&var.id()) {
                if var.requires_grad() {
                    accumulate_into_node(var, grad)?;
                }
            }
        }

        Ok(())
    }
}

fn collect_postorder(var: &Var, visited: &mut HashSet<usize>, order: &mut Vec<Var>) {
    if !visited.insert(var.id()) {
        return;
    }
    let parents = var.0.borrow().parents.clone();
    for parent in &parents {
        collect_postorder(parent, visited, order);
    }
    order.push(var.clone());
}

fn accumulate_into_node(var: &Var, grad: Matrix) -> Result<()> {
    let (param_rows, param_cols) = var.dims();
    let (grad_rows, grad_cols) = grad.dims();
    if (param_rows, param_cols) != (grad_rows, grad_cols) {
        return Err(MjPureError::GradientShapeMismatch {
            param_rows,
            param_cols,
            grad_rows,
            grad_cols,
        });
    }

    let mut node = var.0.borrow_mut();
    match &mut node.grad {
        Some(existing) => *existing = existing.add(&grad)?,
        None => node.grad = Some(grad),
    }
    Ok(())
}

fn softmax_backward(upstream: &Matrix, softmax: &Matrix) -> Result<Vec<Matrix>> {
    let (rows, cols) = softmax.dims();
    if upstream.dims() != (rows, cols) {
        let (actual_rows, actual_cols) = upstream.dims();
        return Err(MjPureError::ShapeMismatch {
            op: "softmax_backward",
            expected_rows: rows,
            expected_cols: cols,
            actual_rows,
            actual_cols,
        });
    }

    let mut data = vec![0.0_f32; rows * cols];
    for row in 0..rows {
        let probs = softmax.row(row)?;
        let upstream_row = upstream.row(row)?;
        let dot: f32 = probs
            .iter()
            .zip(upstream_row)
            .map(|(prob, up)| prob * up)
            .sum();
        for col in 0..cols {
            data[row * cols + col] = probs[col] * (upstream_row[col] - dot);
        }
    }
    Ok(vec![Matrix::from_vec(rows, cols, data)?])
}

fn log_softmax_backward(upstream: &Matrix, softmax: &Matrix) -> Result<Vec<Matrix>> {
    let (rows, cols) = softmax.dims();
    if upstream.dims() != (rows, cols) {
        let (actual_rows, actual_cols) = upstream.dims();
        return Err(MjPureError::ShapeMismatch {
            op: "log_softmax_backward",
            expected_rows: rows,
            expected_cols: cols,
            actual_rows,
            actual_cols,
        });
    }

    let mut data = vec![0.0_f32; rows * cols];
    for row in 0..rows {
        let probs = softmax.row(row)?;
        let upstream_row = upstream.row(row)?;
        let sum: f32 = upstream_row.iter().copied().sum();
        for col in 0..cols {
            data[row * cols + col] = upstream_row[col] - probs[col] * sum;
        }
    }
    Ok(vec![Matrix::from_vec(rows, cols, data)?])
}

fn layer_norm_backward(
    input: &Matrix,
    gamma: &Matrix,
    upstream: &Matrix,
    eps: f32,
) -> Result<Vec<Matrix>> {
    let (rows, cols) = input.dims();
    if upstream.dims() != (rows, cols) {
        let (actual_rows, actual_cols) = upstream.dims();
        return Err(MjPureError::ShapeMismatch {
            op: "layer_norm_backward",
            expected_rows: rows,
            expected_cols: cols,
            actual_rows,
            actual_cols,
        });
    }

    let mut dx = vec![0.0_f32; rows * cols];
    let mut dgamma = vec![0.0_f32; cols];
    let mut dbeta = vec![0.0_f32; cols];

    for row in 0..rows {
        let values = input.row(row)?;
        let upstream_row = upstream.row(row)?;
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

        let mut dxhat = Vec::with_capacity(cols);
        let mut sum_dxhat = 0.0_f32;
        let mut sum_dxhat_xhat = 0.0_f32;
        for col in 0..cols {
            let xhat = (values[col] - mean) * inv_std;
            let grad = upstream_row[col] * gamma.data()[col];
            dgamma[col] += upstream_row[col] * xhat;
            dbeta[col] += upstream_row[col];
            sum_dxhat += grad;
            sum_dxhat_xhat += grad * xhat;
            dxhat.push((xhat, grad));
        }

        for (col, (xhat, grad)) in dxhat.into_iter().enumerate() {
            dx[row * cols + col] =
                inv_std / cols as f32 * (cols as f32 * grad - sum_dxhat - xhat * sum_dxhat_xhat);
        }
    }

    Ok(vec![
        Matrix::from_vec(rows, cols, dx)?,
        Matrix::from_vec(1, cols, dgamma)?,
        Matrix::from_vec(1, cols, dbeta)?,
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gradcheck::check_gradients;

    fn leaf(rows: &[&[f32]]) -> Var {
        Var::leaf(Matrix::from_rows(rows).unwrap(), true)
    }

    fn constant(rows: &[&[f32]]) -> Var {
        Var::constant(Matrix::from_rows(rows).unwrap())
    }

    fn assert_gradcheck<F>(params: &[Var], loss_fn: F, tolerance: f32)
    where
        F: Fn() -> Result<Var>,
    {
        let report = check_gradients(params, loss_fn, 1e-2, tolerance)
            .expect("analytic and finite-difference gradients should agree");
        assert!(report.elements > 0);
        assert!(report.max_abs_error <= tolerance || report.max_rel_error <= tolerance);
    }

    #[test]
    fn add_sub_mul_gradients_agree_with_finite_differences() {
        let a = leaf(&[&[1.0, 2.0], &[3.0, 4.0]]);
        let b = leaf(&[&[0.5, -1.0], &[2.0, 0.25]]);

        assert_gradcheck(
            &[a.clone(), b.clone()],
            || Ok(a.add(&b)?.sub(&a.mul(&b)?)?.sum()),
            5e-3,
        );
    }

    #[test]
    fn matmul_and_transpose_gradients_agree_with_finite_differences() {
        let a = leaf(&[&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]]);
        let b = leaf(&[&[0.5, -1.0], &[1.5, 0.0], &[-0.5, 2.0]]);
        let weights = constant(&[&[1.0, -1.0], &[0.5, 2.0]]);

        assert_gradcheck(
            &[a.clone(), b.clone()],
            || Ok(a.matmul(&b)?.transpose().mul(&weights)?.sum()),
            1e-2,
        );
    }

    #[test]
    fn relu_and_gelu_gradients_agree_with_finite_differences() {
        let x = leaf(&[&[-2.0, -0.5, 0.5, 2.0]]);
        assert_gradcheck(
            std::slice::from_ref(&x),
            || Ok(x.relu().add(&x.gelu())?.sum()),
            5e-3,
        );
    }

    #[test]
    fn softmax_and_log_softmax_gradients_agree_with_finite_differences() {
        let x = leaf(&[&[0.5, -1.0, 2.0], &[1.0, 0.0, -0.5]]);
        let weights_a = constant(&[&[1.0, -2.0, 0.5], &[0.3, 0.7, -1.0]]);
        let weights_b = constant(&[&[-0.5, 1.0, 0.2], &[2.0, -1.0, 0.4]]);

        assert_gradcheck(
            std::slice::from_ref(&x),
            || {
                let softmax = x.softmax_rows()?.mul(&weights_a)?.sum();
                let log_softmax = x.log_softmax_rows()?.mul(&weights_b)?.sum();
                softmax.add(&log_softmax)
            },
            1e-2,
        );
    }

    #[test]
    fn layer_norm_gradients_agree_with_finite_differences() {
        let x = leaf(&[&[0.1, 1.0, -0.5], &[2.0, -1.0, 0.3]]);
        let gamma = leaf(&[&[1.0, 0.5, -1.0]]);
        let beta = leaf(&[&[0.0, 0.2, -0.3]]);
        let weights = constant(&[&[1.0, -0.5, 2.0], &[0.3, 1.0, -1.0]]);

        assert_gradcheck(
            &[x.clone(), gamma.clone(), beta.clone()],
            || Ok(x.layer_norm(&gamma, &beta, 1e-5)?.mul(&weights)?.sum()),
            2e-2,
        );
    }

    #[test]
    fn cross_entropy_gradients_agree_with_finite_differences() {
        let logits = leaf(&[&[0.2, -1.0, 0.5], &[1.0, 0.0, -0.5]]);
        assert_gradcheck(
            std::slice::from_ref(&logits),
            || logits.cross_entropy_with_logits(&[0, 2]),
            5e-3,
        );
    }

    #[test]
    fn sum_and_mean_broadcast_gradients() {
        let x = leaf(&[&[1.0, 2.0], &[3.0, 4.0]]);

        x.sum().backward().unwrap();
        assert_eq!(x.grad().unwrap().data(), &[1.0, 1.0, 1.0, 1.0]);

        x.zero_grad();
        x.mean().backward().unwrap();
        for value in x.grad().unwrap().data() {
            assert!((value - 0.25).abs() < 1e-6);
        }
    }

    #[test]
    fn backward_accumulates_until_zero_grad_is_called() {
        let x = leaf(&[&[3.0]]);
        let loss = x.mul(&x).unwrap();

        loss.backward().unwrap();
        assert!((x.grad().unwrap().data()[0] - 6.0).abs() < 1e-5);

        loss.backward().unwrap();
        assert!((x.grad().unwrap().data()[0] - 12.0).abs() < 1e-5);

        x.zero_grad();
        assert!(x.grad().is_none());
    }

    #[test]
    fn backward_rejects_non_scalar_values() {
        let x = leaf(&[&[1.0, 2.0]]);
        assert!(matches!(
            x.backward(),
            Err(MjPureError::ExpectedScalar { rows: 1, cols: 2 })
        ));
    }

    #[test]
    fn constants_do_not_receive_gradients() {
        let x = leaf(&[&[2.0]]);
        let c = constant(&[&[3.0]]);
        let loss = x.mul(&c).unwrap();
        loss.backward().unwrap();

        assert!((x.grad().unwrap().data()[0] - 3.0).abs() < 1e-6);
        assert!(c.grad().is_none());
    }

    #[test]
    fn set_data_and_set_grad_validate_shapes() {
        let x = leaf(&[&[1.0, 2.0]]);
        assert!(x.set_data(Matrix::from_rows(&[&[1.0]]).unwrap()).is_err());
        assert!(x
            .set_grad(Matrix::from_rows(&[&[1.0], &[2.0]]).unwrap())
            .is_err());
        x.set_data(Matrix::from_rows(&[&[3.0, 4.0]]).unwrap())
            .unwrap();
        assert_eq!(x.data().data(), &[3.0, 4.0]);
    }
}
