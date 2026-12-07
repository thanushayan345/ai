//! Error types shared by the pure implementation.

use thiserror::Error;

/// Errors produced while building or running hand-written neural-network ops.
#[derive(Debug, Error, PartialEq)]
pub enum MjPureError {
    #[error("matrix must contain at least one row and one column")]
    EmptyMatrix,

    #[error(
        "matrix data length {actual} does not match shape {rows}x{cols} (expected {expected})"
    )]
    InconsistentData {
        rows: usize,
        cols: usize,
        expected: usize,
        actual: usize,
    },

    #[error(
        "cannot multiply matrices with shapes {lhs_rows}x{lhs_cols} and {rhs_rows}x{rhs_cols}"
    )]
    MatmulShapeMismatch {
        lhs_rows: usize,
        lhs_cols: usize,
        rhs_rows: usize,
        rhs_cols: usize,
    },

    #[error("dense layer expected input width {expected}, got {actual}")]
    InputWidthMismatch { expected: usize, actual: usize },

    #[error("dense weight shape {weight_rows}x{weight_cols} does not match bias length {bias}")]
    BiasLengthMismatch {
        weight_rows: usize,
        weight_cols: usize,
        bias: usize,
    },

    #[error("layer chaining mismatch: previous output width {previous}, next input width {next}")]
    LayerWidthMismatch { previous: usize, next: usize },

    #[error("matrix index ({row}, {col}) is outside shape {rows}x{cols}")]
    IndexOutOfBounds {
        row: usize,
        col: usize,
        rows: usize,
        cols: usize,
    },

    #[error("non-finite value ({value}) encountered at row {row}, column {col}")]
    NonFiniteValue { row: usize, col: usize, value: f32 },

    #[error(
        "{op} expected shape {expected_rows}x{expected_cols}, got {actual_rows}x{actual_cols}"
    )]
    ShapeMismatch {
        op: &'static str,
        expected_rows: usize,
        expected_cols: usize,
        actual_rows: usize,
        actual_cols: usize,
    },

    #[error(
        "operation {op} requires equal shapes, got {lhs_rows}x{lhs_cols} and {rhs_rows}x{rhs_cols}"
    )]
    BinaryShapeMismatch {
        op: &'static str,
        lhs_rows: usize,
        lhs_cols: usize,
        rhs_rows: usize,
        rhs_cols: usize,
    },

    #[error("expected a scalar 1x1 tensor, got {rows}x{cols}")]
    ExpectedScalar { rows: usize, cols: usize },

    #[error(
        "gradient has shape {grad_rows}x{grad_cols}, expected parameter shape {param_rows}x{param_cols}"
    )]
    GradientShapeMismatch {
        param_rows: usize,
        param_cols: usize,
        grad_rows: usize,
        grad_cols: usize,
    },

    #[error("backward function returned {actual} gradients for {expected} parents")]
    BackwardArity { expected: usize, actual: usize },

    #[error("target index {index} is outside the {classes} available classes")]
    InvalidTarget { index: usize, classes: usize },

    #[error("expected {rows} targets for {rows} logit rows, got {targets}")]
    TargetCountMismatch { rows: usize, targets: usize },

    #[error(
        "layer norm expected gamma and beta with shape 1x{cols}, got gamma {gamma_rows}x{gamma_cols} and beta {beta_rows}x{beta_cols}"
    )]
    LayerNormShape {
        cols: usize,
        gamma_rows: usize,
        gamma_cols: usize,
        beta_rows: usize,
        beta_cols: usize,
    },

    #[error("invalid hyperparameter {name}={value}")]
    InvalidHyperparameter { name: &'static str, value: f32 },

    #[error("no parameters were supplied")]
    EmptyParameters,

    #[error("missing analytic gradient for parameter {index}")]
    MissingGradient { index: usize },

    #[error(
        "gradient check failed: max absolute error {max_abs_error}, max relative error {max_rel_error}, tolerance {tolerance}"
    )]
    GradientCheckFailed {
        max_abs_error: f32,
        max_rel_error: f32,
        tolerance: f32,
    },

    #[error(
        "optimizer state shape {state_rows}x{state_cols} does not match parameter shape {param_rows}x{param_cols}"
    )]
    OptimizerStateShapeMismatch {
        param_rows: usize,
        param_cols: usize,
        state_rows: usize,
        state_cols: usize,
    },
}

/// Convenient result alias for this crate.
pub type Result<T> = std::result::Result<T, MjPureError>;
