//! Pure-Rust neural-network primitives for MiniJarvis.
//!
//! This crate deliberately has no dependency on Burn or any other deep-learning
//! framework. Every operation is written by hand so it can act as a reference
//! implementation on low-resource Android devices.
//!
//! Part 2 adds the mathematical building blocks, a reverse-mode autograd
//! engine, optimizers, and finite-difference gradient checking needed to train
//! a small Transformer from random initialization. The Transformer itself is
//! intentionally not implemented yet.

pub mod autograd;
pub mod error;
pub mod gradcheck;
pub mod matrix;
pub mod nn;
pub mod optim;

pub use autograd::Var;
pub use error::{MjPureError, Result};
pub use gradcheck::{check_gradients, GradientCheck};
pub use matrix::Matrix;
pub use nn::{
    cross_entropy_with_logits, gelu, gelu_grad, layer_norm_rows, log_softmax_rows, relu,
    softmax_rows, Dense, Mlp,
};
pub use optim::{clip_grad_global_norm, clip_grad_value, Adam, AdamW, Sgd};
