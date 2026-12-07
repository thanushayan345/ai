use crate::error::{MjBurnError, Result};
use crate::model::Mlp;
use burn::grad_clipping::GradientClippingConfig;
use burn::nn::loss::CrossEntropyLossConfig;
use burn::optim::{AdamConfig, GradientsParams, ModuleOptimizer};
use burn::prelude::*;
use std::path::{Path, PathBuf};
use tracing::{debug, info};

pub trait Classifier: Module {
    fn logits(&self, input: Tensor<2>) -> Result<Tensor<2>>;
}

impl Classifier for Mlp {
    fn logits(&self, input: Tensor<2>) -> Result<Tensor<2>> {
        self.forward(input)
    }
}

#[derive(Clone, Debug)]
pub struct Batch {
    pub inputs: Tensor<2>,
    pub targets: Tensor<1, Int>,
}

impl Batch {
    pub fn new(inputs: Tensor<2>, targets: Tensor<1, Int>) -> Result<Self> {
        let [batch, width] = inputs.dims();
        if batch == 0 {
            return Err(MjBurnError::EmptyBatch);
        }
        if width == 0 {
            return Err(MjBurnError::EmptyTensor {
                context: "batch input width",
            });
        }
        let [target_batch] = targets.dims();
        if target_batch != batch {
            return Err(MjBurnError::ShapeMismatch {
                context: "batch targets",
                expected: vec![batch],
                actual: vec![target_batch],
            });
        }
        Ok(Self { inputs, targets })
    }

    pub fn batch_size(&self) -> usize {
        self.inputs.dims()[0]
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct TrainerConfig {
    pub epochs: usize,
    pub learning_rate: f64,
    pub grad_clip_norm: Option<f64>,
}

impl TrainerConfig {
    pub fn new(epochs: usize, learning_rate: f64) -> Self {
        Self {
            epochs,
            learning_rate,
            grad_clip_norm: None,
        }
    }

    pub fn with_grad_clip_norm(mut self, max_norm: f64) -> Self {
        self.grad_clip_norm = Some(max_norm);
        self
    }

    fn validate(&self) -> Result<()> {
        if self.epochs == 0 {
            return Err(MjBurnError::InvalidConfig(
                "training epochs must be greater than zero".into(),
            ));
        }
        if !self.learning_rate.is_finite() || self.learning_rate <= 0.0 {
            return Err(MjBurnError::InvalidConfig(
                "learning rate must be finite and greater than zero".into(),
            ));
        }
        if let Some(max_norm) = self.grad_clip_norm {
            if !max_norm.is_finite() || max_norm <= 0.0 {
                return Err(MjBurnError::InvalidConfig(
                    "gradient clipping norm must be finite and greater than zero".into(),
                ));
            }
        }
        Ok(())
    }
}

#[derive(Clone, Debug)]
pub struct TrainingReport {
    pub initial_loss: f64,
    pub final_loss: f64,
    pub epoch_losses: Vec<f64>,
    pub steps: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CheckpointInfo {
    pub model_bytes: u64,
    pub optimizer_bytes: u64,
}

pub struct Trainer<M: Classifier> {
    model: M,
    optimizer: ModuleOptimizer,
    config: TrainerConfig,
    steps: usize,
}

impl<M: Classifier> Trainer<M> {
    pub fn new(model: M, config: TrainerConfig) -> Result<Self> {
        config.validate()?;
        let devices = model.devices();
        if devices.is_empty() || devices.iter().any(|device| !device.is_autodiff()) {
            return Err(MjBurnError::InvalidConfig(
                "model parameters must be initialized on an autodiff device".into(),
            ));
        }

        let mut adam = AdamConfig::new();
        if let Some(max_norm) = config.grad_clip_norm {
            adam = adam.with_grad_clipping(Some(GradientClippingConfig::Norm(max_norm as f32)));
        }

        Ok(Self {
            model,
            optimizer: adam.init(),
            config,
            steps: 0,
        })
    }

    pub fn config(&self) -> TrainerConfig {
        self.config
    }

    pub fn steps(&self) -> usize {
        self.steps
    }

    pub fn model(&self) -> &M {
        &self.model
    }

    pub fn into_model(self) -> M {
        self.model
    }

    pub fn predict(&self, inputs: Tensor<2>) -> Result<Tensor<2>> {
        self.model.clone().valid().logits(inputs)
    }

    pub fn evaluate_loss(&self, batches: &[Batch]) -> Result<f64> {
        if batches.is_empty() {
            return Err(MjBurnError::EmptyDataset);
        }

        let model = self.model.clone().valid();
        let device = batches[0].inputs.device();
        let criterion = CrossEntropyLossConfig::new().init(&device);
        let mut weighted_loss = 0.0;
        let mut samples = 0;
        for batch in batches {
            let batch_size = batch.batch_size();
            let logits = model.logits(batch.inputs.clone())?;
            let loss = criterion.forward(logits, batch.targets.clone());
            weighted_loss += loss.into_scalar::<f32>() as f64 * batch_size as f64;
            samples += batch_size;
        }
        Ok(weighted_loss / samples as f64)
    }

    pub fn fit(&mut self, batches: &[Batch]) -> Result<TrainingReport> {
        if batches.is_empty() {
            return Err(MjBurnError::EmptyDataset);
        }

        let initial_loss = self.evaluate_loss(batches)?;
        let mut epoch_losses = Vec::with_capacity(self.config.epochs);
        let mut steps = 0;

        for epoch in 0..self.config.epochs {
            let mut weighted_loss = 0.0;
            let mut samples = 0;
            for batch in batches {
                let (loss, batch_size) = self.train_batch(batch)?;
                weighted_loss += loss * batch_size as f64;
                samples += batch_size;
                steps += 1;
            }
            let epoch_loss = weighted_loss / samples as f64;
            debug!(
                epoch = epoch + 1,
                epoch_loss, "burn training epoch complete"
            );
            epoch_losses.push(epoch_loss);
        }

        let final_loss = self.evaluate_loss(batches)?;
        info!(
            epochs = self.config.epochs,
            steps, initial_loss, final_loss, "burn training run complete"
        );

        Ok(TrainingReport {
            initial_loss,
            final_loss,
            epoch_losses,
            steps,
        })
    }

    fn train_batch(&mut self, batch: &Batch) -> Result<(f64, usize)> {
        let device = batch.inputs.device();
        let criterion = CrossEntropyLossConfig::new().init(&device);
        let model = self.model.clone();
        let logits = model.logits(batch.inputs.clone())?;
        let loss = criterion.forward(logits, batch.targets.clone());
        let loss_value = loss.clone().into_scalar::<f32>() as f64;

        let grads = GradientsParams::from_grads(loss.backward(), &model);
        self.model = self.optimizer.step(self.config.learning_rate, model, grads);
        self.steps += 1;
        Ok((loss_value, batch.batch_size()))
    }

    pub fn save_checkpoint(
        &self,
        model_path: impl AsRef<Path>,
        optimizer_path: impl AsRef<Path>,
    ) -> Result<CheckpointInfo> {
        save_model(&self.model, model_path.as_ref())?;
        self.optimizer
            .save(optimizer_path.as_ref())
            .map_err(|err| checkpoint_error("save optimizer", optimizer_path.as_ref(), err))?;

        Ok(CheckpointInfo {
            model_bytes: file_size(model_path.as_ref())?,
            optimizer_bytes: file_size(optimizer_path.as_ref())?,
        })
    }

    pub fn load_checkpoint(
        mut self,
        model_path: impl AsRef<Path>,
        optimizer_path: impl AsRef<Path>,
    ) -> Result<Self> {
        self.model = load_model(self.model, model_path.as_ref())?;
        self.optimizer = self
            .optimizer
            .clone()
            .load(optimizer_path.as_ref())
            .map_err(|err| checkpoint_error("load optimizer", optimizer_path.as_ref(), err))?;
        Ok(self)
    }
}

pub fn save_model<M: Module>(model: &M, path: impl AsRef<Path>) -> Result<()> {
    let path = path.as_ref();
    create_parent_dir(path)?;
    model
        .clone()
        .save_file(path)
        .map_err(|err| checkpoint_error("save model", path, err))
}

pub fn load_model<M: Module>(model: M, path: impl AsRef<Path>) -> Result<M> {
    let path = path.as_ref();
    model
        .try_load_file(path)
        .map_err(|err| checkpoint_error("load model", path, err))
}

fn create_parent_dir(path: &Path) -> Result<()> {
    let Some(parent) = path.parent() else {
        return Ok(());
    };
    if parent.as_os_str().is_empty() {
        return Ok(());
    }
    std::fs::create_dir_all(parent).map_err(|err| MjBurnError::Checkpoint {
        operation: "create parent directory",
        path: parent.to_path_buf(),
        message: err.to_string(),
    })
}

fn file_size(path: &Path) -> Result<u64> {
    std::fs::metadata(path)
        .map(|metadata| metadata.len())
        .map_err(|err| MjBurnError::Checkpoint {
            operation: "read file size",
            path: path.to_path_buf(),
            message: err.to_string(),
        })
}

fn checkpoint_error(
    operation: &'static str,
    path: &Path,
    err: impl std::fmt::Display,
) -> MjBurnError {
    MjBurnError::Checkpoint {
        operation,
        path: PathBuf::from(path),
        message: err.to_string(),
    }
}
