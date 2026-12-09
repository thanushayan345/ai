use burn::prelude::Device;

use crate::cpu_device;

/// The compute backend to use for a model or tensor.
#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub enum BackendKind {
    #[default]
    Cpu,
    /// A CUDA device identified by its index among the runtime-visible GPUs.
    Cuda(usize),
}

/// A requested CUDA device could not be initialized.
#[derive(Debug, thiserror::Error)]
#[error("CUDA device {index} unavailable: {reason}")]
pub struct BackendUnavailable {
    index: usize,
    reason: String,
}

/// Selects the requested device. A failed CUDA request returns an error.
pub fn device_for_kind(kind: BackendKind) -> Result<Device, BackendUnavailable> {
    match kind {
        BackendKind::Cpu => Ok(cpu_device()),
        BackendKind::Cuda(index) => cuda_device(index),
    }
}

/// Selects a device with automatic differentiation enabled.
pub fn training_device_for_kind(kind: BackendKind) -> Result<Device, BackendUnavailable> {
    device_for_kind(kind).map(Device::autodiff)
}

#[cfg(not(feature = "cuda"))]
fn cuda_device(index: usize) -> Result<Device, BackendUnavailable> {
    Err(BackendUnavailable {
        index,
        reason: "rebuild mj-burn with --features cuda".into(),
    })
}

#[cfg(feature = "cuda")]
fn cuda_device(index: usize) -> Result<Device, BackendUnavailable> {
    use burn::tensor::DeviceType;

    let unavailable = |reason| BackendUnavailable { index, reason };
    // CubeCL can panic during driver loading or device initialization.
    let devices = std::panic::catch_unwind(|| Device::enumerate(DeviceType::Cuda))
        .map_err(|_| unavailable("CUDA driver or runtime initialization failed".into()))?;
    let device = devices.into_iter().nth(index).ok_or_else(|| {
        unavailable(
            "no visible CUDA GPU at this index; check the driver and CUDA_VISIBLE_DEVICES".into(),
        )
    })?;
    std::panic::catch_unwind(|| device.sync())
        .map_err(|_| unavailable("CUDA GPU initialization failed".into()))?
        .map_err(|error| unavailable(error.to_string()))?;
    Ok(device)
}
