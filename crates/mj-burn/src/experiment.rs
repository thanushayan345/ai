use crate::error::{MjBurnError, Result};
use crate::training::Batch;
use burn::prelude::*;

pub const SYNTHETIC_FEATURES: usize = 4;
pub const SYNTHETIC_CLASSES: usize = 3;

pub fn synthetic_classification_batches(
    device: &Device,
    samples_per_class: usize,
    batch_size: usize,
) -> Result<Vec<Batch>> {
    if samples_per_class == 0 || batch_size == 0 {
        return Err(MjBurnError::InvalidConfig(
            "samples per class and batch size must be greater than zero".into(),
        ));
    }

    let mut rows = Vec::with_capacity(samples_per_class * SYNTHETIC_CLASSES);
    let mut labels = Vec::with_capacity(samples_per_class * SYNTHETIC_CLASSES);
    for sample in 0..samples_per_class {
        for class in 0..SYNTHETIC_CLASSES {
            let mut row = vec![0.0f32; SYNTHETIC_FEATURES];
            row[class] = 1.0 + sample as f32 * 0.01;
            row[SYNTHETIC_FEATURES - 1] = sample as f32 / samples_per_class as f32 - 0.5;
            rows.push(row);
            labels.push(class as i32);
        }
    }

    let mut batches = Vec::new();
    for (row_chunk, label_chunk) in rows.chunks(batch_size).zip(labels.chunks(batch_size)) {
        let batch = row_chunk.len();
        let inputs = Tensor::<2>::from_data(
            TensorData::new(
                row_chunk.iter().flatten().copied().collect::<Vec<_>>(),
                [batch, SYNTHETIC_FEATURES],
            ),
            device,
        );
        let targets =
            Tensor::<1, Int>::from_data(TensorData::new(label_chunk.to_vec(), [batch]), device);
        batches.push(Batch::new(inputs, targets)?);
    }
    Ok(batches)
}
