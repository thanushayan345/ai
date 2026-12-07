//! A small, row-major matrix type used by the hand-written operations.

use crate::error::{MjPureError, Result};

/// Dense row-major matrix of `f32` values.
#[derive(Clone, Debug, PartialEq)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f32>,
}

impl Matrix {
    /// Build a matrix from owned row-major data.
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f32>) -> Result<Self> {
        if rows == 0 || cols == 0 {
            return Err(MjPureError::EmptyMatrix);
        }

        let expected = rows * cols;
        if data.len() != expected {
            return Err(MjPureError::InconsistentData {
                rows,
                cols,
                expected,
                actual: data.len(),
            });
        }

        Ok(Self { rows, cols, data })
    }

    /// Build a matrix from a slice of rows. Every row must have the same width.
    pub fn from_rows(rows: &[&[f32]]) -> Result<Self> {
        let first = rows.first().ok_or(MjPureError::EmptyMatrix)?;
        if first.is_empty() {
            return Err(MjPureError::EmptyMatrix);
        }

        let width = first.len();
        let mut data = Vec::with_capacity(rows.len() * width);
        for row in rows {
            if row.len() != width {
                return Err(MjPureError::InconsistentData {
                    rows: rows.len(),
                    cols: width,
                    expected: width,
                    actual: row.len(),
                });
            }
            data.extend_from_slice(row);
        }

        Self::from_vec(rows.len(), width, data)
    }

    /// Create a zero-filled matrix.
    pub fn zeros(rows: usize, cols: usize) -> Result<Self> {
        if rows == 0 || cols == 0 {
            return Err(MjPureError::EmptyMatrix);
        }
        Ok(Self {
            rows,
            cols,
            data: vec![0.0; rows * cols],
        })
    }

    /// Number of rows and columns.
    pub fn dims(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    /// Row-major backing data.
    pub fn data(&self) -> &[f32] {
        &self.data
    }

    /// Read one value, returning `None` when the index is out of bounds.
    pub fn get(&self, row: usize, col: usize) -> Option<f32> {
        if row < self.rows && col < self.cols {
            Some(self.data[row * self.cols + col])
        } else {
            None
        }
    }

    /// Read one value with an explicit error.
    pub fn try_get(&self, row: usize, col: usize) -> Result<f32> {
        self.get(row, col).ok_or(MjPureError::IndexOutOfBounds {
            row,
            col,
            rows: self.rows,
            cols: self.cols,
        })
    }

    /// Return one row as a slice.
    pub fn row(&self, row: usize) -> Result<&[f32]> {
        if row >= self.rows {
            return Err(MjPureError::IndexOutOfBounds {
                row,
                col: 0,
                rows: self.rows,
                cols: self.cols,
            });
        }
        let start = row * self.cols;
        Ok(&self.data[start..start + self.cols])
    }

    /// Matrix multiplication (`self` x `rhs`).
    pub fn matmul(&self, rhs: &Self) -> Result<Self> {
        if self.cols != rhs.rows {
            return Err(MjPureError::MatmulShapeMismatch {
                lhs_rows: self.rows,
                lhs_cols: self.cols,
                rhs_rows: rhs.rows,
                rhs_cols: rhs.cols,
            });
        }

        let mut data = vec![0.0_f32; self.rows * rhs.cols];
        for row in 0..self.rows {
            for inner in 0..self.cols {
                let lhs = self.data[row * self.cols + inner];
                for col in 0..rhs.cols {
                    data[row * rhs.cols + col] += lhs * rhs.data[inner * rhs.cols + col];
                }
            }
        }

        Ok(Self {
            rows: self.rows,
            cols: rhs.cols,
            data,
        })
    }

    /// Element-wise addition with another matrix of equal shape.
    pub fn add(&self, rhs: &Self) -> Result<Self> {
        self.binary_elementwise(rhs, "add", |lhs, rhs| lhs + rhs)
    }

    /// Element-wise subtraction with another matrix of equal shape.
    pub fn sub(&self, rhs: &Self) -> Result<Self> {
        self.binary_elementwise(rhs, "sub", |lhs, rhs| lhs - rhs)
    }

    /// Element-wise (Hadamard) multiplication with another matrix of equal shape.
    pub fn hadamard(&self, rhs: &Self) -> Result<Self> {
        self.binary_elementwise(rhs, "hadamard", |lhs, rhs| lhs * rhs)
    }

    fn binary_elementwise(
        &self,
        rhs: &Self,
        op: &'static str,
        apply: impl Fn(f32, f32) -> f32,
    ) -> Result<Self> {
        if self.rows != rhs.rows || self.cols != rhs.cols {
            return Err(MjPureError::BinaryShapeMismatch {
                op,
                lhs_rows: self.rows,
                lhs_cols: self.cols,
                rhs_rows: rhs.rows,
                rhs_cols: rhs.cols,
            });
        }

        let data = self
            .data
            .iter()
            .zip(rhs.data.iter())
            .map(|(lhs, rhs)| apply(*lhs, *rhs))
            .collect();
        Self::from_vec(self.rows, self.cols, data)
    }

    /// Matrix transpose.
    pub fn transpose(&self) -> Self {
        let mut data = vec![0.0_f32; self.rows * self.cols];
        for row in 0..self.rows {
            for col in 0..self.cols {
                data[col * self.rows + row] = self.data[row * self.cols + col];
            }
        }
        Self {
            rows: self.cols,
            cols: self.rows,
            data,
        }
    }

    /// Multiply every element by a scalar.
    pub fn scale(&self, factor: f32) -> Self {
        Self {
            rows: self.rows,
            cols: self.cols,
            data: self.data.iter().map(|value| value * factor).collect(),
        }
    }

    /// Read the value of a `1x1` matrix.
    pub fn scalar(&self) -> Result<f32> {
        let (rows, cols) = self.dims();
        if (rows, cols) != (1, 1) {
            return Err(MjPureError::ExpectedScalar { rows, cols });
        }
        Ok(self.data[0])
    }

    /// Sum of every element.
    pub fn sum(&self) -> f32 {
        self.data.iter().copied().sum()
    }

    /// Mean of every element.
    pub fn mean(&self) -> f32 {
        self.sum() / self.data.len() as f32
    }

    /// Replace one element, returning an error for out-of-bounds indices.
    pub fn set(&mut self, row: usize, col: usize, value: f32) -> Result<()> {
        if row >= self.rows || col >= self.cols {
            return Err(MjPureError::IndexOutOfBounds {
                row,
                col,
                rows: self.rows,
                cols: self.cols,
            });
        }
        self.data[row * self.cols + col] = value;
        Ok(())
    }

    /// Check every value for NaN or infinity.
    pub fn ensure_finite(&self) -> Result<()> {
        for row in 0..self.rows {
            for col in 0..self.cols {
                let value = self.data[row * self.cols + col];
                if !value.is_finite() {
                    return Err(MjPureError::NonFiniteValue { row, col, value });
                }
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_rows_rejects_ragged_input() {
        let err = Matrix::from_rows(&[&[1.0, 2.0], &[3.0]]).unwrap_err();
        assert!(matches!(err, MjPureError::InconsistentData { .. }));
    }

    #[test]
    fn matmul_matches_known_product() {
        let lhs = Matrix::from_rows(&[&[1.0, 2.0], &[3.0, 4.0]]).unwrap();
        let rhs = Matrix::from_rows(&[&[5.0, 6.0], &[7.0, 8.0]]).unwrap();
        let product = lhs.matmul(&rhs).unwrap();
        assert_eq!(product.data(), &[19.0, 22.0, 43.0, 50.0]);
        assert_eq!(product.dims(), (2, 2));
    }

    #[test]
    fn matmul_rejects_incompatible_shapes() {
        let lhs = Matrix::from_rows(&[&[1.0, 2.0]]).unwrap();
        let rhs = Matrix::from_rows(&[&[1.0, 2.0]]).unwrap();
        assert!(matches!(
            lhs.matmul(&rhs),
            Err(MjPureError::MatmulShapeMismatch { .. })
        ));
    }

    #[test]
    fn add_and_sub_are_elementwise() {
        let lhs = Matrix::from_rows(&[&[1.0, 2.0], &[3.0, 4.0]]).unwrap();
        let rhs = Matrix::from_rows(&[&[10.0, 20.0], &[30.0, 40.0]]).unwrap();
        assert_eq!(lhs.add(&rhs).unwrap().data(), &[11.0, 22.0, 33.0, 44.0]);
        assert_eq!(rhs.sub(&lhs).unwrap().data(), &[9.0, 18.0, 27.0, 36.0]);
    }

    #[test]
    fn hadamard_is_elementwise() {
        let lhs = Matrix::from_rows(&[&[1.0, 2.0], &[3.0, 4.0]]).unwrap();
        let rhs = Matrix::from_rows(&[&[2.0, 3.0], &[4.0, 5.0]]).unwrap();
        assert_eq!(lhs.hadamard(&rhs).unwrap().data(), &[2.0, 6.0, 12.0, 20.0]);
    }

    #[test]
    fn binary_ops_reject_shape_mismatch() {
        let lhs = Matrix::from_rows(&[&[1.0, 2.0]]).unwrap();
        let rhs = Matrix::from_rows(&[&[1.0], &[2.0]]).unwrap();
        assert!(matches!(
            lhs.add(&rhs),
            Err(MjPureError::BinaryShapeMismatch { op: "add", .. })
        ));
        assert!(matches!(
            lhs.sub(&rhs),
            Err(MjPureError::BinaryShapeMismatch { op: "sub", .. })
        ));
        assert!(matches!(
            lhs.hadamard(&rhs),
            Err(MjPureError::BinaryShapeMismatch { op: "hadamard", .. })
        ));
    }

    #[test]
    fn transpose_swaps_dimensions_and_layout() {
        let matrix = Matrix::from_rows(&[&[1.0, 2.0, 3.0], &[4.0, 5.0, 6.0]]).unwrap();
        let transposed = matrix.transpose();
        assert_eq!(transposed.dims(), (3, 2));
        assert_eq!(transposed.data(), &[1.0, 4.0, 2.0, 5.0, 3.0, 6.0]);

        let square = Matrix::from_rows(&[&[1.0, 2.0], &[3.0, 4.0]]).unwrap();
        assert_eq!(square.transpose().data(), &[1.0, 3.0, 2.0, 4.0]);
    }

    #[test]
    fn scale_sum_mean_and_set_work() {
        let mut matrix = Matrix::from_rows(&[&[1.0, 2.0], &[3.0, 4.0]]).unwrap();
        assert_eq!(matrix.scale(2.0).data(), &[2.0, 4.0, 6.0, 8.0]);
        assert_eq!(matrix.sum(), 10.0);
        assert_eq!(matrix.mean(), 2.5);

        matrix.set(1, 0, -3.0).unwrap();
        assert_eq!(matrix.get(1, 0), Some(-3.0));
        assert!(matches!(
            matrix.set(2, 0, 1.0),
            Err(MjPureError::IndexOutOfBounds { .. })
        ));
    }

    #[test]
    fn ensure_finite_rejects_nan() {
        let matrix = Matrix::from_vec(1, 1, vec![f32::NAN]).unwrap();
        assert!(matches!(
            matrix.ensure_finite(),
            Err(MjPureError::NonFiniteValue { .. })
        ));
    }
}
