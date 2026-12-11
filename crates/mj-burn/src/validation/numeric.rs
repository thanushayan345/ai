use super::Result;
use serde::{Deserialize, Serialize};
#[derive(Clone, Serialize, Deserialize, Debug)]
pub struct Array {
    pub shape: Vec<usize>,
    pub values: Vec<f32>,
}
#[derive(Serialize, Debug)]
pub struct Difference {
    pub name: String,
    pub elements: usize,
    pub max_absolute: f64,
    pub mean_absolute: f64,
    pub rms: f64,
    pub max_relative: Option<f64>,
    pub outside: usize,
    pub outside_percent: f64,
    pub reference_nan: usize,
    pub candidate_nan: usize,
    pub reference_infinity: usize,
    pub candidate_infinity: usize,
    pub passed: bool,
}
pub fn compare(name: &str, a: &Array, b: &Array, atol: f64, rtol: f64) -> Result<Difference> {
    if !atol.is_finite() || !rtol.is_finite() || atol < 0. || rtol < 0. {
        return Err("invalid tolerances".into());
    }
    let count = a
        .shape
        .iter()
        .try_fold(1usize, |n, d| n.checked_mul(*d))
        .ok_or("shape overflow")?;
    if a.shape != b.shape || count == 0 || count != a.values.len() || count != b.values.len() {
        return Err(format!("{name}: incompatible shapes or lengths").into());
    }
    let mut d = Difference {
        name: name.into(),
        elements: count,
        max_absolute: 0.,
        mean_absolute: 0.,
        rms: 0.,
        max_relative: None,
        outside: 0,
        outside_percent: 0.,
        reference_nan: 0,
        candidate_nan: 0,
        reference_infinity: 0,
        candidate_infinity: 0,
        passed: false,
    };
    let mut finite = 0;
    for (&a, &b) in a.values.iter().zip(&b.values) {
        d.reference_nan += usize::from(a.is_nan());
        d.candidate_nan += usize::from(b.is_nan());
        d.reference_infinity += usize::from(a.is_infinite());
        d.candidate_infinity += usize::from(b.is_infinite());
        if !a.is_finite() || !b.is_finite() {
            d.outside += 1;
            continue;
        }
        finite += 1;
        let a = f64::from(a);
        let diff = (f64::from(b) - a).abs();
        d.max_absolute = d.max_absolute.max(diff);
        d.mean_absolute += diff;
        d.rms += diff * diff;
        if a != 0. {
            d.max_relative = Some(d.max_relative.unwrap_or(0.).max(diff / a.abs()))
        }
        d.outside += usize::from(diff > atol + rtol * a.abs());
    }
    if finite > 0 {
        d.mean_absolute /= finite as f64;
        d.rms = (d.rms / finite as f64).sqrt()
    }
    d.outside_percent = 100. * d.outside as f64 / count as f64;
    d.passed = d.outside == 0;
    Ok(d)
}
#[cfg(test)]
mod tests {
    use super::*;
    fn arr(xs: &[f32]) -> Array {
        Array {
            shape: vec![xs.len()],
            values: xs.into(),
        }
    }
    #[test]
    fn finite_and_tolerances() {
        let a = arr(&[0., 100.]);
        let b = arr(&[0.001, 100.1]);
        assert!(compare("", &a, &a, 0., 0.).unwrap().passed);
        assert!(compare("", &a, &b, 0.002, 0.002).unwrap().passed);
        assert_eq!(compare("", &a, &b, 0., 0.002).unwrap().outside, 1);
        assert_eq!(compare("", &a, &b, 0.002, 0.).unwrap().outside, 1);
        assert!(
            compare("", &arr(&[0.]), &arr(&[1.]), 0., 0.)
                .unwrap()
                .max_relative
                .is_none()
        );
    }
    #[test]
    fn rejects_invalid() {
        let a = arr(&[f32::NAN, f32::INFINITY]);
        let d = compare("", &a, &a, 0., 0.).unwrap();
        assert_eq!(
            (d.reference_nan, d.candidate_infinity, d.outside),
            (1, 1, 2)
        );
        assert!(compare("", &a, &arr(&[]), 0., 0.).is_err());
        for t in [-1., f64::NAN, f64::INFINITY] {
            assert!(compare("", &a, &a, t, 0.).is_err())
        }
    }
}
