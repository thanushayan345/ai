//! Independent FP64 oracle for MiniJarvis' FP32 Adam (no AMSGrad or decay).
//! Error envelopes and their assumptions are documented in docs/validation/ADAM-REFERENCE.md.
use super::Result;
use serde::Serialize;

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Config {
    pub lr: f64,
    pub beta1: f64,
    pub beta2: f64,
    pub epsilon: f64,
}
impl Default for Config {
    fn default() -> Self {
        Self {
            lr: 0.003,
            beta1: 0.9,
            beta2: 0.999,
            epsilon: 1e-5,
        }
    }
}
impl Config {
    fn fp32(self) -> Result<Self> {
        let c = Self {
            lr: self.lr as f32 as f64,
            beta1: self.beta1 as f32 as f64,
            beta2: self.beta2 as f32 as f64,
            epsilon: self.epsilon as f32 as f64,
        };
        if !self.lr.is_finite()
            || self.lr <= 0.
            || !self.epsilon.is_finite()
            || self.epsilon <= 0.
            || !(0.0..1.0).contains(&self.beta1)
            || !(0.0..1.0).contains(&self.beta2)
            || !c.lr.is_finite()
            || c.lr <= 0.
            || !c.epsilon.is_finite()
            || c.epsilon <= 0.
            || c.beta1 >= 1.
            || c.beta2 >= 1.
        {
            return Err("invalid FP32 Adam configuration".into());
        }
        Ok(c)
    }
}
const U: f64 = 0.5 * f32::EPSILON as f64;
const TINY: f64 = f32::MIN_POSITIVE as f64;
fn round_error(x: f64) -> f64 {
    if x == 0. {
        0.
    } else {
        (U * x.abs()).max(TINY)
    }
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Clipping {
    pub norm: f64,
    pub threshold: Option<f64>,
    pub active: bool,
    pub coefficient: f64,
    pub coefficient_error: f64,
}
impl Clipping {
    pub fn effective_error(self, raw: f32) -> f64 {
        if self.coefficient == 1. && self.coefficient_error == 0. {
            return 0.;
        }
        let r = f64::from(raw).abs();
        r * self.coefficient_error + round_error(r * (self.coefficient + self.coefficient_error))
    }
}
pub fn clip(raw: &[f32], threshold: Option<f64>) -> Result<Clipping> {
    if raw.is_empty() || raw.iter().any(|v| !v.is_finite()) {
        return Err("invalid raw gradient".into());
    }
    let squares = raw.iter().map(|&g| f64::from(g).powi(2)).sum::<f64>();
    let norm = squares.sqrt();
    let Some(t) = threshold else {
        return Ok(Clipping {
            norm,
            threshold: None,
            active: false,
            coefficient: 1.,
            coefficient_error: 0.,
        });
    };
    let t = f64::from(t as f32);
    if !t.is_finite() || t <= 0. {
        return Err("invalid clipping threshold".into());
    }
    let nu = (raw.len() as f64 + 1.) * U;
    if nu >= 1. {
        return Err("FP32 reduction error cannot be bounded".into());
    }
    let err = (nu * squares + (raw.len() as f64 + 1.) * TINY) / (1. - nu);
    if squares + err > f64::from(f32::MAX) {
        return Err("FP32 squared norm may overflow".into());
    }
    let coefficient = (t / (norm + TINY)).min(1.);
    // Nonnegative reduction followed by sqrt, addition, division and clamp.
    let lo = (squares - err).max(0.).sqrt();
    let hi = (squares + err).sqrt();
    let low_den = ((lo - round_error(lo)).max(0.) + TINY) * (1. - U);
    let high_den = (hi + round_error(hi) + TINY) * (1. + U);
    let low = (t / high_den * (1. - U) - TINY).clamp(0., 1.);
    let high = (t / low_den * (1. + U) + TINY).clamp(0., 1.);
    let coefficient_error = (coefficient - low).abs().max((coefficient - high).abs());
    Ok(Clipping {
        norm,
        threshold: Some(t),
        active: coefficient < 1.,
        coefficient,
        coefficient_error,
    })
}

#[derive(Clone, Copy, Debug, Serialize)]
pub struct Bound {
    pub crossing: bool,
    pub distance: f64,
    pub sensitivity: f64,
    pub local: f64,
    pub global: f64,
    pub predicted_difference: f64,
}
/// Applicable only to a first Adam step with zero incoming moments.
pub fn first_step_bound(a: f64, b: f64, cfg: Config) -> Result<Bound> {
    let c = cfg.fp32()?;
    if !a.is_finite() || !b.is_finite() {
        return Err("nonfinite effective gradient".into());
    }
    let crossing = a != 0. && b != 0. && a.is_sign_negative() != b.is_sign_negative();
    let distance = if crossing || a == 0. || b == 0. {
        0.
    } else {
        a.abs().min(b.abs())
    };
    let denom = distance + c.epsilon;
    let sensitivity = (c.lr / denom) * (c.epsilon / denom);
    let delta = (b - a).abs();
    let local = sensitivity * delta;
    let global = (c.lr / c.epsilon) * delta;
    let update = |g: f64| -c.lr * (g / (g.abs() + c.epsilon));
    let predicted_difference = (update(a) - update(b)).abs();
    if ![sensitivity, local, global, predicted_difference]
        .iter()
        .all(|v| v.is_finite())
    {
        return Err("bound outside FP64 range".into());
    }
    Ok(Bound {
        crossing,
        distance,
        sensitivity,
        local,
        global,
        predicted_difference,
    })
}

// Interval endpoints are FP64; expand each elementary FP32 result once.
// Division below is only used with a strictly positive denominator.
#[derive(Clone, Copy)]
struct Interval {
    lo: f64,
    hi: f64,
}
impl Interval {
    fn point(x: f64) -> Self {
        Self { lo: x, hi: x }
    }
    fn rounded(lo: f64, hi: f64) -> Self {
        Self {
            lo: lo - round_error(lo),
            hi: hi + round_error(hi),
        }
    }
    fn scale(self, x: f64) -> Self {
        Self::rounded(self.lo * x, self.hi * x)
    }
    fn add(self, b: Self) -> Self {
        Self::rounded(self.lo + b.lo, self.hi + b.hi)
    }
    fn square(self) -> Self {
        let hi = self.lo.abs().max(self.hi.abs()).powi(2);
        let lo = if self.lo <= 0. && self.hi >= 0. {
            0.
        } else {
            self.lo.abs().min(self.hi.abs()).powi(2)
        };
        Self::rounded(lo, hi)
    }
    fn sqrt(self) -> Self {
        Self::rounded(self.lo.max(0.).sqrt(), self.hi.max(0.).sqrt())
    }
    fn divide(self, b: Self) -> Result<Self> {
        if b.lo <= 0. {
            return Err("Adam denominator cannot be bounded away from zero".into());
        }
        let vals = [
            self.lo / b.lo,
            self.lo / b.hi,
            self.hi / b.lo,
            self.hi / b.hi,
        ];
        Ok(Self::rounded(
            vals.iter().copied().fold(f64::INFINITY, f64::min),
            vals.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        ))
    }
    fn budget(self, x: f64) -> f64 {
        (self.lo - x).abs().max((self.hi - x).abs())
    }
}
#[derive(Clone, Copy, Debug, Serialize)]
pub struct Reference {
    pub m: f64,
    pub v: f64,
    pub m_hat: f64,
    pub v_hat: f64,
    pub update: f64,
    pub parameter: f64,
    pub m_budget: f64,
    pub v_budget: f64,
    pub update_budget: f64,
    pub parameter_budget: f64,
    pub delta_budget: f64,
}
/// time is the *new* Adam counter. Previous stored FP32 state is treated as input.
pub fn step(
    cfg: Config,
    parameter: f64,
    g: f64,
    g_error: f64,
    prev_m: f64,
    prev_v: f64,
    time: u32,
) -> Result<Reference> {
    let c = cfg.fp32()?;
    let t = i32::try_from(time)?;
    if t == 0
        || (t == 1 && (prev_m != 0. || prev_v != 0.))
        || prev_v < 0.
        || g_error < 0.
        || ![parameter, g, g_error, prev_m, prev_v]
            .iter()
            .all(|x| x.is_finite())
    {
        return Err("invalid Adam state or gradient".into());
    }
    let m = c.beta1 * prev_m + (1. - c.beta1) * g;
    let v = c.beta2 * prev_v + (1. - c.beta2) * g.powi(2);
    let m_hat = m / (1. - c.beta1.powi(t));
    let v_hat = v / (1. - c.beta2.powi(t));
    let update = -c.lr * m_hat / (v_hat.sqrt() + c.epsilon);
    let new_parameter = parameter + update;
    let grad = Interval {
        lo: g - g_error,
        hi: g + g_error,
    };
    // Burn computes scalar factors on the host in f32. Their difference
    // from the FP64 reference is included even if bias correction cancels poorly.
    let b1 = c.beta1 as f32;
    let b2 = c.beta2 as f32;
    let mi = grad
        .scale((1. - b1) as f64)
        .add(Interval::point(prev_m).scale(c.beta1));
    let vi = grad
        .square()
        .scale((1. - b2) as f64)
        .add(Interval::point(prev_v).scale(c.beta2));
    let bias2 = (1. - b2.powi(t)).sqrt();
    let combined = bias2 / (1. - b1.powi(t));
    let denom = vi
        .sqrt()
        .add(Interval::point((c.epsilon as f32 * bias2) as f64));
    let magnitude = mi.scale(combined as f64).divide(denom)?.scale(c.lr);
    let delta = Interval {
        lo: -magnitude.hi,
        hi: -magnitude.lo,
    };
    let stored = Interval::point(parameter).add(delta);
    let reconstructed = stored.add(Interval::point(-parameter));
    let result = Reference {
        m,
        v,
        m_hat,
        v_hat,
        update,
        parameter: new_parameter,
        m_budget: mi.budget(m),
        v_budget: vi.budget(v),
        update_budget: delta.budget(update),
        parameter_budget: stored.budget(new_parameter),
        delta_budget: reconstructed.budget(update),
    };
    if ![
        result.parameter,
        result.update,
        result.m_hat,
        result.v_hat,
        result.m_budget,
        result.v_budget,
        result.update_budget,
        result.parameter_budget,
        result.delta_budget,
    ]
    .iter()
    .all(|x| x.is_finite())
        || [
            vi.hi,
            mi.lo.abs().max(mi.hi.abs()),
            grad.lo.abs().max(grad.hi.abs()).powi(2),
            stored.lo.abs().max(stored.hi.abs()),
            (mi.lo.abs().max(mi.hi.abs())) * f64::from(combined),
            magnitude.lo.abs().max(magnitude.hi.abs()) / c.lr,
        ]
        .iter()
        .any(|&x| x > f64::from(f32::MAX))
    {
        return Err("Adam operation outside validated finite FP32 envelope".into());
    }
    Ok(result)
}
#[cfg(test)]
mod tests {
    use super::*;
    fn near(a: f64, b: f64, t: f64) {
        assert!((a - b).abs() <= t, "{a} vs {b} with {t}")
    }
    #[test]
    fn interval_geometry() {
        let cfg = Config::default();
        let grads = [
            0.,
            -0.,
            1e-25,
            -1e-25,
            1e-5,
            -1e-5,
            1.,
            -1.,
            f32::MAX as f64,
            -(f32::MAX as f64),
        ];
        for a in grads {
            for b in grads {
                let w = first_step_bound(a, b, cfg).unwrap();
                assert!(w.local <= w.global * (1. + 4. * f64::EPSILON));
                assert!(w.predicted_difference <= w.local + 8. * f64::EPSILON * cfg.lr);
                if a == 0. || b == 0. || a.is_sign_negative() != b.is_sign_negative() {
                    assert_eq!(w.distance, 0.)
                }
                if a == b {
                    assert_eq!((w.local, w.predicted_difference), (0., 0.))
                }
            }
        }
        for (a, b) in [(1., 2.), (-1., -2.)] {
            assert_eq!(first_step_bound(a, b, cfg).unwrap().distance, 1.)
        }
        let at_zero = first_step_bound(0., 1., cfg).unwrap();
        let far = first_step_bound(2., 3., cfg).unwrap();
        assert!(at_zero.local > far.local);
        assert!(first_step_bound(1e-200, -1e-200, cfg).unwrap().crossing);
        assert!(first_step_bound(1e200, -1e200, cfg).unwrap().crossing);
    }
    #[test]
    fn invalid_inputs() {
        let cfg = Config::default();
        for bad in [0., -1., f64::NAN, f64::INFINITY] {
            for invalid in [
                Config {
                    epsilon: bad,
                    ..cfg
                },
                Config { lr: bad, ..cfg },
            ] {
                assert!(first_step_bound(0., 1., invalid).is_err());
                assert!(step(invalid, 0., 0., 0., 0., 0., 1).is_err())
            }
        }
        for b in [-0.1, 1., f64::NAN] {
            for c in [Config { beta1: b, ..cfg }, Config { beta2: b, ..cfg }] {
                assert!(step(c, 1., 2., 0., 0., 0., 1).is_err())
            }
        }
        for t in [0, u32::MAX] {
            assert!(step(cfg, 1., 2., 0., 0., 0., t).is_err())
        }
        assert!(step(cfg, 1., 2., 0., 1., 0., 1).is_err());
        assert!(step(cfg, 1., 2., 0., 0., -1., 2).is_err());
        assert!(step(cfg, 1., f64::NAN, 0., 0., 0., 1).is_err());
        assert!(first_step_bound(f64::NAN, 0., cfg).is_err());
        assert!(clip(&[], None).is_err());
        assert!(clip(&[f32::NAN], Some(1.)).is_err());
        assert!(clip(&[1.], Some(-1.)).is_err());
    }
    #[test]
    fn clipping_threshold_and_zero() {
        let a = clip(&[3., 4.], Some(2.5)).unwrap();
        assert_eq!((a.norm, a.coefficient, a.active), (5., 0.5, true));
        for t in [5., 5.01, 4.99] {
            let a = clip(&[3., 4.], Some(t)).unwrap();
            assert_eq!(a.active, t < 5.);
            assert!(a.coefficient_error < 1e-5)
        }
        let a = clip(&[3., 4.], Some(6.)).unwrap();
        assert_eq!(a.effective_error(3.), 0.);
        let a = clip(&[0., 0.], Some(1.)).unwrap();
        assert_eq!((a.norm, a.coefficient, a.active), (0., 1., false));
        assert_eq!(clip(&[3., 4.], None).unwrap().coefficient, 1.);
    }
    #[test]
    fn analytic_steps_and_storage() {
        let cfg = Config {
            lr: 0.25,
            beta1: 0.5,
            beta2: 0.5,
            epsilon: 0.5,
        };
        for g in [0., -3., 2., 1e-14] {
            let r = step(cfg, 1., g, 0., 0., 0., 1).unwrap();
            near(r.update, -0.25 * g / (g.abs() + 0.5), 1e-15);
            near(r.m, g / 2., 1e-15);
            near(r.v, g * g / 2., 1e-15);
        }
        let r = step(cfg, 10., -2., 0., 2., 8., 2).unwrap();
        assert_eq!((r.m, r.v, r.m_hat, r.v_hat, r.update), (0., 6., 0., 8., 0.));
        let r = step(cfg, 1., 4., 0., 2., 8., 3).unwrap();
        near(r.m, 3., 1e-15);
        near(r.v, 12., 1e-15);
        near(
            r.update,
            -0.25 * (24. / 7.) / ((96f64 / 7.).sqrt() + 0.5),
            1e-15,
        );
        let p = 1e6;
        let tiny = step(Config::default(), p, 0.000001, 0., 0., 0., 1).unwrap();
        assert_eq!(tiny.parameter as f32, p as f32);
        assert!(tiny.update.abs() < tiny.delta_budget);
    }
    #[test]
    fn historical_rounded_witness() {
        let p = f64::from(0.07114085_f32);
        let a = f64::from(1.3900641e-6_f32);
        let b = f64::from(-2.4528134e-7_f32);
        let cfg = Config::default();
        let ra = step(cfg, p, a, 0., 0., 0., 1).unwrap();
        let rb = step(cfg, p, b, 0., 0., 0., 1).unwrap();
        let du: f64 = -3.6612898e-4;
        let dv: f64 = 7.18236e-5;
        assert!((dv - du).abs() > 1e-5 + 1e-4 * du.abs());
        let w = first_step_bound(a, b, cfg).unwrap();
        assert!(w.crossing);
        assert_eq!(w.distance, 0.);
        assert!((ra.update - rb.update).abs() <= w.local);
        near(ra.update, du, ra.delta_budget);
        near(rb.update, dv, rb.delta_budget);
        assert!((du + 1e-5 - ra.update).abs() > ra.delta_budget);
        assert!(4.3795257806777954e-4 <= w.local + ra.delta_budget + rb.delta_budget);
    }
}
