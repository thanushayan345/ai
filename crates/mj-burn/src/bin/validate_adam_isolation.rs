mod common;

use burn::{
    grad_clipping::GradientClippingConfig,
    optim::{AdamConfig, AdamState, AdaptiveMomentumState, Optimizer},
    prelude::*,
};
use common::{CliResult, Options};
use mj_burn::{
    device_for_kind,
    validation::adam_reference::{self as oracle, Config},
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{fs::File, path::Path};

const HELP: &str = "validate_adam_isolation --backend cpu|cuda [--gpu-index N] --output NEW.json [--gradients REPORT.json] [--compare REPORT.json] [--snapshot PARITY.json]";
const N: usize = 8;
type Values = [f32; N];

#[derive(Clone, Debug, Serialize, Deserialize)]
struct Snapshot {
    parameter: Values,
    m: Values,
    v: Values,
    time: u32,
}
#[derive(Clone, Debug, Serialize, Deserialize)]
struct Step {
    initial: Snapshot,
    injected_gradient: Values,
    effective_gradient: Values,
    update: Values,
    updated: Snapshot,
}
#[derive(Debug, Serialize, Deserialize)]
struct Case {
    name: String,
    clip_norm: Option<f32>,
    steps: Vec<Step>,
}
#[derive(Deserialize)]
struct Input {
    schema_version: u32,
    learning_rate: f64,
    beta1: f32,
    beta2: f32,
    epsilon: f32,
    amsgrad: bool,
    weight_decay: Value,
    cases: Vec<Case>,
}

fn initial(nonzero: bool) -> Snapshot {
    Snapshot {
        parameter: [0., 0.125, -0.25, 1., -1., 0.5, -0.75, 1e-7],
        m: if nonzero {
            [1e-5, -0.02, 0.002, -0.001, 0.006, 0.03, -0.1, 0.2]
        } else {
            [0.; N]
        },
        v: if nonzero {
            [1e-10, 1e-3, 0.05, 0.1, 0.03, 0.01, 0.001, 0.02]
        } else {
            [0.; N]
        },
        time: if nonzero { 5 } else { 0 },
    }
}

fn inputs() -> CliResult<Vec<(String, Option<f32>, Snapshot, Vec<Values>)>> {
    let mixed = [-3e-4, 1e-6, -2e-7, 0., 2.5, -0.1, 0.75, -1.];
    let large = [1e4, -2e4, 3e3, -9e2, 4e2, -5e2, 6e4, -7e3];
    let small = [1e-10, -1e-12, 1e-9, 0., 1e-7, -1e-8, 1e-6, -1e-6];
    let raw = vec![mixed, large, small];
    // Compute once on the host and round once to f32. Both devices receive identical effective inputs.
    let effective = raw
        .iter()
        .map(|g| -> CliResult<Values> {
            let clipping = oracle::clip(g, Some(1.))?;
            Ok(g.map(|x| (x as f64 * clipping.coefficient) as f32))
        })
        .collect::<CliResult<Vec<_>>>()?;
    Ok(vec![
        ("unclipped".into(), None, initial(false), raw.clone()),
        ("norm_clip".into(), Some(1.), initial(false), raw.clone()),
        ("shared_effective".into(), None, initial(false), effective),
        ("nonzero_moments".into(), Some(1.), initial(true), raw),
    ])
}

fn tensor(x: Values, d: &Device) -> Tensor<1> {
    Tensor::from_floats(x, d)
}
fn values(t: Tensor<1>) -> CliResult<Values> {
    t.try_into_vec_as::<f32>()?
        .try_into()
        .map_err(|_| "unexpected Adam tensor shape".into())
}
fn same(a: &Values, b: &Values) -> bool {
    a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}
fn same_state(a: &Snapshot, b: &Snapshot) -> bool {
    a.time == b.time && same(&a.parameter, &b.parameter) && same(&a.m, &b.m) && same(&a.v, &b.v)
}

fn run_case(
    name: String,
    clip_norm: Option<f32>,
    mut before: Snapshot,
    gradients: Vec<Values>,
    d: &Device,
) -> CliResult<Case> {
    let config = Config::default();
    let adam = AdamConfig::new()
        .with_beta_1(config.beta1 as f32)
        .with_beta_2(config.beta2 as f32)
        .with_epsilon(config.epsilon as f32)
        .build();
    let mut state = (before.time > 0).then(|| {
        AdamState::new(AdaptiveMomentumState::new(
            before.time as usize,
            tensor(before.m, d),
            tensor(before.v, d),
        ))
    });
    let mut parameter = tensor(before.parameter, d);
    let mut steps = vec![];
    for raw in gradients {
        let grad = tensor(raw, d);
        let effective = match clip_norm {
            Some(n) => GradientClippingConfig::Norm(n).init().clip_gradient(grad),
            None => grad,
        };
        // With production weight decay disabled, the zero-parameter twin observes the signed f32 update before addition rounds it.
        let (delta, _) = adam.step(
            config.lr,
            Tensor::<1>::zeros([N], d),
            effective.clone(),
            state.clone(),
        );
        let (next, next_state) = adam.step(config.lr, parameter, effective.clone(), state);
        let momentum = &next_state
            .as_ref()
            .ok_or("Adam returned no state")?
            .momentum;
        let updated = Snapshot {
            parameter: values(next.clone())?,
            m: values(momentum.moment_1.clone())?,
            v: values(momentum.moment_2.clone())?,
            time: momentum.time.try_into()?,
        };
        steps.push(Step {
            initial: before,
            injected_gradient: raw,
            effective_gradient: values(effective)?,
            update: values(delta)?,
            updated: updated.clone(),
        });
        before = updated;
        parameter = next;
        state = next_state;
    }
    Ok(Case {
        name,
        clip_norm,
        steps,
    })
}

fn check_step(s: &Step, clip: Option<f32>) -> CliResult<(Vec<Value>, Vec<String>)> {
    let cfg = Config::default();
    let clipping = oracle::clip(&s.injected_gradient, clip.map(f64::from))?;
    let time = s
        .initial
        .time
        .checked_add(1)
        .ok_or("invalid optimizer counter")?;
    let mut errors = vec![];
    if s.updated.time != time {
        errors.push("optimizer counter".into())
    }
    let mut references = vec![];
    for i in 0..N {
        let raw = s.injected_gradient[i];
        let g = raw as f64 * clipping.coefficient;
        let g_budget = if clip.is_none() {
            0.
        } else {
            clipping.effective_error(raw)
        };
        // Given measured post-clipping f32 input, arithmetic errors cannot hide behind uncertainty in the norm reduction.
        let reference = oracle::step(
            cfg,
            s.initial.parameter[i] as f64,
            s.effective_gradient[i] as f64,
            0.,
            s.initial.m[i] as f64,
            s.initial.v[i] as f64,
            time,
        )?;
        let checks = [
            ("gradient", s.effective_gradient[i] as f64, g, g_budget),
            ("m", s.updated.m[i] as f64, reference.m, reference.m_budget),
            ("v", s.updated.v[i] as f64, reference.v, reference.v_budget),
            (
                "update",
                s.update[i] as f64,
                reference.update,
                reference.update_budget,
            ),
            (
                "parameter",
                s.updated.parameter[i] as f64,
                reference.parameter,
                reference.parameter_budget,
            ),
            (
                "realized_delta",
                s.updated.parameter[i] as f64 - s.initial.parameter[i] as f64,
                reference.update,
                reference.delta_budget,
            ),
        ];
        let mut metrics = serde_json::Map::new();
        for (field, actual, predicted, budget) in checks {
            let diff = (actual - predicted).abs();
            if !actual.is_finite()
                || !predicted.is_finite()
                || !budget.is_finite()
                || budget < 0.
                || diff > budget
            {
                errors.push(format!("{field}[{i}]"))
            }
            metrics.insert(
                field.into(),
                json!({"fp64":predicted,"absolute_error":diff,"budget":budget}),
            );
        }
        metrics.insert("m_hat".into(), json!(reference.m_hat));
        metrics.insert("v_hat".into(), json!(reference.v_hat));
        // Independent identity using the actually measured signed update.
        let recomposed = s.initial.parameter[i] + s.update[i];
        if recomposed != s.updated.parameter[i] {
            errors.push(format!("parameter_plus_update[{i}]"))
        }
        references.push(Value::Object(metrics));
    }
    Ok((references, errors))
}

fn read(path: &str) -> CliResult<Input> {
    let data: Input = serde_json::from_reader(File::open(path)?)?;
    if data.schema_version != 1 {
        return Err("unsupported Adam isolation report schema".into());
    }
    let cfg = Config::default();
    if data.learning_rate != cfg.lr
        || data.beta1 != cfg.beta1 as f32
        || data.beta2 != cfg.beta2 as f32
        || data.epsilon != cfg.epsilon as f32
        || data.amsgrad
        || !data.weight_decay.is_null()
    {
        return Err("incompatible Adam configuration".into());
    }
    Ok(data)
}

fn main() -> std::process::ExitCode {
    common::entry(HELP, run)
}
fn run(args: Vec<String>) -> CliResult<()> {
    let o = Options::parse(
        args,
        &["--output", "--gradients", "--compare", "--snapshot"],
        &[],
    )?;
    let kind = o.backend()?;
    let device = device_for_kind(kind)?;
    let replay = o.get("--gradients").map(read).transpose()?;
    let comparator = o.get("--compare").map(read).transpose()?;
    let mut prepared = inputs()?;
    let mut snapshot_source = Value::Null;
    if let Some(path) = o.get("--snapshot") {
        if replay.is_some() {
            return Err("choose either a parity snapshot or report gradient replay".into());
        }
        let snapshot: mj_burn::validation::parity::Snapshot =
            serde_json::from_reader(std::io::BufReader::new(File::open(path)?))?;
        let (name, array) = snapshot
            .tensors
            .iter()
            .find(|(key, a)| key.starts_with("gradient.") && a.values.len() >= N)
            .ok_or("missing gradient tensor with eight coordinates")?;
        let len = array
            .shape
            .iter()
            .try_fold(1usize, |a, b| a.checked_mul(*b))
            .ok_or("tensor shape overflow")?;
        if len != array.values.len() || array.values.iter().any(|x| !x.is_finite()) {
            return Err("invalid snapshot gradient".into());
        }
        // Record the exact coordinates. This bounded arithmetic probe applies no sub-tensor norm clipping.
        let g: Values = array.values[..N].try_into()?;
        prepared.push((
            format!("snapshot_unclipped/{name}/0..{N}"),
            None,
            initial(false),
            vec![g],
        ));
        snapshot_source = json!({"path":path,"backend":snapshot.backend,"tensor":name,"shape":array.shape,"offset":0,"count":N});
    }
    for other in [replay.as_ref(), comparator.as_ref()].into_iter().flatten() {
        if other.cases.len() != prepared.len() {
            return Err("Adam case set differs".into());
        }
    }
    let mut cases = vec![];
    let mut diagnostics = vec![];
    let mut failures = vec![];
    for (index, (name, threshold, initial, mut gradients)) in prepared.into_iter().enumerate() {
        if let Some(other) = &replay {
            let case = &other.cases[index];
            if case.name != name
                || case.clip_norm != threshold
                || case.steps.len() != gradients.len()
            {
                return Err("gradient replay configuration differs".into());
            }
            gradients = case.steps.iter().map(|s| s.injected_gradient).collect();
        }
        let case = run_case(name.clone(), threshold, initial.clone(), gradients, &device)?;
        let mut prev = initial;
        if let Some(other) = &comparator {
            let c = &other.cases[index];
            if c.name != name || c.clip_norm != threshold || c.steps.len() != case.steps.len() {
                return Err("comparison case differs".into());
            }
        }
        for (j, s) in case.steps.iter().enumerate() {
            let (reference, errors) = check_step(s, threshold)?;
            for e in errors {
                failures.push(format!("{name}/{j}/{e}"))
            }
            let mut diag = json!({"case":name,"step":j+1,"fp64_coordinate_checks":reference,"fp64_clipping":oracle::clip(&s.injected_gradient,threshold.map(f64::from))?});
            if let Some(other) = &comparator {
                let candidate = &other.cases[index].steps[j];
                if !same_state(&candidate.initial, &prev)
                    || !same(&candidate.injected_gradient, &s.injected_gradient)
                {
                    failures.push(format!("{name}/{j}/incompatible_initial_state_or_input"))
                }
                prev = candidate.updated.clone();
                let (_, errors) = check_step(candidate, threshold)?;
                for e in errors {
                    failures.push(format!("compared/{name}/{j}/{e}"))
                }
                diag["compared_bitwise_equal"] = json!({"effective_gradient":same(&candidate.effective_gradient,&s.effective_gradient),"m":same(&candidate.updated.m,&s.updated.m),"v":same(&candidate.updated.v,&s.updated.v),"update":same(&candidate.update,&s.update),"parameter":same(&candidate.updated.parameter,&s.updated.parameter)});
            }
            diagnostics.push(diag);
        }
        cases.push(case);
    }
    let cfg = Config::default();
    let report = json!({"schema_version":1,"status":if failures.is_empty(){"PASS"}else{"FAIL"},"backend":format!("{kind:?}"),"learning_rate":cfg.lr,"beta1":cfg.beta1 as f32,"beta2":cfg.beta2 as f32,"epsilon":cfg.epsilon as f32,"amsgrad":false,"weight_decay":null,"snapshot_source":snapshot_source,"gradient_source":o.get("--gradients"),"compared_report":o.get("--compare"),"cases":cases,"diagnostics":diagnostics,"failures":failures});
    serde_json::to_writer_pretty(
        File::create_new(Path::new(o.required("--output")?))?,
        &report,
    )?;
    if !failures.is_empty() {
        return Err(format!(
            "{} Adam isolation discrepancies; inspect report",
            failures.len()
        )
        .into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cpu_isolation_rejects_corrupt_update() -> CliResult<()> {
        for (name, clip, state, grads) in inputs()? {
            let mut case = run_case(name, clip, state, grads, &mj_burn::cpu_device())?;
            for step in &case.steps {
                let (_, errors) = check_step(step, clip)?;
                assert!(errors.is_empty(), "{errors:?}")
            }
            case.steps[1].update[0] += 0.01;
            assert!(!check_step(&case.steps[1], clip)?.1.is_empty());
        }
        Ok(())
    }
}
