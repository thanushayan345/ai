use super::{
    adam_reference::{clip, first_step_bound, step, Config},
    parity::{strict_rows, Snapshot},
    Result,
};
use serde::Serialize;
use serde_json::{json, Value};
use std::io::Write;

/// Original FP32 tolerance. Only mapped Adam outputs receive a separate policy.
const ATOL: f64 = 1e-5;
const RTOL: f64 = 1e-4;
pub const POLICY_VERSION: u32 = 1;

#[derive(Default, Serialize)]
struct Statistics {
    parameters: usize,
    elements: usize,
    strict_outside_count: usize,
    sign_crossing_count: usize,
    reference_outside_count: usize,
    parameter_outside_count: usize,
    conditioning_outside_count: usize,
    max_gradient_difference: f64,
    max_update_difference: f64,
    max_predicted_update_difference: Option<f64>,
    max_conditioning_bound: Option<f64>,
    max_fp64_reference_residual: f64,
    max_first_moment_residual: f64,
    max_second_moment_residual: f64,
    max_parameter_residual: f64,
    max_rounding_budget: f64,
}

fn status(value: bool) -> &'static str {
    if value {
        "PASS"
    } else {
        "FAIL"
    }
}

fn largest(slot: &mut Option<f64>, value: f64) {
    *slot = Some(slot.unwrap_or(0.0).max(value));
}

fn integer(snapshot: &Snapshot, key: &str, expected: u32) -> Result<()> {
    if snapshot
        .tensors
        .get(key)
        .map(|tensor| tensor.values.as_slice())
        != Some(&[expected as f32])
    {
        return Err(format!("incorrect discrete optimizer field {key}").into());
    }
    Ok(())
}

pub fn evaluate(
    reference: &Snapshot,
    candidate: &Snapshot,
    mut elements: Option<&mut dyn Write>,
) -> Result<Value> {
    let strict = strict_rows(reference, candidate, ATOL, RTOL)?;
    let metadata = &reference.metadata;
    let config = Config::default();
    let optimizer = &metadata["optimizer"];
    if metadata["burn"] != "0.22.1"
        || metadata["model"]["dropout"] != 0.0
        || optimizer
            != &json!({
                "name":"Adam","lr":config.lr,"beta1":config.beta1,"beta2":config.beta2,
                "eps":config.epsilon,"grad_clip_norm":1.0
            })
    {
        return Err("unsupported Adam configuration or nonzero dropout".into());
    }
    let previous = u32::try_from(
        metadata["checkpoint_step"]
            .as_u64()
            .ok_or("missing checkpoint step")?,
    )?;
    let time = previous
        .checked_add(1)
        .ok_or("optimizer counter overflow")?;
    if time > 10 || metadata["global_step"] != time {
        return Err("policy requires matching bounded optimizer counters".into());
    }
    let first_step = previous == 0;
    let status_rows = |prefix: &str| {
        strict
            .iter()
            .filter(|row| row.name.starts_with(prefix))
            .all(|row| row.passed)
    };
    let upstream = status_rows("gradient.")
        && status_rows("initial.")
        && status_rows("forward.")
        && status_rows("held_out.");
    let discrete = strict
        .iter()
        .filter(|row| {
            row.name.ends_with("greedy_ids")
                || row.name.ends_with("valid_target_tokens")
                || row.name.ends_with(".time")
                || row.name.ends_with(".__rank")
        })
        .all(|row| row.passed);
    let non_finite = strict
        .iter()
        .map(|r| r.candidate_nan + r.reference_nan + r.candidate_infinity + r.reference_infinity)
        .sum::<usize>();
    if non_finite > 0 {
        return Err("snapshot contains non-finite values".into());
    }

    if let Some(file) = elements.as_deref_mut() {
        writeln!(file, "tensor,shape,index,raw_a,raw_b,effective_a,effective_b,effective_difference,sign_crossing,interval_distance,local_sensitivity,local_bound,global_bound,predicted_update_difference,observed_delta_difference,residual_a,residual_b,delta_budget_a,delta_budget_b,reference_pass,parameter_pass,conditioning_pass")?;
    }
    let mut totals = Statistics {
        strict_outside_count: strict.iter().map(|row| row.outside).sum(),
        ..Statistics::default()
    };
    let same_weights = first_step
        && reference
            .tensors
            .iter()
            .filter(|(key, _)| key.starts_with("initial."))
            .all(|(key, tensor)| {
                tensor
                    .values
                    .iter()
                    .zip(&candidate.tensors[key].values)
                    .all(|(a, b)| a.to_bits() == b.to_bits())
            });
    let mut clipping = Vec::new();
    for name in reference.finite_gradient_counts.keys() {
        let raw_key = format!("gradient.{name}");
        let initial_key = format!("initial.{name}");
        let updated_key = format!("updated.{name}");
        let delta_key = format!("update.{name}");
        let sides = [reference, candidate];
        let raw = sides.map(|s| &s.tensors[&raw_key].values);
        let clips = [clip(raw[0], Some(1.0))?, clip(raw[1], Some(1.0))?];
        let first_m = format!("initial_adam.{name}.momentum.moment_1");
        let first_v = format!("initial_adam.{name}.momentum.moment_2");
        let next_m = format!("updated_adam.{name}.momentum.moment_1");
        let next_v = format!("updated_adam.{name}.momentum.moment_2");
        let rank = u32::try_from(reference.tensors[&initial_key].shape.len())?;
        for side in sides {
            integer(side, &format!("updated_adam.{name}.__rank"), rank)?;
            integer(side, &format!("updated_adam.{name}.momentum.time"), time)?;
            if !first_step {
                integer(side, &format!("initial_adam.{name}.__rank"), rank)?;
                integer(
                    side,
                    &format!("initial_adam.{name}.momentum.time"),
                    previous,
                )?;
            }
        }
        clipping.push(
            json!({"tensor": name, "shape": reference.tensors[&initial_key].shape,
            "reference": {"norm":clips[0].norm,"coefficient":clips[0].coefficient,
                "coefficient_error":clips[0].coefficient_error,"active":clips[0].active},
            "candidate": {"norm":clips[1].norm,"coefficient":clips[1].coefficient,
                "coefficient_error":clips[1].coefficient_error,"active":clips[1].active},
            "threshold":1.0}),
        );
        let shape = reference.tensors[&initial_key]
            .shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join("x");
        totals.parameters += 1;
        for (i, (&a, &b)) in raw[0].iter().zip(raw[1]).enumerate() {
            let gradient = [a, b];
            let g = [
                f64::from(a) * clips[0].coefficient,
                f64::from(b) * clips[1].coefficient,
            ];
            let mut residual = [0.0; 2];
            let mut budgets = [0.0; 2];
            let mut observed = [0.0; 2];
            let mut reference_pass = true;
            let mut parameter_pass = true;
            for (j, side) in sides.iter().enumerate() {
                let parameter = side.tensors[&initial_key].values[i];
                let updated = side.tensors[&updated_key].values[i];
                let delta = side.tensors[&delta_key].values[i];
                let prev_m = side
                    .tensors
                    .get(&first_m)
                    .map_or(0.0, |a| f64::from(a.values[i]));
                let prev_v = side
                    .tensors
                    .get(&first_v)
                    .map_or(0.0, |a| f64::from(a.values[i]));
                let expected = step(
                    config,
                    f64::from(parameter),
                    g[j],
                    clips[j].effective_error(gradient[j]),
                    prev_m,
                    prev_v,
                    time,
                )?;
                let m_residual = (f64::from(side.tensors[&next_m].values[i]) - expected.m).abs();
                let v_observed = f64::from(side.tensors[&next_v].values[i]);
                let v_residual = (v_observed - expected.v).abs();
                let parameter_residual = (f64::from(updated) - expected.parameter).abs();
                observed[j] = f64::from(delta);
                residual[j] = (observed[j] - expected.update).abs();
                budgets[j] = expected.delta_budget;
                reference_pass &= m_residual <= expected.m_budget
                    && v_residual <= expected.v_budget
                    && v_observed >= 0.0
                    && residual[j] <= budgets[j];
                parameter_pass &= (f64::from(updated) - expected.parameter).abs()
                    <= expected.parameter_budget
                    && delta.to_bits() == (updated - parameter).to_bits();
                totals.max_fp64_reference_residual =
                    totals.max_fp64_reference_residual.max(residual[j]);
                totals.max_first_moment_residual = totals.max_first_moment_residual.max(m_residual);
                totals.max_second_moment_residual =
                    totals.max_second_moment_residual.max(v_residual);
                totals.max_parameter_residual =
                    totals.max_parameter_residual.max(parameter_residual);
                totals.max_rounding_budget = totals.max_rounding_budget.max(budgets[j]);
            }
            totals.elements += 1;
            totals.max_gradient_difference = totals
                .max_gradient_difference
                .max((f64::from(b) - f64::from(a)).abs());
            let difference = (observed[1] - observed[0]).abs();
            totals.max_update_difference = totals.max_update_difference.max(difference);
            let mut conditioning_pass = true;
            if first_step {
                let bound = first_step_bound(g[0], g[1], config)?;
                let parameter_difference = (f64::from(candidate.tensors[&updated_key].values[i])
                    - f64::from(reference.tensors[&updated_key].values[i]))
                .abs();
                conditioning_pass = difference <= bound.local + budgets[0] + budgets[1]
                    && parameter_difference <= bound.local + budgets[0] + budgets[1];
                totals.sign_crossing_count += usize::from(bound.crossing);
                largest(
                    &mut totals.max_predicted_update_difference,
                    bound.predicted_difference,
                );
                largest(&mut totals.max_conditioning_bound, bound.local);
                if let Some(file) = elements.as_deref_mut() {
                    writeln!(file, "{name},{shape},{i},{a:e},{b:e},{:e},{:e},{:e},{},{:e},{:e},{:e},{:e},{:e},{difference:e},{:e},{:e},{:e},{:e},{reference_pass},{parameter_pass},{conditioning_pass}",
                        g[0],g[1],(g[1]-g[0]).abs(),bound.crossing,bound.distance,bound.sensitivity,
                        bound.local,bound.global,bound.predicted_difference,residual[0],residual[1],budgets[0],budgets[1])?;
                }
            }
            totals.reference_outside_count += usize::from(!reference_pass);
            totals.parameter_outside_count += usize::from(!parameter_pass);
            totals.conditioning_outside_count += usize::from(first_step && !conditioning_pass);
        }
    }
    let reference_pass = totals.reference_outside_count == 0;
    let parameters_ok = totals.parameter_outside_count == 0;
    let conditioning_ok = same_weights && totals.conditioning_outside_count == 0;
    let identical_updated = reference
        .tensors
        .iter()
        .filter(|(name, _)| name.starts_with("updated."))
        .all(|(name, tensor)| {
            tensor
                .values
                .iter()
                .zip(&candidate.tensors[name].values)
                .all(|(a, b)| a.to_bits() == b.to_bits())
        });
    let post_update = status_rows("post_update.");
    let first_step_pass = (!identical_updated || post_update)
        && upstream
        && discrete
        && reference_pass
        && parameters_ok
        && conditioning_ok;
    let locally_valid = reference_pass && parameters_ok;
    let strict_status = status(strict.iter().all(|row| row.passed));
    let passed = if first_step {
        first_step_pass
    } else {
        locally_valid
    };
    Ok(json!({
        "schema_version":2,"validation_policy_version":POLICY_VERSION,
        "operation":if first_step {"first-step"} else {"multi-step-local"},
        "source_revision":metadata["source_revision"],"fixture_fingerprint":metadata["fixture_fingerprint"],
        "checkpoint_step":previous,"optimizer_step":time,
        "reference_backend":reference.backend,"candidate_backend":candidate.backend,
        "strict_atol":ATOL,"strict_rtol":RTOL,"strict_status":strict_status,"strict_results":strict,
        "strict_updated_parameter_status":status(status_rows("updated.")),
        "strict_update_status":status(status_rows("update.")),"strict_optimizer_status":status(status_rows("updated_adam.")),
        "strict_independent_post_update_status":status(post_update),
        "strict_upstream_status":status(upstream),"gradient_parity_status":status(status_rows("gradient.")),
        "discrete_status":status(discrete),"non_finite_count":non_finite,
        "initial_parameter_identity_status":if first_step {status(same_weights)}else{"NOT_RUN"},
        "fp64_reference_status":status(reference_pass),"parameter_consistency_status":status(parameters_ok),
        "conditioning_status":if first_step {status(conditioning_ok)}else{"NOT_RUN"},
        "identical_gradient_status":"NOT_RUN","same_checkpoint_status":"NOT_RUN",
        "status":status(passed), "structural_status":"PASS",
        "overall_status":if passed {"PARTIAL"} else {"FAIL"},
        "statistics":totals,"clipping":clipping
    }))
}
