use mj_burn::{
    validation::{adam_policy, fixture, parity},
    BackendKind,
};
use serde_json::json;
use std::{
    fs,
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};

struct Scratch(PathBuf);
impl Scratch {
    fn new() -> Self {
        let suffix = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("mj-adam-policy-{}-{suffix}", std::process::id()));
        fs::create_dir(&path).unwrap();
        Self(path)
    }
}
impl Drop for Scratch {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn rejects(a: &parity::Snapshot, b: &parity::Snapshot) {
    assert!(
        adam_policy::evaluate(a, b, None).map_or(true, |report| report["status"] == "FAIL"),
        "corruption was accepted"
    );
}

#[test]
fn rejects_structural_numeric_and_near_zero_optimizer_regressions() {
    let tmp = Scratch::new();
    let dir = tmp.0.join("fixture");
    fixture::create(&dir).unwrap();
    let checkpoint = dir.join("initial");
    let mut a = parity::snapshot(&dir, BackendKind::Cpu, &checkpoint).unwrap();
    let mut b = parity::snapshot(&dir, BackendKind::Cpu, &checkpoint).unwrap();
    assert_eq!(
        adam_policy::evaluate(&a, &b, None).unwrap()["status"],
        "PASS"
    );

    for field in [
        "fixture_fingerprint",
        "initial_checkpoint_fingerprint",
        "tokenizer_fingerprint",
        "source_revision",
    ] {
        let original = b.metadata[field].clone();
        b.metadata[field] = json!("corrupted");
        rejects(&a, &b);
        b.metadata[field] = original;
    }
    for field in ["lr", "eps", "beta1", "beta2", "grad_clip_norm"] {
        let original = b.metadata["optimizer"][field].clone();
        b.metadata["optimizer"][field] = json!(0.5);
        rejects(&a, &b);
        b.metadata["optimizer"][field] = original.clone();
        a.metadata["optimizer"][field] = json!(0.5);
        b.metadata["optimizer"][field] = json!(0.5);
        rejects(&a, &b);
        a.metadata["optimizer"][field] = original.clone();
        b.metadata["optimizer"][field] = original;
    }

    let parameter = "final_norm.norm.beta";
    let weight = format!("initial.{parameter}");
    let updated = format!("updated.{parameter}");
    let gradient = format!("gradient.{parameter}");
    let update = format!("update.{parameter}");
    let m = format!("updated_adam.{parameter}.momentum.moment_1");
    let v = format!("updated_adam.{parameter}.momentum.moment_2");
    let time = format!("updated_adam.{parameter}.momentum.time");
    let values = [
        (weight.as_str(), 0.25),
        (weight.as_str(), f32::INFINITY),
        (gradient.as_str(), 0.5),
        (gradient.as_str(), f32::NAN),
        (m.as_str(), 0.75),
        (v.as_str(), 0.75),
        (time.as_str(), 2.0),
        (update.as_str(), 0.25),
        (updated.as_str(), 0.25),
        ("post_update.greedy_ids", 999.0),
        ("post_update.logits", 99.0),
        ("forward.logits", f32::INFINITY),
    ];
    for (field, injected) in values {
        let mut t = b.tensors.get_mut(field).unwrap();
        let original = t.values[0];
        t.values[0] = injected;
        rejects(&a, &b);
        t = b.tensors.get_mut(field).unwrap();
        t.values[0] = original;
    }
    let array = b.tensors.remove(&gradient).unwrap();
    rejects(&a, &b);
    b.tensors.insert("gradient.unknown".into(), array.clone());
    rejects(&a, &b);
    b.tensors.remove("gradient.unknown");
    b.tensors.insert(gradient.clone(), array.clone());
    b.tensors.insert("unexpected".into(), array);
    rejects(&a, &b);
    b.tensors.remove("unexpected");
    b.tensors.get_mut(&gradient).unwrap().shape.push(1);
    rejects(&a, &b);
    b.tensors.get_mut(&gradient).unwrap().shape.pop();

    // Use an observed active clipping case and inject the moment that
    // would have been produced by incorrectly skipping its clipping.
    let clipped = "lm_head.linear.weight";
    let raw = &b.tensors[&format!("gradient.{clipped}")].values;
    assert!(raw.iter().map(|g| f64::from(*g).powi(2)).sum::<f64>() > 1.0);
    let (index, &raw_gradient) = raw
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.abs().total_cmp(&b.abs()))
        .unwrap();
    let key = format!("updated_adam.{clipped}.momentum.moment_1");
    let original = b.tensors[&key].values[index];
    b.tensors.get_mut(&key).unwrap().values[index] = (1.0_f32 - 0.9_f32) * raw_gradient;
    let skipped_clipping = adam_policy::evaluate(&a, &b, None).unwrap();
    assert_eq!(skipped_clipping["fp64_reference_status"], "FAIL");
    b.tensors.get_mut(&key).unwrap().values[index] = original;

    // Alter a scalar on an unclipped tensor. Both independent Adam outputs
    // are known analytically, yet the sign crossing fails strict delta parity.
    assert!(
        a.tensors[&gradient]
            .values
            .iter()
            .map(|g| f64::from(*g).powi(2))
            .sum::<f64>()
            < 0.8
    );
    for (snapshot, g) in [(&mut a, 1e-6_f64), (&mut b, -1e-6_f64)] {
        let parameter_before = snapshot.tensors[&weight].values[0];
        let u = -0.003 * g / (g.abs() + 1e-5);
        let after = (f64::from(parameter_before) + u) as f32;
        for (key, value) in [
            (&gradient, g as f32),
            (&m, (1.0_f32 - 0.9_f32) * g as f32),
            (&v, (1.0_f32 - 0.999_f32) * (g as f32).powi(2)),
            (&updated, after),
            (&update, after - parameter_before),
        ] {
            snapshot.tensors.get_mut(key).unwrap().values[0] = value;
        }
    }
    let valid = adam_policy::evaluate(&a, &b, None).unwrap();
    assert_eq!(valid["status"], "PASS", "summary: {}", valid["statistics"]);
    assert_eq!(valid["strict_status"], "FAIL");
    assert_eq!(valid["conditioning_status"], "PASS");

    // Keep the stored addition and reconstructed subtraction consistent.
    // The error reduces the cross-backend difference and stays inside the
    // sensitivity envelope, but it violates the independent per-side reference.
    let corrupt = b.tensors[&updated].values[0] - 1e-4;
    let old_parameter = b.tensors[&weight].values[0];
    b.tensors.get_mut(&updated).unwrap().values[0] = corrupt;
    b.tensors.get_mut(&update).unwrap().values[0] = corrupt - old_parameter;
    let invalid = adam_policy::evaluate(&a, &b, None).unwrap();
    assert_eq!(invalid["conditioning_status"], "PASS");
    assert_eq!(invalid["fp64_reference_status"], "FAIL");
    assert_eq!(invalid["status"], "FAIL");
    let wrong_direction = old_parameter - b.tensors[&update].values[0];
    b.tensors.get_mut(&updated).unwrap().values[0] = wrong_direction;
    b.tensors.get_mut(&update).unwrap().values[0] = wrong_direction - old_parameter;
    rejects(&a, &b);
}
