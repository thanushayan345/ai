use mj_burn::{
    BackendKind,
    validation::{fixture, parity},
};
use std::{
    fs,
    path::PathBuf,
    time::{SystemTime, UNIX_EPOCH},
};
struct Temporary(PathBuf);
impl Temporary {
    fn new() -> Self {
        let p = std::env::temp_dir().join(format!(
            "mj-parity-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&p).unwrap();
        Self(p)
    }
}
impl Drop for Temporary {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}
#[test]
fn cpu_forward_backward_and_optimizer_snapshots_detect_perturbations() {
    let tmp = Temporary::new();
    let root = tmp.0.join("fixture");
    fixture::create(&root).unwrap();
    let cp = root.join("initial");
    let a = parity::snapshot(&root, BackendKind::Cpu, &cp).unwrap();
    let mut b = parity::snapshot(&root, BackendKind::Cpu, &cp).unwrap();
    let compare = |b: &parity::Snapshot| {
        parity::report(
            &a,
            b,
            &tmp.0.join("report.json"),
            &tmp.0.join("report.csv"),
            1e-5,
            1e-4,
        )
    };
    compare(&b).unwrap();
    for prefix in ["gradient.", "update.", "updated_adam."] {
        let key = b
            .tensors
            .keys()
            .find(|k| k.starts_with(prefix))
            .unwrap()
            .clone();
        let old = b.tensors[&key].values[0];
        b.tensors.get_mut(&key).unwrap().values[0] += 1.;
        assert!(compare(&b).is_err());
        b.tensors.get_mut(&key).unwrap().values[0] = old;
    }
    for key in ["fixture_fingerprint", "tokenizer_fingerprint", "model"] {
        let old = b.metadata[key].take();
        b.metadata[key] = "different".into();
        assert!(compare(&b).is_err());
        b.metadata[key] = old;
    }
    let old = b.tensors.remove("forward.logits").unwrap();
    assert!(compare(&b).is_err());
    b.tensors.insert("forward.logits".into(), old.clone());
    b.tensors.insert("extra".into(), old);
    assert!(compare(&b).is_err());
    let corrupt = tmp.0.join("bad.json");
    fs::write(&corrupt, b"{").unwrap();
    assert!(parity::load(&corrupt).is_err());
}
#[test]
fn continuous_and_resumed_tensors_agree() {
    let tmp = Temporary::new();
    let fixture = tmp.0.join("fixture");
    fixture::create(&fixture).unwrap();
    let out = tmp.0.join("resume");
    let status = std::process::Command::new(env!("CARGO_BIN_EXE_validate_resume"))
        .arg(&fixture)
        .args(["cpu", "0"])
        .arg(&out)
        .status()
        .unwrap();
    assert!(status.success());
    let report: serde_json::Value =
        serde_json::from_slice(&fs::read(out.join("report.json")).unwrap()).unwrap();
    assert_eq!(report["status"], "PASS");
}
