use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
    process::{Command, Output},
    time::{SystemTime, UNIX_EPOCH},
};

struct TestDir(PathBuf);
impl Drop for TestDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn run(executable: &str, args: &[&Path]) -> Output {
    Command::new(executable).args(args).output().unwrap()
}

fn success(output: Output) {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn same_checkpoint_forward_enforces_identity_and_exact_greedy_ids() {
    let root = TestDir(std::env::temp_dir().join(format!(
        "mj-forward-{}-{}", std::process::id(),
        SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos(),
    )));
    fs::create_dir(&root.0).unwrap();
    let cli = env!("CARGO_BIN_EXE_validate_parity");
    let train = env!("CARGO_BIN_EXE_train_lm");
    let fixture = root.0.join("fixture");
    success(run(cli, &[Path::new("fixture"), &fixture]));
    let output = root.0.join("train");
    success(run(
        train,
        &[
            Path::new("--dataset"),
            &fixture.join("corpus"),
            Path::new("--resume"),
            &fixture.join("initial"),
            Path::new("--output-dir"),
            &output,
            Path::new("--max-steps"),
            Path::new("1"),
        ],
    ));
    let updated = output.join("step_000001");
    let reference = root.0.join("reference.json");
    let candidate = root.0.join("candidate.json");
    for artifact in [&reference, &candidate] {
        success(run(
            cli,
            &[
                Path::new("forward"),
                &fixture,
                Path::new("cpu"),
                Path::new("0"),
                &updated,
                artifact,
            ],
        ));
    }
    let compare = |tag: &str| {
        let report = root.0.join(format!("{tag}.json"));
        let csv = root.0.join(format!("{tag}.csv"));
        let execution = run(
            cli,
            &[
                Path::new("compare-forward"),
                &reference,
                &candidate,
                &report,
                &csv,
            ],
        );
        let evidence: Value = serde_json::from_reader(fs::File::open(report).unwrap()).unwrap();
        (execution, evidence)
    };

    let (execution, result) = compare("pass");
    success(execution);
    assert_eq!(result["status"], "PASS");
    assert_eq!(result["greedy_match"], true);
    let mut altered: Value = serde_json::from_reader(fs::File::open(&candidate).unwrap()).unwrap();
    let original = altered["greedy_ids"][0].as_u64().unwrap();
    let vocab = altered["identity"]["model_config"]["vocab_size"]
        .as_u64()
        .unwrap();
    altered["greedy_ids"][0] = ((original + 1) % vocab).into();
    fs::write(&candidate, serde_json::to_vec(&altered).unwrap()).unwrap();
    let (execution, result) = compare("greedy");
    assert!(!execution.status.success());
    assert_eq!(result["failure_kind"], "strict_numerical");
    assert_eq!(result["greedy_match"], false);

    altered["greedy_ids"][0] = original.into();
    altered["identity"]["checkpoint_files"]["model.bpk"] = "a".repeat(64).into();
    fs::write(&candidate, serde_json::to_vec(&altered).unwrap()).unwrap();
    let (execution, result) = compare("identity");
    assert!(!execution.status.success());
    assert_eq!(result["failure_kind"], "structural");
}
