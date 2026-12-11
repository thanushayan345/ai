use mj_burn::{
    training_device_for_kind,
    training_run::{TrainingControls, TrainingRun, train_on_device},
    validation::{Result, fixture, parity},
};
use serde_json::{Value, json};
use std::{fs, path::Path};

fn main() -> Result<()> {
    let args = std::env::args().skip(1).collect::<Vec<_>>();
    let [dir, backend, index, out] = args.as_slice() else {
        return Err("expected FIXTURE cpu|cuda INDEX NEW_OUTPUT_DIR".into());
    };
    let dir = Path::new(dir);
    fixture::verify(dir)?;
    let kind = parity::kind(backend, index)?;
    let device = training_device_for_kind(kind)?;
    let out = Path::new(out);
    fs::create_dir(out)?;
    let corpus = fixture::corpus(dir)?;
    let run = |name: &str, checkpoint: &Path, steps| -> Result<std::path::PathBuf> {
        let root = out.join(name);
        let mut c = fixture::config();
        c.epochs = 20;
        c.max_steps = Some(steps);
        let report = train_on_device(
            TrainingRun {
                corpus: &corpus,
                config: &c,
                controls: TrainingControls::default(),
                checkpoint_dir: &root,
                metrics_dir: &root,
                resume: Some(checkpoint),
                tokenizer: None,
            },
            &device,
        )?;
        Ok(report.latest_checkpoint)
    };
    let initial = dir.join("initial");
    let a = run("continuous", &initial, 10)?;
    let half = run("first", &initial, 5)?;
    let b = run("resumed", &half, 5)?;
    let state = |p: &Path| -> Result<Value> {
        Ok(serde_json::from_slice(&fs::read(
            p.join("part11-state.json"),
        )?)?)
    };
    let sa = state(&a)?;
    let sb = state(&b)?;
    let sh = state(&half)?;
    if sh["global_step"] != 5 || sa["global_step"] != 10 || sb["global_step"] != 10 {
        return Err("wrong global step".into());
    }
    for field in [
        "completed_epochs",
        "next_batch",
        "epoch_tokens",
        "training_data_fingerprint",
        "sequence_length",
        "stride",
        "batch_size",
        "seed",
    ] {
        if sa[field] != sb[field] {
            return Err(format!("resume state mismatch: {field}").into());
        }
    }
    let ar = parity::snapshot(dir, kind, &a)?;
    let br = parity::snapshot(dir, kind, &b)?;
    fs::write(
        out.join("cursor.json"),
        serde_json::to_vec_pretty(&json!({"continuous":sa,"resumed":sb,"midpoint":sh}))?,
    )?;
    parity::report(
        &ar,
        &br,
        &out.join("report.json"),
        &out.join("report.csv"),
        1e-6,
        1e-6,
    )
}
