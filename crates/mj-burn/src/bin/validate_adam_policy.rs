use mj_burn::validation::{adam_policy, parity, Result};
use serde_json::json;
use std::{
    fs::File,
    io::{BufWriter, Write},
    path::Path,
};

fn write_report(path: &Path, report: &serde_json::Value) -> Result<()> {
    let mut writer = BufWriter::new(File::create_new(path)?);
    serde_json::to_writer_pretty(&mut writer, report)?;
    writer.flush()?;
    Ok(())
}

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    let report = match args.as_slice() {
        [action, reference, candidate, output, elements] if action == "compare" => {
            let mut csv = BufWriter::new(File::create_new(elements)?);
            let result = (|| {
                let a = parity::load(reference.as_ref())?;
                let b = parity::load(candidate.as_ref())?;
                if a.metadata["checkpoint_step"] != 0 || b.metadata["checkpoint_step"] != 0 {
                    return Err("first-step comparison requires checkpoint_step 0".into());
                }
                adam_policy::evaluate(&a, &b, Some(&mut csv))
            })();
            csv.flush()?;
            let report = match result {
                Ok(report) => report,
                Err(error) => json!({"schema_version":2,"validation_policy_version":adam_policy::POLICY_VERSION,
                    "status":"FAIL","overall_status":"FAIL","structural_status":"FAIL","error":error.to_string()}),
            };
            write_report(output.as_ref(), &report)?;
            report
        }
        [action, fixture, backend, index, output] if action == "multi" => {
            let output = Path::new(output);
            let report = parity::trajectory(fixture.as_ref(), parity::kind(backend, index)?, output)?;
            write_report(&output.join("report.json"), &report)?;
            report
        }
        _ => return Err("expected compare REF CAND REPORT.json ELEMENTS.csv | multi FIXTURE cpu|cuda INDEX NEW_OUTPUT_DIR".into()),
    };
    if report["status"] != "PASS" {
        return Err("Adam validation failed; see JSON evidence".into());
    }
    Ok(())
}
