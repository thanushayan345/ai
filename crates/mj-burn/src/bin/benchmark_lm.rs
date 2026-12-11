mod common;

use burn::prelude::*;
use common::{CliResult, Options};
use mj_burn::{
    causal_language_model_loss, device_for_kind, load_checkpoint_tokenizer,
    read_language_model_checkpoint_metadata, LanguageModelInference, LanguageModelTrainer,
    Transformer,
};
use mj_dataset::NextTokenBatch;
use serde_json::{json, Value};
use std::{
    fs::{self, File},
    io::Write,
    path::Path,
    process::Command,
    time::Instant,
};

const HELP:&str="benchmark_lm --fixture DIR --mode train|eval|infer --output-dir NEW_DIR [--backend cpu|cuda] [--gpu-index N] [--batch-size 1|2|4] [--sequence-length N] [--warmup N] [--iterations N] [--repeats N]. Inference uses one fixed full-length prompt per batch row and generates up to four tokens.";
fn main() -> std::process::ExitCode {
    common::entry(HELP, run)
}

fn stats(mut values: Vec<f64>) -> Value {
    if values.is_empty() {
        return Value::Null;
    }
    values.sort_by(f64::total_cmp);
    let n = values.len();
    let mean = values.iter().sum::<f64>() / n as f64;
    let sd = (n > 1)
        .then(|| (values.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1) as f64).sqrt());
    json!({"mean":mean,"median":(values[(n-1)/2]+values[n/2])/2.0,"minimum":values[0],"maximum":values[n-1],"sample_standard_deviation":sd})
}

#[derive(Default)]
struct Observation {
    tokens: usize,
    loss: Option<f64>,
    first: Option<f64>,
    stops: Vec<&'static str>,
}

fn run(args: Vec<String>) -> CliResult<()> {
    let o = Options::parse(
        args,
        &[
            "--fixture",
            "--mode",
            "--output-dir",
            "--batch-size",
            "--sequence-length",
            "--warmup",
            "--iterations",
            "--repeats",
        ],
        &[],
    )?;
    let kind = o.backend()?;
    let mode = o.required("--mode")?;
    let b: usize = o.optional("--batch-size")?.unwrap_or(1);
    let seq: usize = o.optional("--sequence-length")?.unwrap_or(16);
    let warm: usize = o.optional("--warmup")?.unwrap_or(2);
    let it: usize = o.optional("--iterations")?.unwrap_or(5);
    let repeats: usize = o.optional("--repeats")?.unwrap_or(3);
    if !matches!(mode, "train" | "eval" | "infer")
        || ![1, 2, 4].contains(&b)
        || seq == 0
        || it == 0
        || repeats == 0
        || warm > 50
        || it > 100
        || repeats > 20
    {
        return Err("invalid mode or bounded benchmark dimensions (see --help)".into());
    }
    let fixture = Path::new(o.required("--fixture")?);
    let cp = fixture.join("initial");
    let manifest = mj_burn::validation::fixture::verify(fixture)?;
    let fingerprint = manifest["fixture_fingerprint"]
        .as_str()
        .ok_or("missing fixture fingerprint")?;
    let meta = read_language_model_checkpoint_metadata(&cp)?;
    if seq > meta.model.max_seq_len {
        return Err("sequence length exceeds checkpoint context".into());
    }
    let tokenizer = load_checkpoint_tokenizer(&cp)?;
    let corpus = fs::read_to_string(fixture.join(if mode == "train" {
        "train.txt"
    } else {
        "validation.txt"
    }))?;
    let ids = tokenizer.encode(&corpus);
    let windows: Vec<_> = ids.windows(seq + 1).step_by(seq).collect();
    if windows.len() < b {
        return Err("fixture contains too few full windows".into());
    }
    let batches: Vec<_> = windows
        .chunks_exact(b)
        .map(|rows| NextTokenBatch {
            input: rows.iter().map(|x| x[..seq].to_vec()).collect(),
            target: rows.iter().map(|x| x[1..].to_vec()).collect(),
        })
        .collect();
    if batches
        .iter()
        .flat_map(|x| x.target.iter().flatten())
        .any(|id| *id == tokenizer.special_tokens().pad())
    {
        return Err("fixture full windows unexpectedly contain padding".into());
    }
    let out = Path::new(o.required("--output-dir")?);
    fs::create_dir(out)?;
    let source = Command::new("git").args(["rev-parse", "HEAD"]).output()?;
    if !source.status.success() {
        return Err("cannot identify source commit".into());
    }
    let commit = String::from_utf8(source.stdout)?;
    let commit = commit.trim();
    let backend = o.get("--backend").unwrap_or("cpu");
    let mut rows = vec![];
    for repeat in 0..repeats {
        let mut row = json!({"schema_version":1,"source_commit":commit,"run_id":out.file_name().and_then(|x|x.to_str()),"backend":backend,"device":format!("{kind:?}"),"build_profile":if cfg!(debug_assertions){"debug"}else{"release"},"precision":"f32","timing_scope":"synchronized_model_step_v1","mode":mode,"fixture_fingerprint":fingerprint,"batch_size":b,"sequence_length":seq,"warmup_iterations":warm,"measured_iterations":it,"repeat_index":repeat,"seed":42,"peak_process_rss_kib":null,"min_available_host_ram_kib":null,"peak_sampled_device_vram_mib":null,"peak_sampled_process_vram_mib":null,"elapsed_seconds":null,"tokens_per_second":null,"valid_tokens":null,"steps_per_second":null,"mean_step_seconds":null,"error":null});
        let result = (|| -> CliResult<()> {
            let load = Instant::now();
            let device = device_for_kind(kind)?;
            let device = if mode == "train" {
                device.autodiff()
            } else {
                device
            };
            device.seed(42);
            let mut step: Box<dyn FnMut(usize) -> CliResult<Observation>> = if mode == "train" {
                let model = Transformer::new(meta.model, &device)?;
                let (mut trainer, _) = LanguageModelTrainer::new(model, meta.config)?
                    .load_checkpoint_with_artifact(&cp)?;
                row["model_parameters"] = json!(trainer.model().num_params());
                let batches = &batches;
                Box::new(move |i| {
                    let (loss, tokens) = trainer.train_batch(&batches[i % batches.len()])?;
                    Ok(Observation {
                        tokens,
                        loss: Some(loss),
                        ..Default::default()
                    })
                })
            } else {
                let model = LanguageModelInference::load_on_device(&cp, &device)?;
                row["model_parameters"] = json!(model.model().num_params());
                if mode == "eval" {
                    let device = device.clone();
                    let batches = &batches;
                    Box::new(move |i| {
                        let x = &batches[i % batches.len()];
                        let tensor = |v: &Vec<Vec<u32>>| {
                            Tensor::<2, Int>::from_data(
                                TensorData::new(
                                    v.iter().flatten().map(|x| *x as i64).collect(),
                                    [b, seq],
                                ),
                                &device,
                            )
                        };
                        let loss = causal_language_model_loss(
                            model.model().forward(tensor(&x.input))?,
                            tensor(&x.target),
                        )?
                        .into_scalar::<f32>() as f64;
                        Ok(Observation {
                            tokens: b * seq,
                            loss: Some(loss),
                            ..Default::default()
                        })
                    })
                } else {
                    let prompts = batches[0].input.clone();
                    let eos = tokenizer.special_tokens().eos();
                    let device = device.clone();
                    row["prompt_tokens_per_sequence"] = json!(seq);
                    row["max_new_tokens"] = json!(4);
                    row["prompt_token_ids"] = json!(&prompts);
                    Box::new(move |_| {
                        let mut ids = prompts.clone();
                        let start = Instant::now();
                        let mut obs = Observation::default();
                        let mut done = vec![false; b];
                        for _ in 0..4 {
                            let data = ids
                                .iter()
                                .flat_map(|r| r[r.len() - seq..].iter().map(|x| *x as i64))
                                .collect();
                            let input = Tensor::<2, Int>::from_data(
                                TensorData::new(data, [b, seq]),
                                &device,
                            );
                            let logits = model.model().forward(input)?;
                            let vocab = logits.dims()[2];
                            let last = logits
                                .slice([0..b, seq - 1..seq, 0..vocab])
                                .try_into_vec_as::<f32>()?;
                            for (i, logit) in last.chunks_exact(vocab).enumerate() {
                                if done[i] {
                                    continue;
                                }
                                if logit.iter().any(|x| !x.is_finite()) {
                                    return Err("non-finite decode logits".into());
                                }
                                let mut best = 0;
                                for j in 1..vocab {
                                    if logit[j] > logit[best] {
                                        best = j
                                    }
                                }
                                ids[i].push(best as u32);
                                obs.tokens += 1;
                                done[i] = best as u32 == eos;
                            }
                            obs.first
                                .get_or_insert_with(|| start.elapsed().as_secs_f64());
                            if done.iter().all(|x| *x) {
                                break;
                            }
                        }
                        obs.stops = done
                            .iter()
                            .map(|x| if *x { "eos" } else { "token_limit" })
                            .collect();
                        Ok(obs)
                    })
                }
            };
            device.sync()?;
            row["setup_seconds"] = json!(load.elapsed().as_secs_f64());
            let mut elapsed = 0.;
            let mut tokens = 0;
            let mut losses = 0.;
            let mut first = vec![];
            let mut stops = vec![];
            let mut rates = vec![];
            let mut warming = 0.;
            for i in 0..warm + it {
                device.sync()?;
                let start = Instant::now();
                let observation = step(i)?;
                device.sync()?;
                let seconds = start.elapsed().as_secs_f64();
                if i == 0 {
                    row["first_step_seconds"] = json!(seconds)
                }
                if observation.loss.is_some_and(|loss| !loss.is_finite()) {
                    return Err("non-finite model loss".into());
                }
                if i < warm {
                    warming += seconds;
                    continue;
                }
                elapsed += seconds;
                tokens += observation.tokens;
                losses += observation.loss.unwrap_or(0.) * observation.tokens as f64;
                first.extend(observation.first);
                stops.extend(observation.stops);
                rates.push(observation.tokens as f64 / seconds);
            }
            row["warmup_seconds"] = json!(warming);
            row["elapsed_seconds"] = json!(elapsed);
            row["valid_tokens"] = json!(tokens);
            row["tokens_per_second"] = json!(tokens as f64 / elapsed);
            row["steps_per_second"] = json!(it as f64 / elapsed);
            row["mean_step_seconds"] = json!(elapsed / it as f64);
            row["step_token_throughput"] = stats(rates);
            if mode == "infer" {
                row["generated_tokens"] = json!(tokens);
                row["time_to_first_token_seconds"] = json!(first);
                row["stop_reasons"] = json!(stops)
            } else {
                let loss = losses / tokens as f64;
                row["loss"] = json!(loss);
                row["batches"] = json!(it);
                if mode == "eval" {
                    row["perplexity"] = json!(loss.exp())
                }
            }
            Ok(())
        })();
        match result {
            Ok(()) => row["status"] = json!("PASS"),
            Err(e) => {
                row["status"] = json!("FAIL");
                row["error"] = json!(e.to_string())
            }
        }
        rows.push(row);
    }
    write_report(out, commit, fingerprint, &rows)
}

fn write_report(out: &Path, commit: &str, fingerprint: &str, rows: &[Value]) -> CliResult<()> {
    let repeats = rows.len();
    let rates: Vec<_> = rows
        .iter()
        .filter_map(|x| x["tokens_per_second"].as_f64())
        .collect();
    let ok = rates.len();
    let status = if ok == repeats { "PASS" } else { "FAIL" };
    let report = json!({"schema_version":1,"status":status,"source_revision":commit,"fixture_fingerprint":fingerprint,"repetitions":rows,"aggregate":{"successful_repetitions":ok,"failed_repetitions":repeats-ok,"tokens_per_second":stats(rates)}});
    serde_json::to_writer_pretty(File::create_new(out.join("benchmark.json"))?, &report)?;
    let keys: std::collections::BTreeSet<_> = rows
        .iter()
        .flat_map(|r| r.as_object().unwrap().keys().map(String::as_str))
        .collect();
    let mut csv = File::create_new(out.join("benchmark.csv"))?;
    writeln!(
        csv,
        "{}",
        keys.iter().copied().collect::<Vec<_>>().join(",")
    )?;
    for row in rows.iter() {
        writeln!(
            csv,
            "{}",
            keys.iter()
                .map(|k| mj_burn::training_run::csv_value(&row[*k]))
                .collect::<Vec<_>>()
                .join(",")
        )?
    }
    if ok != repeats {
        return Err("benchmark repetitions failed; see benchmark.json".into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn report_preserves_failed_repetitions_and_null_metrics() {
        let dir = std::env::temp_dir().join(format!(
            "benchmark-report-test-{}-{:?}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        fs::create_dir(&dir).unwrap();
        let rows = [
            json!({"status":"PASS","tokens_per_second":2.0,"vram":null}),
            json!({"status":"FAIL","tokens_per_second":null,"error":"example, error"}),
        ];
        assert!(write_report(&dir, "commit", "fingerprint", &rows).is_err());
        let report: Value =
            serde_json::from_reader(File::open(dir.join("benchmark.json")).unwrap()).unwrap();
        assert_eq!(report["aggregate"]["successful_repetitions"], 1);
        assert_eq!(report["aggregate"]["failed_repetitions"], 1);
        assert_eq!(report["repetitions"], json!(rows));
        assert_eq!(report["status"], "FAIL");
        assert_eq!(report["schema_version"], 1);
        let csv = fs::read_to_string(dir.join("benchmark.csv")).unwrap();
        assert_eq!(csv.lines().count(), 3);
        assert!(csv.contains("\"example, error\""));
        fs::remove_dir_all(dir).unwrap();
    }
    #[test]
    fn stats_account_for_even_and_single_samples() {
        let s = stats(vec![4., 2.]);
        assert_eq!(s["median"], 3.);
        assert_eq!(s["minimum"], 2.);
        assert!(stats(vec![2.])["sample_standard_deviation"].is_null());
        assert!(stats(vec![]).is_null());
    }
}
