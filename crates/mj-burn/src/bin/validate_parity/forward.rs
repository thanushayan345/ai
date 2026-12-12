use burn::prelude::*;
use mj_burn::{
    device_for_kind, evaluate_language_model_logits, read_language_model_checkpoint_metadata,
    validation::{
        fixture,
        numeric::{compare, Array},
        Result,
    },
    BackendKind, LanguageModelInference,
};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::{
    collections::BTreeMap,
    fs,
    io::{BufWriter, Write},
    path::Path,
    process::Command,
};

const ATOL: f64 = 1e-5;
const RTOL: f64 = 1e-4;

#[derive(Deserialize, Serialize)]
struct Snapshot {
    identity: Value,
    backend: String,
    device: String,
    tensors: BTreeMap<String, Array>,
    greedy_ids: Vec<u32>,
    greedy_margins: Vec<f32>,
}

fn checkpoint_files(root: &Path, dir: &Path, files: &mut BTreeMap<String, String>) -> Result<()> {
    for entry in fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        let kind = entry.file_type()?;
        if kind.is_dir() {
            checkpoint_files(root, &path, files)?;
        } else if kind.is_file() {
            let name = path
                .strip_prefix(root)?
                .to_str()
                .ok_or("non-UTF-8 checkpoint path")?;
            files.insert(name.to_owned(), fixture::digest(&fs::read(path)?));
        } else {
            return Err("checkpoint contains a non-regular artifact".into());
        }
    }
    Ok(())
}

fn checkpoint_identity(checkpoint: &Path) -> Result<BTreeMap<String, String>> {
    let mut files = BTreeMap::new();
    checkpoint_files(checkpoint, checkpoint, &mut files)?;
    if files.is_empty() {
        return Err("empty checkpoint identity".into());
    }
    Ok(files)
}

fn tensor(rows: &[Vec<u32>], device: &Device) -> Tensor<2, Int> {
    let values = rows.iter().flatten().map(|&id| i64::from(id)).collect();
    Tensor::from_data(TensorData::new(values, [rows.len(), rows[0].len()]), device)
}

fn forward_case(
    inference: &LanguageModelInference,
    input_ids: &[Vec<u32>],
    targets: &[Vec<u32>],
    device: &Device,
    name: &str,
    arrays: &mut BTreeMap<String, Array>,
) -> Result<usize> {
    let logits = inference.model().forward(tensor(input_ids, device))?;
    let shape = logits.dims().to_vec();
    let values = logits.clone().try_into_vec_as::<f32>()?;
    let metrics = evaluate_language_model_logits(logits, tensor(targets, device))?;
    if metrics.tokens != targets.iter().map(Vec::len).sum::<usize>() {
        return Err("unexpected validation token count".into());
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err("non-finite validation logits".into());
    }
    arrays.insert(format!("{name}.logits"), Array { shape, values });
    for (field, value) in [
        ("mean_loss", metrics.mean_loss),
        (
            "perplexity",
            metrics.perplexity.ok_or("no evaluation perplexity")?,
        ),
        ("token_accuracy", metrics.token_accuracy),
    ] {
        let value = value as f32;
        if !value.is_finite() {
            return Err(format!("non-finite {name}.{field}").into());
        }
        arrays.insert(
            format!("{name}.{field}"),
            Array {
                shape: vec![1],
                values: vec![value],
            },
        );
    }
    Ok(metrics.tokens)
}

fn mask(length: usize) -> Vec<Vec<bool>> {
    (0..length)
        .map(|query| (0..length).map(|key| key > query).collect())
        .collect()
}

pub fn capture(dir: &Path, kind: BackendKind, checkpoint: &Path, path: &Path) -> Result<()> {
    let fixture_manifest = fixture::verify(dir)?;
    let original = read_language_model_checkpoint_metadata(dir.join("initial"))?;
    let meta = read_language_model_checkpoint_metadata(checkpoint)?;
    if meta.steps != 1
        || meta.model != original.model
        || meta.config != original.config
        || meta.tokenizer != original.tokenizer
        || meta.model.dropout != 0.
    {
        return Err("expected a compatible one-step updated fixture checkpoint".into());
    }
    let checkpoint_files = checkpoint_identity(checkpoint)?;
    let device = device_for_kind(kind)?;
    let inference = LanguageModelInference::load_on_device(checkpoint, &device)?;
    let tokenizer = inference.tokenizer();
    let batch = fixture::batch(dir, tokenizer)?;
    let corpus = fixture::corpus(dir)?;
    let documents = corpus.documents_for(mj_dataset::ThreeWaySplit::Validation);
    let ids = tokenizer.encode(documents.first().ok_or("missing held-out document")?.text());
    let end = ids.len().min(meta.model.max_seq_len + 1);
    if end < 2 {
        return Err("held-out batch is empty".into());
    }
    let held_input = vec![ids[..end - 1].to_vec()];
    let held_targets = vec![ids[1..end].to_vec()];
    let mut arrays = BTreeMap::new();
    let train_count = forward_case(
        &inference,
        &batch.input,
        &batch.target,
        &device,
        "fixed",
        &mut arrays,
    )?;
    let held_count = forward_case(
        &inference,
        &held_input,
        &held_targets,
        &device,
        "held_out",
        &mut arrays,
    )?;
    let mut prompt = inference.encode_prompt("Hello", Some(true))?;
    let prompt_ids = prompt.clone();
    let mut generated = Vec::new();
    let mut margins = Vec::new();
    for _ in 0..2 {
        let logits = inference.next_token_logits(&prompt)?;
        if logits.iter().any(|value| !value.is_finite()) || logits.len() < 2 {
            return Err("invalid greedy logits".into());
        }
        let mut ranked: Vec<_> = logits.iter().copied().enumerate().collect();
        ranked.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .expect("finite logits")
                .then(a.0.cmp(&b.0))
        });
        let id = ranked[0].0 as u32;
        generated.push(id);
        margins.push(ranked[0].1 - ranked[1].1);
        prompt.push(id);
    }
    let revision = Command::new("git").args(["rev-parse", "HEAD"]).output()?;
    if !revision.status.success() {
        return Err("cannot identify source revision".into());
    }
    if checkpoint_files != checkpoint_identity(checkpoint)? {
        return Err("checkpoint changed during forward capture".into());
    }
    let identity = json!({
        "schema_version":1, "source_revision":String::from_utf8(revision.stdout)?.trim(),
        "fixture_fingerprint":fixture_manifest["fixture_fingerprint"],
        "checkpoint_files":checkpoint_files, "checkpoint_step": meta.steps,
        "model_config":{"vocab_size":meta.model.vocab_size,"d_model":meta.model.d_model,
                        "n_layers":meta.model.n_layers,"n_heads":meta.model.n_heads,
                        "d_ff":meta.model.d_ff,"max_seq_len":meta.model.max_seq_len,
                        "dropout":meta.model.dropout},
        "tokenizer_artifact_sha256":checkpoint_files["tokenizer/artifact.txt"],
        "fixed":{"input_ids":batch.input,"target_ids":batch.target,"token_count":train_count,
                 "attention_blocked":mask(batch.input[0].len()),
                 "padding_mask":vec![vec![false;batch.input[0].len()];batch.input.len()]},
        "held_out":{"input_ids":held_input,"target_ids":held_targets,"token_count":held_count,
                    "attention_blocked":mask(end-1),"padding_mask":vec![vec![false;end-1]]},
        "greedy_prompt_ids":prompt_ids
    });
    let snapshot = Snapshot {
        identity,
        backend: format!("{kind:?}"),
        device: format!("{device:?}"),
        tensors: arrays,
        greedy_ids: generated,
        greedy_margins: margins,
    };
    let mut output = BufWriter::new(fs::File::create_new(path)?);
    serde_json::to_writer(&mut output, &snapshot)?;
    output.flush()?;
    Ok(())
}

fn validate(snapshot: &Snapshot) -> Result<()> {
    let identity = &snapshot.identity;
    for field in [
        "source_revision",
        "fixture_fingerprint",
        "tokenizer_artifact_sha256",
    ] {
        if identity[field].as_str().is_none_or(str::is_empty) {
            return Err(format!("missing {field}").into());
        }
    }
    let files = identity["checkpoint_files"]
        .as_object()
        .ok_or("missing checkpoint checksums")?;
    if [
        "model.bpk",
        "optimizer.bpk",
        "metadata.txt",
        "tokenizer/artifact.txt",
    ]
    .iter()
    .any(|key| {
        files.get(*key).and_then(Value::as_str).is_none_or(|hash| {
            hash.len() != 64 || !hash.bytes().all(|byte| byte.is_ascii_hexdigit())
        })
    }) || files["tokenizer/artifact.txt"] != identity["tokenizer_artifact_sha256"]
        || identity["schema_version"] != 1
        || identity["checkpoint_step"] != 1
        || snapshot.greedy_ids.len() != 2
        || snapshot.greedy_margins.len() != 2
        || snapshot
            .greedy_margins
            .iter()
            .any(|v| !v.is_finite() || *v < 0.)
        || snapshot.backend.is_empty()
        || snapshot.device.is_empty()
        || snapshot.tensors.len() != 8
    {
        return Err("invalid checkpoint forward evidence".into());
    }
    let vocab: usize = serde_json::from_value(identity["model_config"]["vocab_size"].clone())?;
    if vocab == 0
        || snapshot.greedy_ids.iter().any(|&id| id as usize >= vocab)
        || identity["greedy_prompt_ids"]
            .as_array()
            .is_none_or(Vec::is_empty)
    {
        return Err("invalid model vocabulary or greedy IDs".into());
    }
    for name in ["fixed", "held_out"] {
        let metadata = &identity[name];
        let inputs: Vec<Vec<u32>> = serde_json::from_value(metadata["input_ids"].clone())?;
        let targets: Vec<Vec<u32>> = serde_json::from_value(metadata["target_ids"].clone())?;
        let length = inputs.first().ok_or("missing input IDs")?.len();
        if length == 0
            || inputs.len() != targets.len()
            || metadata["token_count"] != inputs.len() * length
            || metadata["attention_blocked"] != json!(mask(length))
            || metadata["padding_mask"] != json!(vec![vec![false; length]; inputs.len()])
            || inputs
                .iter()
                .chain(&targets)
                .any(|row| row.len() != length || row.iter().any(|&id| id as usize >= vocab))
        {
            return Err(format!("invalid {name} fixture inputs").into());
        }
        for (field, shape) in [
            ("logits", vec![inputs.len(), length, vocab]),
            ("mean_loss", vec![1]),
            ("perplexity", vec![1]),
            ("token_accuracy", vec![1]),
        ] {
            let array = snapshot
                .tensors
                .get(&format!("{name}.{field}"))
                .ok_or("missing forward tensor")?;
            if array.shape != shape || array.values.iter().any(|value| !value.is_finite()) {
                return Err(format!("invalid {name}.{field} tensor").into());
            }
        }
    }
    Ok(())
}

pub fn report(reference: &Path, candidate: &Path, json_path: &Path, csv_path: &Path) -> Result<()> {
    let a: Snapshot = serde_json::from_reader(fs::File::open(reference)?)?;
    let b: Snapshot = serde_json::from_reader(fs::File::open(candidate)?)?;
    let checks = (|| -> Result<_> {
        validate(&a)?;
        validate(&b)?;
        if a.identity != b.identity {
            return Err("incompatible checkpoint, model, tokenizer, or input identity".into());
        }
        a.tensors
            .iter()
            .map(|(name, array)| Ok(compare(name, array, &b.tensors[name], ATOL, RTOL)?))
            .collect::<Result<Vec<_>>>()
    })();
    let same_greedy = a.greedy_ids == b.greedy_ids;
    let passed = checks
        .as_ref()
        .is_ok_and(|rows| rows.iter().all(|row| row.passed))
        && same_greedy;
    let failure_kind = if checks.is_err() {
        Some("structural")
    } else if !passed {
        Some("strict_numerical")
    } else {
        None
    };
    let document = json!({
        "schema_version":1, "validation_policy_version":1,
        "status":if passed {"PASS"} else {"FAIL"},
        "failure_kind":failure_kind, "reason":checks.as_ref().err().map(ToString::to_string),
        "source_revision":a.identity["source_revision"], "fixture_fingerprint":a.identity["fixture_fingerprint"],
        "checkpoint_files":a.identity["checkpoint_files"], "atol":ATOL, "rtol":RTOL,
        "reference_backend":a.backend, "candidate_backend":b.backend,
        "reference_greedy_ids":a.greedy_ids,"candidate_greedy_ids":b.greedy_ids,
        "reference_greedy_margins":a.greedy_margins,"candidate_greedy_margins":b.greedy_margins,
        "greedy_match":same_greedy, "results":checks.as_ref().ok()
    });
    serde_json::to_writer_pretty(fs::File::create_new(json_path)?, &document)?;
    let mut csv = BufWriter::new(fs::File::create_new(csv_path)?);
    writeln!(
        csv,
        "name,elements,maximum_absolute,maximum_relative,outside,passed"
    )?;
    if let Ok(rows) = &checks {
        for row in rows {
            writeln!(
                csv,
                "{},{},{},{},{},{}",
                row.name,
                row.elements,
                row.max_absolute,
                row.max_relative
                    .map(|value| value.to_string())
                    .unwrap_or_default(),
                row.outside,
                row.passed
            )?;
        }
    }
    writeln!(
        csv,
        "greedy_ids,2,,,{},{}",
        a.greedy_ids
            .iter()
            .zip(b.greedy_ids)
            .filter(|(a, b)| **a != *b)
            .count(),
        same_greedy
    )?;
    csv.flush()?;
    if !passed {
        return Err("same-checkpoint forward comparison failed; see report".into());
    }
    Ok(())
}
