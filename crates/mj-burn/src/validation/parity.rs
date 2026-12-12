use super::{
    fixture,
    numeric::{compare, Array},
    Result,
};
use crate::*;
use burn::{
    module::{ModuleVisitor, Param},
    optim::GradientsParams,
    prelude::*,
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

type Arrays = BTreeMap<String, Array>;
#[derive(Serialize, Deserialize)]
pub struct Snapshot {
    pub metadata: Value,
    pub backend: String,
    pub device: String,
    pub tensors: Arrays,
    pub finite_gradient_counts: BTreeMap<String, usize>,
    pub unchanged_parameters: Vec<String>,
}
pub fn kind(name: &str, index: &str) -> Result<BackendKind> {
    let index = index.parse()?;
    match (name, index) {
        ("cpu", 0) => Ok(BackendKind::Cpu),
        ("cuda", i) => Ok(BackendKind::Cuda(i)),
        _ => Err("expected cpu 0 or cuda INDEX".into()),
    }
}
fn command(program: &str, args: &[&str]) -> Result<String> {
    let out = Command::new(program).args(args).output()?;
    if !out.status.success() {
        return Err(format!("{program} failed").into());
    }
    Ok(String::from_utf8(out.stdout)?.trim().into())
}
fn array<const D: usize>(t: Tensor<D>) -> Result<Array> {
    let shape = t.dims().to_vec();
    let values = t.try_into_vec_as::<f32>()?;
    if !values.iter().all(|v| v.is_finite()) {
        return Err("nonfinite snapshot tensor".into());
    }
    Ok(Array { shape, values })
}
struct Capture<'a> {
    path: Vec<String>,
    prefix: &'a str,
    tensors: &'a mut Arrays,
    grads: Option<&'a GradientsParams>,
    ids: BTreeMap<u64, String>,
    error: Option<String>,
}
impl Capture<'_> {
    fn collect<const D: usize>(&mut self, p: &Param<Tensor<D>>) -> Result<()> {
        let name = self.path.join(".");
        if self.ids.insert(p.id.val(), name.clone()).is_some() {
            return Err("duplicate parameter id".into());
        }
        let a = array(p.val())?;
        if let Some(grads) = self.grads {
            let g = array(
                grads
                    .get::<D>(p.id)
                    .ok_or_else(|| format!("missing gradient {name}"))?,
            )?;
            if a.shape != g.shape {
                return Err(format!("gradient shape mismatch {name}").into());
            }
            self.tensors.insert(format!("gradient.{name}"), g);
        }
        if self
            .tensors
            .insert(format!("{}.{name}", self.prefix), a)
            .is_some()
        {
            return Err("duplicate parameter name".into());
        }
        Ok(())
    }
}
impl ModuleVisitor for Capture<'_> {
    fn enter_module(&mut self, name: &str, _: &str) {
        self.path.push(name.into())
    }
    fn exit_module(&mut self, _: &str, _: &str) {
        self.path.pop();
    }
    fn visit_float<const D: usize>(&mut self, p: &Param<Tensor<D>>) {
        if let Err(e) = self.collect(p) {
            self.error = Some(e.to_string())
        }
    }
}
fn capture(
    trainer: &LanguageModelTrainer,
    grads: Option<&GradientsParams>,
    prefix: &str,
    tensors: &mut Arrays,
) -> Result<()> {
    let mut v = Capture {
        path: vec![],
        prefix,
        tensors,
        grads,
        ids: BTreeMap::new(),
        error: None,
    };
    trainer.model().visit(&mut v);
    if let Some(e) = v.error {
        return Err(e.into());
    }
    let ids = v.ids;
    let reader = burn_pack::Reader::from_bytes(trainer.validation_optimizer().into_bytes()?)?;
    let opt_name = |key: &str| -> Result<String> {
        let (id, field) = key.split_once('.').ok_or("malformed optimizer key")?;
        let name = ids
            .get(&id.parse()?)
            .ok_or("optimizer parameter missing from model")?;
        Ok(format!("{prefix}_adam.{name}.{field}"))
    };
    for (key, val) in reader.scalars() {
        let val = usize::try_from(*val).map_err(|_| "invalid Adam integer")?;
        tensors.insert(opt_name(key)?, scalar(val as f32));
    }
    for t in reader.into_tensors()? {
        let (key, dtype, shape, _, bytes) = t.into_parts()?;
        let data = TensorData::from_bytes(bytes, shape, dtype);
        let shape = data.shape().to_vec();
        let values = data.try_to_vec::<f32>()?;
        if !values.iter().all(|v| v.is_finite()) {
            return Err("nonfinite optimizer tensor".into());
        }
        tensors.insert(opt_name(&key)?, Array { shape, values });
    }
    Ok(())
}
fn scalar(value: f32) -> Array {
    Array {
        shape: vec![1],
        values: vec![value],
    }
}
fn ids(rows: &[Vec<u32>], device: &Device) -> Tensor<2, Int> {
    Tensor::from_data(
        TensorData::new(
            rows.iter()
                .flatten()
                .map(|&v| i64::from(v))
                .collect::<Vec<_>>(),
            [rows.len(), rows[0].len()],
        ),
        device,
    )
}
fn forward(
    trainer: &LanguageModelTrainer,
    input: &Tensor<2, Int>,
    target: &Tensor<2, Int>,
    prefix: &str,
    tensors: &mut Arrays,
) -> Result<Tensor<1>> {
    let logits = trainer.model().forward(input.clone())?;
    let report = evaluate_language_model_logits(logits.clone(), target.clone())?;
    tensors.insert(format!("{prefix}.logits"), array(logits.clone())?);
    for (name, v) in [
        ("mean_loss", report.mean_loss),
        (
            "perplexity",
            report.perplexity.ok_or("undefined perplexity")?,
        ),
        ("token_accuracy", report.token_accuracy),
        ("valid_target_tokens", report.tokens as f64),
    ] {
        tensors.insert(format!("{prefix}.{name}"), scalar(v as f32));
    }
    Ok(causal_language_model_loss(logits, target.clone())?)
}
pub fn snapshot(dir: &Path, kind: BackendKind, checkpoint: &Path) -> Result<Snapshot> {
    let fixture = fixture::verify(dir)?;
    let meta = read_language_model_checkpoint_metadata(checkpoint)?;
    let initial = read_language_model_checkpoint_metadata(dir.join("initial"))?;
    if initial.model != meta.model
        || initial.tokenizer != meta.tokenizer
        || initial.config != meta.config
    {
        return Err("incompatible fixture checkpoint".into());
    }
    if meta.steps == 0 {
        for name in [
            "model.bpk",
            "optimizer.bpk",
            "metadata.txt",
            "tokenizer/artifact.txt",
        ] {
            if fixture::digest(&fs::read(checkpoint.join(name))?)
                != fixture["files"][format!("initial/{name}")]
            {
                return Err(format!("step-zero checkpoint checksum mismatch for {name}").into());
            }
        }
    }
    let device = training_device_for_kind(kind)?;
    device.seed(42);
    let (mut trainer, tok) =
        LanguageModelTrainer::new(Transformer::new(meta.model, &device)?, meta.config)?
            .load_checkpoint_with_artifact(checkpoint)?;
    let batch = fixture::batch(dir, &tok)?;
    capture_step(dir, kind, &fixture, &tok, &batch, &device, &mut trainer)
}

fn capture_step(
    dir: &Path,
    kind: BackendKind,
    fixture: &Value,
    tok: &mj_tokenizer::LoadedTokenizer,
    batch: &mj_dataset::NextTokenBatch,
    device: &Device,
    trainer: &mut LanguageModelTrainer,
) -> Result<Snapshot> {
    let previous_step = trainer.steps();
    let config = trainer.config();
    let input = ids(&batch.input, device);
    let target = ids(&batch.target, device);
    let mut tensors = Arrays::new();
    // Keep one held-out document window independent of the optimizer batch.
    let validation = fixture::corpus(dir)?.documents_for(mj_dataset::ThreeWaySplit::Validation);
    let held_ids = tok.encode(
        validation
            .first()
            .ok_or("missing held-out document")?
            .text(),
    );
    let end = held_ids.len().min(17);
    if end < 2 {
        return Err("empty held-out evaluation window".into());
    }
    let held_input = vec![held_ids[..end - 1].to_vec()];
    let held_target = vec![held_ids[1..end].to_vec()];
    let _ = forward(
        trainer,
        &ids(&held_input, device),
        &ids(&held_target, device),
        "held_out",
        &mut tensors,
    )?;
    let loss = forward(trainer, &input, &target, "forward", &mut tensors)?;
    let grads = GradientsParams::from_grads(loss.backward(), trainer.model());
    capture(trainer, Some(&grads), "initial", &mut tensors)?;
    trainer.apply_training_gradients(trainer.model().clone(), grads);
    capture(trainer, None, "updated", &mut tensors)?;
    let _ = forward(trainer, &input, &target, "post_update", &mut tensors)?;
    let mut unchanged_parameters = Vec::new();
    let mut finite_gradient_counts = BTreeMap::new();
    for name in tensors
        .keys()
        .filter_map(|k| k.strip_prefix("gradient.").map(String::from))
        .collect::<Vec<_>>()
    {
        let a = &tensors[&format!("initial.{name}")];
        let b = &tensors[&format!("updated.{name}")];
        let deltas = b
            .values
            .iter()
            .zip(&a.values)
            .map(|(b, a)| b - a)
            .collect::<Vec<_>>();
        if deltas.iter().all(|&v| v == 0.) {
            unchanged_parameters.push(name.clone())
        }
        finite_gradient_counts.insert(
            name.clone(),
            tensors[&format!("gradient.{name}")].values.len(),
        );
        tensors.insert(
            format!("update.{name}"),
            Array {
                shape: a.shape.clone(),
                values: deltas,
            },
        );
    }
    if finite_gradient_counts.is_empty()
        || unchanged_parameters.len() == finite_gradient_counts.len()
    {
        return Err("Adam changed no parameters".into());
    }
    let lm = LanguageModelInference::from_parts(trainer.model().clone(), tok.clone())?;
    let mut greedy = lm.encode_prompt("Hello", Some(true))?;
    let mut generated = vec![];
    for _ in 0..2 {
        let logits = lm.next_token_logits(&greedy)?;
        let id = logits
            .iter()
            .enumerate()
            .reduce(|a, b| if b.1 > a.1 { b } else { a })
            .ok_or("empty logits")?
            .0 as u32;
        greedy.push(id);
        generated.push(id as f32)
    }
    tensors.insert(
        "post_update.greedy_ids".into(),
        Array {
            shape: vec![2],
            values: generated,
        },
    );
    let c = trainer.model().config();
    let model = json!({"vocab_size":c.vocab_size, "d_model":c.d_model,"n_layers":c.n_layers,
        "n_heads":c.n_heads,"d_ff":c.d_ff,"max_seq_len":c.max_seq_len,"dropout":c.dropout});
    let optimizer = json!({"name":"Adam","lr":config.learning_rate,
        "grad_clip_norm":config.grad_clip_norm,"beta1":0.9,"beta2":0.999,"eps":1e-5});
    let attention_blocked = (0..16)
        .map(|query| (0..16).map(|key| key > query).collect::<Vec<_>>())
        .collect::<Vec<_>>();
    let metadata = json!({
        "schema_version":1, "operation":"forward_backward_adam",
        "source_revision":command("git",&["rev-parse","HEAD"])?,
        "precision":"f32","burn":"0.22.1","rustc":command("rustc",&["--version"])?,
        "model":model,"optimizer":optimizer,"seed":42,"batch_size":2,"sequence_length":16,
        "input_shape":input.dims(),"target_shape":target.dims(),"input_ids":batch.input,
        "target_ids":batch.target,"held_out_input_ids":held_input,"held_out_target_ids":held_target,
        "attention_blocked":attention_blocked,"padding_mask":vec![vec![false;16];2],
        "global_step":trainer.steps(),"checkpoint_step":previous_step,
        "fixture_fingerprint":fixture["fixture_fingerprint"],
        "initial_checkpoint_fingerprint":fixture["files"]["initial/model.bpk"],
        "tokenizer_fingerprint":fixture["files"]["initial/tokenizer/artifact.txt"],
        "atol":1e-5,"rtol":1e-4
    });
    Ok(Snapshot {
        metadata,
        backend: format!("{kind:?}"),
        device: format!("{device:?}"),
        tensors,
        finite_gradient_counts,
        unchanged_parameters,
    })
}
/// Capture real successive updates from a fixed validation batch.
pub fn trajectory(dir: &Path, kind: BackendKind, out: &Path) -> Result<Value> {
    let fixture = fixture::verify(dir)?;
    let checkpoint = dir.join("initial");
    let meta = read_language_model_checkpoint_metadata(&checkpoint)?;
    if meta.steps != 0 || meta.model.dropout != 0.0 {
        return Err("trajectory requires the untouched zero-dropout initial checkpoint".into());
    }
    let device = training_device_for_kind(kind)?;
    device.seed(42);
    let (mut trainer, tokenizer) =
        LanguageModelTrainer::new(Transformer::new(meta.model, &device)?, meta.config)?
            .load_checkpoint_with_artifact(&checkpoint)?;
    let batch = fixture::batch(dir, &tokenizer)?;
    fs::create_dir(out)?;
    let mut records = Vec::new();
    for step in 1..=10 {
        if [1, 2, 5, 10].contains(&step) {
            let snapshot = capture_step(
                dir,
                kind,
                &fixture,
                &tokenizer,
                &batch,
                &device,
                &mut trainer,
            )?;
            save(&out.join(format!("step-{step:02}.json")), &snapshot)?;
            let report = super::adam_policy::evaluate(&snapshot, &snapshot, None)?;
            records.push(report);
        } else {
            trainer.train_batch(&batch)?;
        }
    }
    let passed = records.iter().all(|report| report["status"] == "PASS");
    Ok(
        json!({"schema_version":2, "validation_policy_version":super::adam_policy::POLICY_VERSION,
        "source_revision":command("git",&["rev-parse","HEAD"])?, "fixture_fingerprint":fixture["fixture_fingerprint"],
        "backend":format!("{kind:?}"),"status":if passed {"PASS"}else{"FAIL"},
        "operation":"fixed-batch-local-recurrence", "steps":records,
        "free_running_cross_backend_status":"NOT_RUN"}),
    )
}
pub fn save(path: &Path, s: &Snapshot) -> Result<()> {
    let mut out = BufWriter::new(fs::File::create_new(path)?);
    serde_json::to_writer(&mut out, s)?;
    out.flush()?;
    Ok(())
}
pub fn load(path: &Path) -> Result<Snapshot> {
    Ok(serde_json::from_slice(&fs::read(path)?)?)
}
impl Snapshot {
    pub(crate) fn validate(&self) -> Result<()> {
        let m = &self.metadata;
        for field in [
            "source_revision",
            "fixture_fingerprint",
            "initial_checkpoint_fingerprint",
            "tokenizer_fingerprint",
            "precision",
            "burn",
            "rustc",
            "operation",
        ] {
            if m[field].as_str().is_none_or(str::is_empty) {
                return Err(format!("missing {field}").into());
            }
        }
        if m["schema_version"] != 1
            || m["operation"] != "forward_backward_adam"
            || m["precision"] != "f32"
            || self.device.is_empty()
            || self.backend.is_empty()
            || m["input_shape"] != json!([2, 16])
            || m["target_shape"] != json!([2, 16])
        {
            return Err("unsupported snapshot metadata".into());
        }
        let mut names = vec![
            "embedding.embedding.weight".to_owned(),
            "lm_head.linear.weight".into(),
            "lm_head.linear.bias".into(),
            "final_norm.norm.beta".into(),
            "final_norm.norm.gamma".into(),
        ];
        for layer in 0..2 {
            for projection in [
                "attention.attention.key",
                "attention.attention.value",
                "attention.attention.query",
                "attention.attention.output",
                "feed_forward.feed_forward.linear_inner",
                "feed_forward.feed_forward.linear_outer",
            ] {
                for field in ["weight", "bias"] {
                    names.push(format!("blocks.{layer}.{projection}.{field}"))
                }
            }
            for norm in ["norm_1", "norm_2"] {
                for field in ["gamma", "beta"] {
                    names.push(format!("blocks.{layer}.{norm}.norm.{field}"))
                }
            }
        }
        let with_initial_adam = m["checkpoint_step"]
            .as_u64()
            .ok_or("invalid checkpoint step")?
            > 0;
        // Each parameter has an initial value, gradient, updated value and delta.
        // Adam adds two moments, the parameter rank and its step to each state.
        let fields_per_parameter = if with_initial_adam { 12 } else { 8 };
        if self.tensors.len() != names.len() * fields_per_parameter + 16
            || self.finite_gradient_counts.len() != names.len()
        {
            return Err("missing or unexpected tensor or gradient mapping".into());
        }
        for name in names {
            let a = self
                .tensors
                .get(&format!("initial.{name}"))
                .ok_or_else(|| format!("missing initial.{name}"))?;
            if self.finite_gradient_counts.get(&name) != Some(&a.values.len()) {
                return Err("gradient count mismatch".into());
            }
            let check_shape = |key: String, shape: &[usize]| -> Result<()> {
                let x = self
                    .tensors
                    .get(&key)
                    .ok_or_else(|| format!("missing {key}"))?;
                if x.shape != shape {
                    return Err(format!("incompatible shape for {key}").into());
                }
                Ok(())
            };
            for group in ["gradient", "updated", "update"] {
                check_shape(format!("{group}.{name}"), &a.shape)?
            }
            for prefix in ["initial", "updated"] {
                if prefix == "initial" && !with_initial_adam {
                    continue;
                }
                for field in ["momentum.moment_1", "momentum.moment_2"] {
                    check_shape(format!("{prefix}_adam.{name}.{field}"), &a.shape)?
                }
                for field in ["__rank", "momentum.time"] {
                    check_shape(format!("{prefix}_adam.{name}.{field}"), &[1])?
                }
            }
        }
        for prefix in ["held_out", "forward", "post_update"] {
            for field in [
                "logits",
                "mean_loss",
                "perplexity",
                "token_accuracy",
                "valid_target_tokens",
            ] {
                if !self.tensors.contains_key(&format!("{prefix}.{field}")) {
                    return Err(format!("missing {prefix}.{field}").into());
                }
            }
        }
        if !self.tensors.contains_key("post_update.greedy_ids") {
            return Err("missing greedy token IDs".into());
        }
        Ok(())
    }
}
pub(crate) fn strict_rows(
    reference: &Snapshot,
    candidate: &Snapshot,
    atol: f64,
    rtol: f64,
) -> Result<Vec<super::numeric::Difference>> {
    reference.validate()?;
    candidate.validate()?;
    if reference.metadata != candidate.metadata {
        return Err("incompatible snapshot metadata".into());
    }
    if !reference.tensors.keys().eq(candidate.tensors.keys()) {
        return Err("missing or unexpected tensor mapping".into());
    }
    let mut rows = Vec::new();
    for (name, a) in &reference.tensors {
        let exact = name.ends_with("greedy_ids")
            || name.ends_with("valid_target_tokens")
            || name.ends_with(".time")
            || name.ends_with(".__rank");
        let (abs, rel) = if exact { (0., 0.) } else { (atol, rtol) };
        rows.push(compare(name, a, &candidate.tensors[name], abs, rel)?);
    }
    Ok(rows)
}
pub fn report(
    reference: &Snapshot,
    candidate: &Snapshot,
    json_file: &Path,
    csv_file: &Path,
    atol: f64,
    rtol: f64,
) -> Result<()> {
    let rows = strict_rows(reference, candidate, atol, rtol)?;
    let passed = rows.iter().all(|d| d.passed);
    let value = json!({"status":if passed{"PASS"}else{"FAIL"},"source_revision":reference.metadata["source_revision"],"fixture_fingerprint":reference.metadata["fixture_fingerprint"],"reference_backend":reference.backend,"candidate_backend":candidate.backend,"atol":atol,"rtol":rtol,"tolerance_rationale":"FP32 reductions and elementary operations can round differently. Integer token IDs, counts, ranks and optimizer steps require exact agreement.","results":rows});
    fs::write(json_file, serde_json::to_vec_pretty(&value)?)?;
    let mut out = BufWriter::new(fs::File::create(csv_file)?);
    writeln!(
        out,
        "name,elements,max_absolute,mean_absolute,rms,max_relative,outside,outside_percent,reference_nan,candidate_nan,reference_infinity,candidate_infinity,passed"
    )?;
    for d in rows {
        writeln!(
            out,
            "{},{},{},{},{},{},{},{},{},{},{},{},{}",
            d.name,
            d.elements,
            d.max_absolute,
            d.mean_absolute,
            d.rms,
            d.max_relative.map(|v| v.to_string()).unwrap_or_default(),
            d.outside,
            d.outside_percent,
            d.reference_nan,
            d.candidate_nan,
            d.reference_infinity,
            d.candidate_infinity,
            d.passed
        )?;
    }
    out.flush()?;
    if !passed {
        return Err("tensor comparison failed; see report".into());
    }
    Ok(())
}
