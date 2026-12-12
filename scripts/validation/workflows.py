"""Bounded validation cases used by the stage runner."""
import hashlib
import json
import math
import shutil
from pathlib import Path


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def inventory(directory):
    return {p.relative_to(directory).as_posix(): digest(p) for p in sorted(directory.rglob("*")) if p.is_file()}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def train(ctx, backend, dataset, run, steps, *extra):
    ctx.cli("train_lm", backend, "--dataset", dataset, "--output-dir", run,
            "--max-steps", steps, *extra)
    return read(run / "metrics.json")


def evaluate(ctx, backend, fixture, checkpoint, output, *extra, expected_error=None):
    return ctx.cli("eval_lm", backend, "--checkpoint", checkpoint, "--dataset",
                   fixture / "validation.txt", "--sequence-length", 2,
                   "--json", output, *extra, expected_error=expected_error)


def snapshot(ctx, backend, fixture, output, checkpoint=None):
    args = ["snapshot", fixture, backend, ctx.device_index(backend), output]
    if checkpoint is not None:
        args.append(checkpoint)
    ctx.binary("validate_parity", backend, *args)


def compare(ctx, left, right, prefix):
    ctx.binary("validate_parity", "cpu", "compare", left, right,
               prefix.with_suffix(".json"), prefix.with_suffix(".csv"))


def portability(ctx, fixture, out):
    pairs = [("cpu", "cpu")] if ctx.mode == "cpu" else [("cpu", "cuda"), ("cuda", "cpu")]
    rows = []
    # Produce a second, internally valid tokenizer using a different algorithm.
    alternative = train(ctx, "cpu", fixture / "corpus", out / "alternate", 1,
                        "--tokenizer-kind", "char", "--sequence-length", 16)
    other = Path(alternative["latest_checkpoint"]) / "tokenizer/artifact.txt"
    for source, destination in pairs:
        case = out / f"{source}-to-{destination}"
        case.mkdir()
        first = train(ctx, source, fixture / "corpus", case / "first", 1,
                      "--resume", fixture / "initial")
        checkpoint = Path(first["latest_checkpoint"])
        before = inventory(checkpoint)
        write(case / "original-manifest.json", before)
        state = read(checkpoint / "part11-state.json")
        require(state["global_step"] == 1, "expected one optimizer step")
        shutil.copyfile(checkpoint / "metadata.txt", case / "loaded-metadata.txt")
        write(case / "loaded-cursor.json", state)
        evaluate(ctx, destination, fixture, checkpoint, case / "evaluation-before.json")
        evaluate(ctx, destination, fixture, checkpoint, case / "invalid-identity.json",
                 "--tokenizer", other, expected_error="tokenizer mismatch")
        raw = (checkpoint / "tokenizer/artifact.txt").read_text(encoding="utf-8")
        import re
        corrupt, count = re.subn(r"(?im)^(checksum[=: ]+)([0-9a-f])",
                                 lambda m: m[1] + ("1" if m[2] == "0" else "0"), raw, count=1)
        require(count == 1, "missing artifact checksum")
        bad = case / "bad-tokenizer.txt"
        bad.write_text(corrupt, encoding="utf-8")
        evaluate(ctx, destination, fixture, checkpoint, case / "invalid-checksum.json",
                 "--tokenizer", bad, expected_error="checksum")
        snapshot(ctx, source, fixture, case / "before-reference.json", checkpoint)
        snapshot(ctx, destination, fixture, case / "before-loaded.json", checkpoint)
        compare(ctx, case / "before-reference.json", case / "before-loaded.json", case / "before-comparison")
        final_states = []
        for label, backend in [("reference", source), ("candidate", destination)]:
            resumed = train(ctx, backend, fixture / "corpus", case / label, 1, "--resume", checkpoint)
            final = Path(resumed["latest_checkpoint"])
            fs = read(final / "part11-state.json")
            require(fs["global_step"] == 2, "resume did not add exactly one step")
            require(fs["training_data_fingerprint"] == state["training_data_fingerprint"], "dataset changed")
            require(digest(final / "tokenizer/artifact.txt") == before["tokenizer/artifact.txt"], "tokenizer changed")
            final_states.append((fs, (final / "metadata.txt").read_text()))
            snapshot(ctx, backend, fixture, case / f"after-{label}.json", final)
            evaluate(ctx, backend, fixture, final, case / f"evaluation-after-{label}.json")
        for key in ("next_batch", "completed_epochs", "batch_size", "sequence_length", "seed", "stride", "global_step"):
            require(final_states[0][0][key] == final_states[1][0][key], f"resume metadata differs: {key}")
        require(final_states[0][1] == final_states[1][1], "final model or trainer metadata differs")
        compare(ctx, case / "after-reference.json", case / "after-candidate.json", case / "after-comparison")
        after = inventory(checkpoint)
        write(case / "final-manifest.json", after)
        require(before == after, "source checkpoint changed")
        rows.append({"from": source, "to": destination, "global_step": 2, "files_verified": len(after)})
    return {"status": "PASS", "cases": rows}


def early_stopping(ctx, out):
    dataset = out / "corpus"
    dataset.mkdir()
    for i in range(32):
        (dataset / f"doc-{i:02}.txt").write_text(f"தமிழ் English example {i} learning words.\n", encoding="utf-8")
    results = []
    for backend in ctx.backends:
        options = ("--epochs", 4, "--checkpoint-interval", 1, "--min-improvement", 100, "--patience", 1)
        report = train(ctx, backend, dataset, out / backend, 100, "--tokenizer-kind", "char",
                       "--batch-size", 32, "--sequence-length", 16, *options)
        epochs = report["epochs"]
        require(report["early_stopped"] and len(epochs) == 2, "expected stopping at epoch two")
        require(all(e["epoch_complete"] and math.isfinite(e["validation_loss"]) for e in epochs), "missing validation")
        best = min(epochs, key=lambda e: e["validation_loss"])
        require(report["best_checkpoint"] == best["checkpoint_path"] and report["best_validation_epoch"] == best["epoch"], "best checkpoint mismatch")
        require(report["latest_checkpoint"] == epochs[-1]["checkpoint_path"], "latest checkpoint mismatch")
        for i, epoch in enumerate(epochs):
            state = read(Path(epoch["checkpoint_path"]) / "part11-state.json")
            require(state["stale_epochs"] == i and state["completed_epochs"] == i + 1, "patience/cursor mismatch")
        resumed = train(ctx, backend, dataset, out / f"{backend}-resumed", 100,
                        "--resume", epochs[0]["checkpoint_path"], *options)
        require(resumed["early_stopped"] and len(resumed["epochs"]) == 1 and
                resumed["epochs"][0]["global_step"] == epochs[-1]["global_step"], "stopping history lost")
        results.append({"backend": backend, "best_epoch": best["epoch"], "latest_epoch": 2,
                        "losses": [e["validation_loss"] for e in epochs], "resumed_step": resumed["epochs"][0]["global_step"]})
    return {"status": "PASS", "cases": results}


def unicode_case(ctx, fixture, out):
    rows = []
    for label, backend in [("reference", "cpu"), ("candidate", ctx.backends[-1])]:
        path = out / f"{label}.json"
        ctx.cli("validate_unicode", backend, "--checkpoint", fixture / "initial", "--output", path)
        rows.append(read(path)["rows"])
    require(len(rows[0]) == len(rows[1]) == 6, "incomplete Unicode prompt set")
    for a, b in zip(*rows):
        for field in ("prompt", "prompt_ids", "generated_ids", "bytes", "valid_utf8", "termination", "decoded"):
            require(a[field] == b[field], f"{field} differs for {a['prompt']}")
    return {"status": "PASS", "prompts": len(rows[0]), "outputs_with_invalid_utf8":
            sum(not row["valid_utf8"] for row in rows[0])}
