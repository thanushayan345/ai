# Part 11 Training Infrastructure

## Baseline and audit

Instabox and GitHub started at `81e8c09b5fc75dd431f39c52467e0b0acd7dfab0` on `development/pre-training`. The checkout was clean. The pinned tools are Rust and Cargo 1.99.0 and Burn 0.22.1. The host had 7.8 GiB RAM, 7.3 GiB available RAM, 4 GiB swap and approximately 13 GiB available disk at audit time.

The Part 10 reports record an actual Tesla T4 smoke test for the Part 10 commit. This work reuses its `BackendKind`, `device_for_kind` and `training_device_for_kind` selectors. The decoder-only Transformer, dimensions, attention, embeddings, positional encoding, tokenizer and optimization mathematics remain the existing implementations. Flex is the default. CUDA requires both the Cargo feature and the explicit CUDA backend option.

## Changes

| Files under `crates/mj-burn` unless otherwise indicated | Purpose |
| --- | --- |
| `src/baseline_training.rs`, `src/lib.rs` | Explicit-device baseline train and resume APIs, shared corpus batching and tokenizer setup, and preserved CPU wrappers |
| `src/inference.rs`, `src/model_evaluation.rs` | Device-aware read-only checkpoint loading, plus evaluation of a supplied corpus and optional generation |
| `src/lm_training.rs` | Reused one optimizer update from the existing trainer and surfaced non-finite loss before the update |
| `src/training_run.rs` | Bounded training, checkpoint scheduling, continuation state, validation-based stopping, structured metrics and optional GPU sampling |
| `src/bin/train_lm.rs`, `src/bin/eval_lm.rs`, `src/bin/infer_lm.rs`, `src/bin/common/mod.rs` | CLI entry points and shared backend and argument parsing |
| `tests/part11_devices.rs`, `tests/part11_workflow.rs` | Focused device, continuity and end-to-end CLI tests |
| `Cargo.toml`, root `Cargo.lock` | Declared `serde` and `serde_json` using versions already present in the lockfile |
| Root `PART11-TRAINING-INFRASTRUCTURE-REPORT.md` | This report |

## CLI examples

Use a dedicated new output directory for each training invocation. Supply a text or JSONL file or a corpus directory. Keep evaluation input disjoint from training. Use `--help` on each binary for the full option list.

```bash
# Bounded CPU run using the seeded corpus split and a training-split BPE tokenizer
cargo run --locked -p mj-burn --bin train_lm -- \
  --dataset datasets/train.jsonl --output-dir checkpoints/part11-cpu \
  --epochs 1 --max-steps 1 --batch-size 2 --checkpoint-interval 1

# Continue from the saved model and optimizer in a new output directory
cargo run --locked -p mj-burn --bin train_lm -- \
  --dataset datasets/train.jsonl --output-dir checkpoints/part11-resumed \
  --resume checkpoints/part11-cpu/step_000001 --epochs 1 --max-steps 1

# Compute overall held-out metrics and optional generation repetition metrics
cargo run --locked -p mj-burn --bin eval_lm -- \
  --checkpoint checkpoints/part11-cpu/step_000001 --dataset datasets/eval.jsonl \
  --sequence-length 8 --batch-size 2 --prompt 'வணக்கம்' --max-new-tokens 4 \
  --json eval.json --csv eval.csv

cargo run --locked -p mj-burn --bin infer_lm -- \
  --checkpoint checkpoints/part11-cpu/step_000001 --prompt 'வணக்கம் MiniJarvis' \
  --max-new-tokens 8 --top-k 8 --temperature 0.8 --seed 42

# Part 12 only, on the T4
cargo run --locked -p mj-burn --features cuda --bin train_lm -- \
  --dataset datasets/train.jsonl --output-dir checkpoints/part11-t4 \
  --backend cuda --gpu-index 0 --epochs 1 --max-steps 1 --monitor-gpu
```

Use `--tokenizer PATH` for an existing tokenizer artifact or `--tokenizer-kind char` for a fresh character tokenizer. Evaluation uses the packaged tokenizer and validates an explicitly supplied artifact against checkpoint identity. Short evaluation documents need a sequence length small enough to produce next-token windows. Existing BPB accounting can report an unavailable value for documents whose bytes cannot be reconciled with the tokenizer.

## Metrics and checkpoints

- Metrics JSON and CSV contain epoch, completion flag, global step, token-weighted training loss, validation loss and accuracy when measured, perplexity, learning rate, training elapsed seconds, processed tokens, training tokens per second, checkpoint path and best validation epoch. Timing includes training device synchronization at checkpoint boundaries. It excludes evaluation, checkpoint I/O and monitoring.
- Validation and patience advance only at completed epochs and only on the validation split. The lowest observed validation loss determines the best checkpoint. Minimum improvement separately determines when patience resets. With patience disabled, epoch and step limits bound execution. Each saved checkpoint is retained. The report identifies latest and best locations.
- Checkpoints retain the existing v2 model, Adam state, tokenizer and metadata files. Part 11 adds `part11-state.json` with completed epochs, batch cursor, data settings and fingerprint, and validation history. Checkpoints are published after all files are written. Include the whole directory when copying a checkpoint.
- Resume restores model configuration, weights, optimizer, global step and tokenizer identity. The CLI inherits saved sequence length, stride and seed from Part 11 checkpoints. The runner rejects incompatible data or training configuration. A checkpoint without the Part 11 sidecar starts at epoch one of the new run with its saved weights, optimizer and global step.
- Resume with the same exhausted patience policy fails before updating weights. Changing or disabling the policy resets its patience count and retains the lowest measured validation loss. Supply the same patience options to continue an active stopping policy.
- `--monitor-gpu` on CUDA samples all GPUs reported by `nvidia-smi` at metrics boundaries. JSON null and empty CSV values represent unavailable measurements. CPU runs do not invoke the monitor.

## Verification on Instabox

Development and tests used:

```bash
export CARGO_BUILD_JOBS=2 CARGO_INCREMENTAL=0
export CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0
```

| Check | Result |
| --- | --- |
| `cargo fmt --all -- --check` | Passed. |
| `cargo check --workspace --all-targets --locked` | Passed. |
| `cargo test --workspace --locked` | 249 passed, 0 failed, 0 ignored (244 baseline tests and 5 added). |
| `cargo check -p mj-burn --all-targets --features cuda --locked` | Passed. Compile-check only. |
| `cargo clippy --workspace --all-targets --locked -- -D warnings` | Failed on existing lints in unchanged targets. Observed checkpoint_v2.rs lines 354 and 467 (type_complexity and err_expect) and mj-burn-generate.rs line 126 (manual_inspect). |
| Targeted strict Clippy for Part 11 | Passed for the CPU library, binaries and new integration tests and for the CUDA-enabled library and binaries. |

Targeted lint commands were `cargo clippy -p mj-burn --lib --bins --test part11_devices --test part11_workflow --locked -- -D warnings` and `cargo clippy -p mj-burn --lib --bins --features cuda --locked -- -D warnings`.

The bounded CPU experiment resumed an interval checkpoint and matched uninterrupted step-two logits within `1e-6`. It also checked the optimizer-dependent continuation, cumulative steps, model settings, tokenizer identity, metrics and deterministic validation-based stopping. The CLI test used nondefault data settings, resumed without reentering them, verified byte-for-byte unchanged model and optimizer files after evaluation, rejected an incompatible tokenizer, and generated from Tamil and English prompts.

Build samples showed a minimum of 9.47 GiB free disk and 6.07 GiB available RAM. The 2 GiB disk cutoff was never reached. Peak process RAM was unmeasured.

## Limitations and Part 12 handoff

Part 11 GPU runtime and telemetry were unverified on CPU-only Instabox. Full model training, Android packaging and quantization were outside scope. The deterministic test covers the same CPU data, model and math. The checkpoint does not serialize RNG state, and older checkpoints lack a dataset cursor. Cross-session persistence and corruption recovery remain later work. Existing best checkpoint paths depend on keeping the prior run directories accessible.

For Part 12, use the verified Part 11 commit on a T4 with the pinned toolchain. Capture `nvidia-smi` and the selected device, then run a small CUDA train, resume, evaluation and inference sequence first. Confirm step counts, checkpoint identity and finite metrics, collect peak VRAM, host RAM and throughput, and increase batch size and context only after the bounded lifecycle passes.
