# Part 3 — Burn training foundation

## What was built

`crates/mj-burn` was extended from a forward-only Burn MLP into a reusable
Burn 0.22.1 Flex-CPU training foundation.

Added:

- Token embeddings with shape validation.
- Self-attention using Burn multi-head attention.
- Feed-forward blocks using Burn position-wise feed-forward, GELU, and dropout.
- Residual connections with matching-shape validation.
- Adam training over batches with optional global-norm gradient clipping.
- Training reports with initial loss, final loss, per-epoch losses, and steps.
- Model and optimizer checkpoint save/load using Burn burnpack records.
- A deterministic synthetic classification experiment.
- Component, training, and checkpoint tests.

Not implemented: a complete Transformer, positional encoding, tokenizer,
dataset pipeline, MiniASR, MiniTTS, or Android packaging.

## New files

- `crates/mj-burn/src/components.rs`
- `crates/mj-burn/src/training.rs`
- `crates/mj-burn/src/experiment.rs`
- `crates/mj-burn/tests/components.rs`
- `crates/mj-burn/tests/training.rs`
- `crates/mj-burn/examples/mj-burn-train.rs`
- `docs/burn-engine.md`
- `PART3.md`

## Modified files

- `Cargo.toml` — enabled Burn `optim`, which also enables autodiff.
- `crates/mj-burn/src/lib.rs` — exported the new modules and training device.
- `crates/mj-burn/src/error.rs` — added typed shape, empty-tensor, dataset,
  and checkpoint errors.
- `README.md` — Part 3 status, API, commands, experiment, and roadmap.
- `docs/architecture.md` — Parts 1–3 architecture and Part 3 decisions.
- `tests/README.md` — listed the new Burn tests.

Existing working code was preserved:

- `crates/mj-burn/src/model.rs` — unchanged `Mlp`.
- `crates/mj-burn/tests/forward.rs` — unchanged 3 forward tests.
- `crates/mj-burn/examples/mj-burn-smoke.rs` — unchanged smoke example.
- `crates/mj-pure` — unchanged Part 2 reference implementation.

## Public API

Components:

- `TokenEmbedding`, `TokenEmbeddingConfig`
- `SelfAttention`, `SelfAttentionConfig`
- `AttentionOutput`
- `FeedForward`, `FeedForwardConfig`
- `residual`

Training:

- `Batch`
- `Classifier`
- `Trainer`
- `TrainerConfig`
- `TrainingReport`
- `CheckpointInfo`

Checkpoints and devices:

- `Trainer::{save_checkpoint, load_checkpoint}`
- `save_model`, `load_model`
- `cpu_device`
- `cpu_training_device`
- `synthetic_classification_batches`

## Burn configuration

```toml
burn = { version = "0.22.1", default-features = false, features = [
  "std",
  "flex",
  "optim",
] }
```

`flex` is the pure-Rust CPU backend. Training uses
`cpu_training_device() = cpu_device().autodiff()`.

## Training flow

1. Validate `TrainerConfig` and require model parameters on an autodiff device.
2. Build Adam, optionally with global-norm clipping.
3. Run the model forward pass for each batch.
4. Compute mean cross-entropy loss.
5. Call `loss.backward()`.
6. Convert gradients with `GradientsParams::from_grads`.
7. Apply `optimizer.step`.
8. Report losses and steps.

`predict` and `evaluate_loss` use validation-mode model clones so dropout is
disabled. Training keeps dropout active.

## Checkpoints

`Trainer::save_checkpoint` writes:

- model parameters as a Burn module record;
- Adam moments and step state as a Burn optimizer record.

`Trainer::load_checkpoint` restores both. Model-only helpers are also public.
Parent directories are created automatically.

## Synthetic experiment

Command:

```bash
cargo run -p mj-burn --example mj-burn-train
```

Observed debug-build run on this machine:

| Metric | Result |
| --- | ---: |
| Samples | 72 |
| Epochs | 120 |
| Optimizer steps | 1,080 |
| Initial loss | 1.1455324225955539 |
| Final loss | 1.7747074202311018e-5 |
| Accuracy | 1.0 |
| Wall time | about 0.98–0.99 s |
| Peak RSS | 17,180 KB (~16.8 MiB) |
| Model checkpoint | 1,292 bytes |
| Optimizer checkpoint | about 3.2 KB |

The loss values are reproducible because the experiment seeds the device.
Timing and file sizes are observations, not guarantees.

## Verification actually run

Passed:

```bash
cargo fmt --all -- --check
cargo check --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

Test totals:

- `mj-burn`: 0 unit + 7 component + 3 forward + 4 training = 14
- `mj-pure`: 42 unit + 2 public API + 1 training smoke = 45
- Total: 59 passed, 0 failed

Examples run:

- `cargo run -p mj-burn --example mj-burn-smoke`
- `cargo run -p mj-burn --example mj-burn-train`
- `cargo run -p mj-pure --example mj-pure-smoke`

Workspace test wall time was 0:02.56 with maximum RSS 1,016,052 KB.

## `mj-pure` vs `mj-burn`

| Area | `mj-burn` | `mj-pure` |
| --- | --- | --- |
| Runtime | Burn 0.22.1 Flex CPU | Hand-written math |
| Dependencies | Burn stack | `thiserror`, `tracing` |
| Autodiff | Burn autodiff | Custom `Var` graph |
| Sequence components | Embedding, attention, feed-forward | Not implemented |
| Training | Adam, clipping, checkpointing | SGD, Adam, AdamW, clipping |
| Checkpoints | Burnpack model and optimizer records | No checkpoint format yet |
| Part 3 experiment | 72 samples, 1,080 steps, ~0.99 s, 16.8 MiB peak RSS | Existing smoke test: 4 samples, 300 epochs, under 0.01 s, 3.2 MiB peak RSS |
| Debug training/test artifact | About 231 MB | About 9 MB |

These experiments are different workloads, so runtime and binary-size numbers
are context, not a direct benchmark.

## Known limitations

- No full Transformer, positional encoding, causal masking, or language model.
- No tokenizer or real dataset loader.
- No learning-rate scheduler, validation split, early stopping, or gradient
  accumulation.
- Checkpoints do not yet include a configuration/version manifest.
- Training is Flex CPU only; GPU paths are not configured.
- Android/Exynos build and release binary size are not measured.
