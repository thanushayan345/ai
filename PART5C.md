# Part 5C — actual causal language-model training

## Scope

Part 5C connects the existing local tokenizer, dataset pipeline, decoder-only
Transformer, Burn autodiff, and Adam optimizer into actual next-token
language-model training. The Transformer starts from random initialization and
is trained on local Tamil + English text.

This is a small CPU training and checkpoint pipeline for the Flex backend. It is
not production pretraining, does not download data or pretrained weights, does
not implement BPE, GPU training, Android packaging, MiniASR, MiniTTS, sampling
strategies, or KV caching, and does not claim fluent generated language.

Parts 1–5B remain in place. The classifier `Trainer` API is unchanged and the
existing 97 tests were preserved.

## New and modified files

New files:

- `crates/mj-burn/src/language_model.rs` — validated causal language-model loss.
- `crates/mj-burn/src/lm_training.rs` — language-model trainer, reports, and
  checkpoint metadata.
- `crates/mj-burn/tests/language_model.rs` — 10 integration tests.
- `crates/mj-burn/examples/mj-burn-lm-train.rs` — local Tamil + English training
  and checkpoint example.
- `PART5C.md` — this report.

Modified files:

- `crates/mj-burn/Cargo.toml` — added local `mj-tokenizer` and `mj-dataset`
  dependencies for end-to-end training.
- `crates/mj-burn/src/lib.rs` — exported the loss and trainer APIs.
- `crates/mj-burn/src/error.rs` — added `MjBurnError::Dataset` conversion.
- `README.md`, `docs/architecture.md`, `docs/burn-engine.md`, and
  `tests/README.md` — Part 5C architecture, API, commands, results, and
  limitations.

No existing Transformer, tokenizer, dataset, pure-Rust, or classifier training
implementation was rewritten.

## Training architecture

```text
local Tamil + English text
  -> mj-tokenizer
  -> mj-dataset fixed-length windows
  -> NextTokenBatch input/target ids
  -> Transformer forward
  -> logits [batch, sequence, vocab_size]
  -> causal language-model loss
  -> loss.backward()
  -> GradientsParams
  -> optional global-norm gradient clipping
  -> Adam step
  -> train loss, validation loss, token count, cumulative steps
```

`LanguageModelTrainer::fit_dataset` uses the dataset's train and validation
batches with a configured batch size. `fit` and `fit_with_validation` accept
pre-batched `NextTokenBatch` values directly.

## Loss function

`causal_language_model_loss(logits, targets)` accepts:

```text
logits  [batch, sequence, vocab_size]
targets [batch, sequence]
```

It validates:

- non-empty batch, sequence, and vocabulary;
- target shape exactly equal to `[batch, sequence]`;
- no negative or out-of-vocabulary target ids;
- no overflow in `batch * sequence`.

It then flattens positions to `[batch * sequence, vocab_size]`, applies Burn's
numerically stable `log_softmax`, gathers the log-probability of every target,
and returns the negative mean over all tokens. There is no padding in the
dataset, so all positions are valid and contribute to the average.

The causal property comes from the Transformer's existing causal self-attention
mask. The loss consumes the aligned next-token targets produced by
`mj-dataset`.

## Trainer

Public types:

- `LanguageModelTrainer`
- `LanguageModelTrainerConfig`
- `LanguageModelTrainingReport`
- `LanguageModelCheckpointInfo`
- `LanguageModelCheckpointMetadata`

`LanguageModelTrainerConfig::new(epochs, learning_rate)` sets batch size 2 and
no clipping by default. Builder methods configure global-norm clipping and the
dataset batch size. Invalid epochs, learning rate, clipping norm, or batch size
are rejected.

`LanguageModelTrainer`:

- requires model parameters on an autodiff device;
- builds Burn Adam with optional global-norm clipping;
- converts `NextTokenBatch` ids to int tensors on the model device;
- validates batch shapes, sequence length, vocabulary bounds, and context
  length;
- runs the complete Transformer forward and backward pass;
- updates parameters with Adam;
- evaluates validation loss on a `valid()` clone, disabling dropout;
- tracks cumulative optimizer steps across training calls;
- returns per-epoch losses, initial/final losses, validation losses, token
  count, and the number of steps in the current run.

Public methods include `fit`, `fit_with_validation`, `fit_dataset`,
`evaluate_loss`, `evaluate_dataset`, `save_checkpoint`, and `load_checkpoint`.

## Checkpoints

`LanguageModelTrainer::save_checkpoint(directory)` writes:

| File | Contents |
| --- | --- |
| `model.bpk` | Transformer parameters as a Burn module record |
| `optimizer.bpk` | Adam moments and optimizer state |
| `metadata.txt` | Format version, cumulative step, trainer config, model config |

Metadata starts with:

```text
minijarvis-lm-checkpoint 1
```

It includes the cumulative step, epochs, learning rate, gradient-clipping norm,
batch size, vocabulary size, width, layer count, head count, feed-forward width,
context length, and dropout. Loading:

1. validates the metadata version;
2. validates the exact Transformer configuration;
3. validates the saved trainer configuration;
4. restores model parameters;
5. rebuilds Adam with the saved clipping configuration and restores its state;
6. restores the cumulative step count and trainer configuration.

The test suite verifies model, optimizer, step, and config round-trips by
resuming the loaded trainer and comparing its next training result with the
original trainer.

## Training example

```bash
cargo run -p mj-burn --example mj-burn-lm-train
```

The example:

- builds a character tokenizer with BOS/EOS from a small local Tamil + English
  corpus;
- creates in-memory `TextDocument` values and a local dataset;
- uses a 2-layer, 4-head, width-128, feed-forward-512 Transformer with context
  length 128 and dropout 0.1;
- trains with Adam, learning rate 0.01, global-norm clipping 1.0, batch size 2,
  and 6 epochs;
- prints initial/final train and validation losses, epochs, steps, tokens, and
  wall time;
- saves a checkpoint, reloads it, and prints the restored step count;
- runs greedy generation and explicitly notes that the output is not expected
  to be fluent.

## Observed example results

Actual debug-build run on this machine, using the Flex CPU backend:

| Metric | Result |
| --- | ---: |
| Train / validation samples | 7 / 5 |
| Vocabulary | 67 |
| Epochs | 6 |
| Optimizer steps | 24 |
| Train tokens processed | 1,344 |
| Initial train loss | 4.423379626 |
| Final train loss | 1.290117792 |
| Initial validation loss | 4.421975422 |
| Final validation loss | 4.083799839 |
| Training-loop wall time | 14.883 s |
| Full process wall time | 15.28 s |
| Peak RSS | 115,092 KB (~112.4 MiB) |
| Model checkpoint | 1,659,916 bytes |
| Optimizer checkpoint | 3,325,440 bytes |
| Metadata | 220 bytes |
| Reloaded steps | 24 |

The greedy output was `"தமிழ\u{bcd}மிழ\u{bcd} ஆங\u{bcd}"`. It is not fluent or
meaningful language and is only evidence that generation runs after training and
checkpoint reload. The small corpus, model, and training budget are not intended
to produce language quality.

## Tests

`crates/mj-burn/tests/language_model.rs` adds 10 tests:

1. cross-entropy expected value;
2. numerical stability for large logits;
3. target shape rejection;
4. invalid target-id rejection;
5. backpropagation through the complete Transformer;
6. overfitting a tiny deterministic batch;
7. optimizer parameter updates and cumulative step counting;
8. deterministic validation without dropout and validation-loss reporting;
9. model/optimizer/step/config checkpoint round-trip;
10. Tamil + English tokenizer, dataset, training, and generation integration.

The tiny overfit test reduces the deterministic training loss below half its
initial value and below `0.5`. The Tamil + English test builds a real tokenizer
and dataset, trains, and decodes greedy output without claiming fluency.

## Verification

Commands run from `/data/home/ai`:

```bash
cargo fmt --all -- --check
cargo check --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo run -p mj-burn --example mj-burn-lm-train
```

All commands passed. Actual test totals:

| Suite | Tests |
| --- | ---: |
| `mj-burn` | 35 |
| `mj-pure` | 45 |
| `mj-tokenizer` | 11 |
| `mj-dataset` | 16 |
| **Total** | **107** |

Doc-tests: 0. The workspace test run reported 107 passed and 0 failed.

## Limitations

- The model and corpus are tiny; generated Tamil/English is not fluent.
- Training is CPU Flex only; no GPU path is used or claimed.
- No BPE, subword tokenization, padding masks, packing, caching, or prefetch.
- No learning-rate scheduler, warmup, early stopping, gradient accumulation,
  mixed precision, shuffled epochs, or distributed training.
- Validation is deterministic for a fixed dataset and split but there is no
  separate evaluation suite.
- Checkpoints use Burn's burnpack records plus a text metadata sidecar. Loading
  requires the exact saved Transformer configuration; there is no shape
  migration or model export format.
- No assistant runtime, quantization, Android packaging, MiniASR, or MiniTTS.
- Wall time, memory, and checkpoint sizes are observations from one debug run,
  not performance guarantees.
