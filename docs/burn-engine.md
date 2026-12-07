# Burn engine notes — Parts 3–5D

## Scope

Part 3 turns `mj-burn` from a forward-only perceptron example into a small,
reusable Burn 0.22.1 training foundation for the MiniJarvis CPU target. Part 4
composes those pieces into a decoder-only Transformer architecture. Part 5C
connects that Transformer to the tokenizer and dataset crates for actual causal
language-model training from random initialization. Part 5D adds a reusable evaluation framework for
held-out language-model measurement.

Part 3 adds:

- token embeddings;
- self-attention with multi-head attention output;
- a position-wise feed-forward block with GELU and dropout;
- residual connections;
- an Adam training loop with optional global-norm gradient clipping;
- model and optimizer checkpoint save/load;
- a deterministic synthetic classification experiment;
- component, training, and checkpoint tests.

Part 4 adds positional encoding, layer normalization, causal self-attention,
pre-norm Transformer blocks, a decoder-only Transformer, a language-model head,
and greedy generation. Part 5C adds validated next-token cross-entropy, a
language-model trainer, train/validation reporting, checkpoint metadata, and a
Tamil + English training example. No part implements an assistant runtime or
Android packaging.

## Burn configuration

The workspace now enables Burn's optimizer feature, which also enables
autodiff:

```toml
burn = { version = "0.22.1", default-features = false, features = [
  "std",
  "flex",
  "optim",
] }
```

`flex` remains the only backend. It is Burn's pure-Rust CPU backend and does
not require CUDA, Vulkan, LibTorch, or a native BLAS. Training uses
`cpu_training_device()`, which is `cpu_device().autodiff()`.

## Public API

### Components

| Type | Configuration | Input → output |
| --- | --- | --- |
| `TokenEmbedding` | `TokenEmbeddingConfig` | `[batch, sequence]` ints → `[batch, sequence, d_model]` |
| `SelfAttention` | `SelfAttentionConfig` | `[batch, sequence, d_model]` → context of the same shape and weights `[batch, heads, sequence, sequence]` |
| `FeedForward` | `FeedForwardConfig` | `[batch, sequence, d_model]` → the same shape |
| `residual` | — | two tensors of identical shape → their sum |

The wrappers use Burn's own `Embedding`, `MultiHeadAttention`,
`PositionWiseFeedForward`, `LayerNorm`, `Gelu`, and `Dropout` implementations.
They add MiniJarvis validation and typed errors instead of duplicating Burn's
math.

Both attention and feed-forward configurations reject zero dimensions,
invalid head division, and dropout outside `[0, 1)`. Embedding and attention
inputs reject empty batches and empty sequences.

### Training

`Trainer<M>` works with any model that implements `Classifier`:

```rust
pub trait Classifier: Module {
    fn logits(&self, input: Tensor<2>) -> Result<Tensor<2>>;
}
```

`Mlp` already implements it. A training run is:

```rust
let device = cpu_training_device();
device.seed(42);

let batches = synthetic_classification_batches(&device, 24, 8)?;
let model = Mlp::new(MlpConfig::new(4, 16, 3), &device)?;
let config = TrainerConfig::new(120, 0.03).with_grad_clip_norm(1.0);
let mut trainer = Trainer::new(model, config)?;
let report = trainer.fit(&batches)?;
```

`Trainer` uses Adam, constructs `GradientsParams` from each loss backward pass,
steps the optimizer, and returns a `TrainingReport` containing the initial
loss, final loss, per-epoch losses, and optimizer steps. A model must be
initialized on an autodiff device; plain-device models are rejected before
training starts.

`Trainer::predict` switches a clone into validation mode before running the
forward pass, so dropout is disabled during evaluation. `evaluate_loss`
likewise evaluates in validation mode.

### Checkpoints

`Trainer::save_checkpoint` writes two burnpack files:

- a module record for model parameters;
- an optimizer record for Adam moments and step state.

`Trainer::load_checkpoint` restores both. Standalone `save_model` and
`load_model` helpers are also available for model-only checkpoints. Parent
directories are created automatically.

```rust
let info = trainer.save_checkpoint("checkpoints/model.bpk", "checkpoints/optim.bpk")?;
let trainer = trainer.load_checkpoint("checkpoints/model.bpk", "checkpoints/optim.bpk")?;
```

`CheckpointInfo` reports the model and optimizer file sizes.

### Language-model training API

| Type / function | Purpose |
| --- | --- |
| `causal_language_model_loss` | Validated token-mean cross-entropy for logits `[batch, sequence, vocab]` and targets `[batch, sequence]` |
| `language_model_loss` | Alias for the causal loss |
| `LanguageModelTrainer` | Adam loop over `NextTokenBatch` values, with validation and cumulative steps |
| `LanguageModelTrainerConfig` | Epochs, learning rate, optional clipping, dataset batch size |
| `LanguageModelTrainingReport` | Epoch/step/token counts and train/validation loss history |
| `LanguageModelCheckpointInfo` | Step and checkpoint file sizes |
| `LanguageModelCheckpointMetadata` | Version, step, trainer config, and model config |

The loss validates target shape and ids before flattening, uses a stable
log-softmax, gathers every target log-probability, and averages over all tokens.
The trainer converts dataset batches to int tensors on the model device, runs
the Transformer forward pass, takes `loss.backward()`, builds `GradientsParams`,
and applies Adam. Validation clones the model with `valid()` so dropout is off.

## Part 5C language-model experiment

The example is:

```bash
cargo run -p mj-burn --example mj-burn-lm-train
```

It builds a character tokenizer from a small local Tamil + English corpus,
creates a dataset, trains a 2-layer, 4-head, width-128 Transformer with
feed-forward width 512, context length 128, dropout 0.1, and batch size 2,
saves a checkpoint, reloads it, and runs greedy generation.

Observed debug-build results:

| Metric | Result |
| --- | ---: |
| Train / validation samples | 7 / 5 |
| Vocabulary | 67 |
| Epochs | 6 |
| Optimizer steps | 24 |
| Initial train loss | 4.423379626 |
| Final train loss | 1.290117792 |
| Initial validation loss | 4.421975422 |
| Final validation loss | 4.083799839 |
| Training-loop wall time | 14.883 s |
| Process wall time | 15.28 s |
| Peak RSS | 115,092 KB (~112.4 MiB) |
| Model checkpoint | 1,659,916 bytes |
| Optimizer checkpoint | 3,325,440 bytes |
| Metadata | 220 bytes |

The reloaded step count was 24. Greedy output was not fluent language; this is a
training-path experiment, not a language-quality claim.

### Language-model checkpoints

A checkpoint directory contains `model.bpk`, `optimizer.bpk`, and
`metadata.txt`. The metadata begins with `minijarvis-lm-checkpoint 1` and stores
the cumulative step, trainer configuration, and Transformer configuration.
Loading validates the version and exact model shape, rebuilds Adam with the
saved clipping configuration, loads model and optimizer records, and restores
the step count.

## Part 5D evaluation API

| Type / function | Purpose |
| --- | --- |
| `EvaluationConfig` | Batch size and dataset split to evaluate |
| `EvaluationReport` | Mean loss, perplexity, token accuracy, tokens, batches |
| `EvaluationComparison` | Baseline/candidate deltas for loss, perplexity, accuracy |
| `LanguageModelEvaluator` | Deterministic, inference-mode evaluation over batches/datasets/checkpoints |
| `evaluate_language_model_logits` | Metric calculation from logits and targets |
| `perplexity_from_loss` | Safe `exp(loss)` with invalid/overflow handling |
| `validate_disjoint_documents` | Rejects overlapping document ids between train/eval datasets |
| `compare_evaluation_reports` | Compares reports against a baseline |

Evaluation uses a `valid()` model clone, no backward pass, and no optimizer
step. The evaluator validates tokenizer vocabulary size, batch shape/ids,
context length, and finite logits/loss.

### Part 5D held-out experiment

Command:

```bash
cargo run -p mj-burn --example mj-burn-lm-eval
```

Observed debug-build results on this machine:

| Metric | Result |
| --- | ---: |
| Training documents / vocab | 12 / 67 |
| Training | 4 epochs, 52 steps, 3,264 tokens, loss 4.401859732 -> 2.345556521 |
| Tamil held-out | loss 3.923731062, PPL 50.588843, accuracy 0.194444, tokens 144 |
| English held-out | loss 3.559075942, PPL 35.130719, accuracy 0.125000, tokens 208 |
| Mixed held-out | loss 2.882658508, PPL 17.861696, accuracy 0.250000, tokens 144 |
| Combined held-out | loss 3.468564303, PPL 32.090637, accuracy 0.181452, tokens 496 |
| Deterministic reports | true |
| Evaluation wall time | 0.590 s |
| Process wall / peak RSS | 11.16 s / 1,031,716 KB |

The corpus is tiny and deterministic; these numbers do not demonstrate language
understanding.


## Synthetic experiment

The example is:

```bash
cargo run -p mj-burn --example mj-burn-train
```

It builds 72 deterministic samples from 3 classes with 4 features, trains an
`Mlp` with one hidden layer of 16 units and 3 output classes, uses Adam at
learning rate `0.03`, applies global-norm clipping at `1.0`, and runs 120
epochs over 9 mini-batches.

Observed on this machine with a debug build:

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

The seed makes the loss values reproducible. Wall time and file sizes are
observations, not guarantees.

## Part 4 Transformer API

| Type | Input → output |
| --- | --- |
| `PositionalEncoding` | `[batch, sequence, d_model]` → same shape, with sinusoidal positions added |
| `LayerNorm` | `[..., d_model]` → same shape |
| `SelfAttention` with `causal = true` | `[batch, sequence, d_model]` → context and masked weights |
| `TransformerBlock` | `[batch, sequence, d_model]` → same shape |
| `LanguageModelHead` | `[batch, sequence, d_model]` → `[batch, sequence, vocab_size]` |
| `Transformer` | `[batch, sequence]` token IDs → `[batch, sequence, vocab_size]` logits |
| `Transformer::generate` | prompt `[batch, sequence]` → `[batch, sequence + max_new_tokens]` |

`TransformerConfig::small()` uses vocabulary `1024`, width `128`, 2 layers,
4 heads, feed-forward width `512`, context length `128`, and dropout `0.1`.
Tests use smaller configurations.

### Causal masking

`SelfAttentionConfig::with_causal(true)` calls Burn's
`generate_autoregressive_mask` for each forward pass and passes the
`[batch, sequence, sequence]` mask to `MhaInput::mask_attn`. Burn masks future
scores before softmax. The non-causal attention default from Part 3 is
unchanged.

### Generation

`Transformer::generate` uses a validation-mode clone, validates token IDs and
context length, takes the last-position logits, selects the argmax token, and
appends it. It returns the full prompt plus generated IDs. There is no sampling,
beam search, stop-token handling, or KV cache.

### Tensor example

For a batch of 2 sequences of length 5 with the tiny test configuration
`vocab_size = 16`, `d_model = 8`, and `n_heads = 2`:

```text
tokens              [2, 5]
embedded            [2, 5, 8]
attention weights   [2, 2, 5, 5]
block output        [2, 5, 8]
logits              [2, 5, 16]
```

## Verification

Part 3 adds:

- 7 component tests in `crates/mj-burn/tests/components.rs`;
- 4 training and checkpoint tests in `crates/mj-burn/tests/training.rs`;
- the existing 3 `mj-burn` forward tests remain unchanged;
- the `mj-burn-train` example.

Part 4 adds 11 tests in `crates/mj-burn/tests/transformer.rs`, covering
positional shapes, layer normalization, causal masks, future-token leakage,
block/model shapes, invalid IDs, context limits, greedy generation, and
training/inference dropout behavior. It also adds the
`mj-burn-transformer` example.

Part 5C adds 10 tests in `crates/mj-burn/tests/language_model.rs`, covering
cross-entropy values, numerical stability, target shape and id rejection,
full-Transformer backpropagation, tiny-corpus overfitting, optimizer updates,
step counting, deterministic validation without dropout, checkpoint
round-trips, and Tamil + English training integration. It also adds the
`mj-burn-lm-train` example.

Part 5D adds 10 tests in `crates/mj-burn/tests/evaluation.rs`, covering
perplexity, token accuracy, evaluation loss, empty evaluation inputs, invalid
logits, dropout-disabled inference, no-parameter-update evaluation, checkpoint
evaluation, Tamil/English/mixed held-out evaluation, and deterministic report
comparison. It also adds the `mj-burn-lm-eval` example.

Full workspace verification after Part 5D passed with 117 tests: 45 in
`mj-burn`, 45 in `mj-pure`, 11 in `mj-tokenizer`, and 16 in `mj-dataset`.
Doc-tests: 0.

## `mj-pure` comparison

| Area | `mj-burn` | `mj-pure` |
| --- | --- | --- |
| Math/runtime | Burn 0.22.1 with Flex CPU | Hand-written matrices and ops |
| Dependencies | Burn stack | `thiserror` and `tracing` |
| Autodiff | Burn autodiff | Custom `Var` graph |
| Ready components | Embedding, attention, feed-forward, layer norm, dropout | Matrix, dense layer, activations, attention is not implemented |
| Training | Adam via Burn optimizer, gradient clipping, checkpointing | SGD, Adam, AdamW, clipping, gradient checking |
| Checkpoints | Burnpack model and optimizer records | No checkpoint format yet |
| Part 3 experiment | 72 samples, 1,080 steps, about 0.99 s, 16.8 MiB peak RSS | Existing smoke test: 4 samples, 300 epochs, under 0.01 s, 3.2 MiB peak RSS |
| Debug test artifact | About 231 MB for the training test | About 9 MB for the training smoke test |

The two experiments are not the same workload, so the runtime and binary-size
numbers are context rather than a benchmark. Burn provides the larger, more
complete engine and more ready-made components. `mj-pure` remains the small,
auditable reference implementation and is useful for checking the Burn path
and for environments where a large dependency tree is unacceptable.

## Open items

- Training/evaluation corpora are tiny and do not produce fluent or
  well-generalized language.
- Evaluation reports are in-memory only; there is no JSON/CSV export yet.
- No learning-rate scheduler, warmup, early stopping, gradient accumulation,
  mixed precision, or epoch shuffling yet.
- Generation is greedy only and has no KV cache.
- No sampling, beam search, stop tokens, padding masks, or variable-length
  batched prompts.
- Dataset loading is local only and does not implement packing or caching.
- Language-model checkpoints require the exact saved Transformer configuration;
  there is no model-shape migration or export format.
- Autodiff and training use Flex CPU only; GPU paths are not configured.
- The Android/Exynos build and release binary size have not been measured.
