# MiniJarvis architecture notes — Parts 1–6C

## Context

- Development machine: Linux sandbox for Parts 1–5B; Windows 11, Ryzen 7
  7735HS, RTX 4050 Laptop, 16 GB RAM for the primary desktop workflow.
- Target device: Samsung Galaxy A16, 4 GB RAM, Exynos CPU.
- Languages: Tamil, English, and Tamil-English code-switching.
- Hard constraints: fully offline, no pretrained model downloads, no external AI
  APIs, no cloud inference.

## Workspace decision

The project is a Cargo workspace with four library crates:

| Crate | Purpose | Framework |
| --- | --- | --- |
| `mj-burn` | Neural networks and causal LM training using Burn | Burn 0.22.1 |
| `mj-pure` | Neural-network implementation with hand-written ops | None (std only) |
| `mj-tokenizer` | Character-level and byte-level BPE Tamil + English tokenizer | None (std only) |
| `mj-dataset` | Local corpus, dataset, and character/byte-BPE benchmark pipeline | `mj-tokenizer`, `serde_json`, `thiserror` |

`mj-pure` does not depend on `mj-burn` and is not a test harness for it. It is a
separate reference implementation so the two approaches can later be compared
for accuracy, performance, binary size, and portability on the target phone.
`mj-tokenizer` is a standalone text-processing crate. `mj-dataset` depends on
`mj-tokenizer` but not on either neural-network crate. Part 5C makes `mj-burn`
depend on `mj-tokenizer` and `mj-dataset` for end-to-end language-model
training; `mj-dataset` still does not depend on Burn.

## Burn version and backend verification

Checked against the official Burn documentation and crates.io on 2026-12-05:

- Current stable `burn` release: **0.22.1** (`0.23.0-pre.3` is a pre-release).
- Burn 0.22.1 declares `rust-version = "1.95"`; the local toolchain is 1.99.0.
- Burn 0.22 changed the model API: models are plain structs that derive
  `Module`, and tensors carry rank plus a runtime `Device` instead of a
  compile-time backend type parameter.
- Official backend table:
  - `flex`: pure-Rust CPU, `std`/`no_std`/WASM, `Device::flex()`
  - `cpu`: CubeCL CPU/JIT, `Device::cpu()`
  - `ndarray`: **deprecated** since 0.22; use `flex`
  - `wgpu` / `vulkan` / `metal`: GPU backends
  - `cuda` / `rocm`: vendor GPU backends
  - `tch`: LibTorch backend, deprecated

### Selected configuration

```toml
burn = { version = "0.22.1", default-features = false, features = ["std", "flex", "optim"] }
```

Reasons:

1. `flex` is pure Rust and portable to CPU-only Android; no Vulkan driver or
   native BLAS is required.
2. It works on the development machine for `cargo check`/`cargo test` without a
   GPU.
3. `default-features = false` avoids unrelated backends. Part 1 initially
   enabled only `std` and `flex`; Part 3 adds `optim`, which enables Burn's
   autodiff and optimizer stack without enabling training/metrics or a GPU
   backend.
4. `ndarray` was rejected because Burn 0.22 marks it deprecated.

## Part 1 — neural-network scope

Both crates initially implemented only a small two-layer perceptron:

- `mj-burn`: Burn `Linear` + `Relu` + `Linear`.
- `mj-pure`: hand-written `Matrix`, `Dense`, `relu`, `softmax_rows`, and `Mlp`.

This proved the workspace, dependency choices, logging, errors, and test setup
without prematurely implementing the assistant.

## Part 2 — hand-written math and training primitives

### Matrix operations

`Matrix` remains a row-major `f32` matrix. Part 2 adds element-wise `add`,
`sub`, and `hadamard`, matrix `transpose`, scalar `scale`, `scalar`, `sum`,
`mean`, and in-place `set`. Binary operations require identical shapes and
return typed shape errors rather than broadcasting implicitly.

### Activations and losses

- **ReLU:** `max(x, 0)` element-wise.
- **GELU:** tanh approximation
  `0.5x(1 + tanh(sqrt(2/pi)(x + 0.044715x^3)))`, with the matching derivative
  used by autograd.
- **Softmax:** stable per-row softmax obtained by subtracting the row maximum
  before exponentiation.
- **Log-softmax:** stable `x - logsumexp(x)` per row.
- **Layer norm:** normalization over the last axis using biased variance
  (`1/N`), then `gamma * x_hat + beta`. `gamma` and `beta` have shape
  `[1, cols]`.
- **Cross-entropy:** mean over rows, computed from logits as
  `logsumexp(logits) - logits[target]`, which avoids explicit probability
  underflow.

### Reverse-mode autograd

`Var` wraps `Rc<RefCell<Node>>`. Leaf values store data and an optional
accumulated gradient. Each non-leaf operation records its parents and a closure
that maps an upstream gradient to one gradient per parent.

`backward()`:

1. Requires a `1x1` scalar root.
2. Builds a reverse topological ordering by DFS from the root.
3. Seeds the root gradient with `1.0`.
4. Propagates gradients in reverse order through each operation's backward
   closure.
5. Accumulates into each node's persistent gradient.

Gradients remain until `zero_grad()` is called, so repeated backward passes
accumulate. Constants (`requires_grad = false`) neither receive gradients nor
are traversed as parents. The engine intentionally uses small graph objects and
clear code over performance; the target graphs are tiny during development and
the phone has only 4 GB RAM.

Supported differentiable operations: `add`, `sub`, `mul`, `matmul`, `transpose`,
`scale`, `relu`, `gelu`, `softmax_rows`, `log_softmax_rows`, `layer_norm`,
`cross_entropy_with_logits`, `sum`, and `mean`.

### Gradient checking

`check_gradients(params, loss_fn, eps, tolerance)` validates analytic gradients
against central finite differences:

```text
numeric = (loss(theta + eps) - loss(theta - eps)) / (2 * eps)
```

It compares absolute error and relative error with denominator
`max(|analytic|, |numeric|, 1)`. The check fails only when **both** errors exceed
the tolerance, avoiding false failures on near-zero gradients. Parameters are
restored even when the check or the loss function returns an error.

### Optimizers and clipping

- **SGD:** `theta <- theta - lr * grad`.
- **Adam:** bias-corrected first and second moments, with default
  `beta1=0.9`, `beta2=0.999`, `eps=1e-8`. State is keyed by stable `Var`
  identity and validated against parameter shapes.
- **AdamW:** the same Adam moments with **decoupled** weight decay,
  `theta <- theta - lr * (m_hat / (sqrt(v_hat) + eps) + weight_decay * theta)`.
- **Global-norm clipping:** computes `sqrt(sum(g^2))`, then scales all
  gradients when the norm exceeds `max_norm`.
- **Value clipping:** clamps every gradient element to
  `[-max_value, max_value]`.

Hyperparameters are validated before use. Optimizers skip parameters without a
gradient, allowing frozen parameters or conditional updates.

## Part 3 — Burn training foundation

Part 3 extends only `mj-burn`; `mj-pure` remains the reference implementation
from Part 2.

### Components

- `TokenEmbedding` wraps Burn `Embedding` and validates vocabulary/width
  dimensions and non-empty token sequences.
- `SelfAttention` wraps Burn `MultiHeadAttention` and validates head division,
  dropout, sequence length, and `d_model`.
- `FeedForward` wraps Burn `PositionWiseFeedForward`, which uses a GELU
  activation and dropout between the two linear layers.
- `residual` adds two tensors of identical shape and returns a typed error for
  shape mismatches.
- Layer normalization is exercised through the Burn attention and feed-forward
  building blocks; Part 3 did not add a separate wrapper.

Part 3 provided reusable sequence-model pieces without positional encoding, a
full Transformer stack, or a language model.

### Training

`Classifier` is a small trait over Burn modules that maps `[batch, features]`
to logits. `Mlp` implements it, and other models can implement it without
changing `Trainer`.

`Trainer`:

1. validates its configuration and requires an autodiff-enabled model device;
2. builds Adam, optionally with global-norm gradient clipping;
3. computes the mean cross-entropy loss per batch;
4. calls `loss.backward()`, converts the result with
   `GradientsParams::from_grads`, and applies `optimizer.step`;
5. records per-epoch losses, initial/final validation-mode loss, and steps.

`Trainer::predict` and `evaluate_loss` switch a model clone to validation mode
so dropout is disabled. Training itself leaves dropout enabled.

### Checkpoints

Model parameters use `Module::save_file`/`try_load_file` and Burn's burnpack
module record. Optimizer state uses `ModuleOptimizer::save`/`load`, which
preserves Adam moments and step counters. Checkpoints therefore contain both
model and optimizer state; model-only helpers are available separately.

### Experiment and verification

The `mj-burn-train` example trains a 4→16→3 `Mlp` on 72 deterministic synthetic
samples for 120 epochs (1,080 mini-batch Adam steps). On the development
machine it reduced loss from about `1.1455` to `1.77e-5`, reached accuracy
`1.0`, took about `0.98–0.99 s`, and peaked at `17,180 KB` RSS. The model
checkpoint was `1,292 bytes` and the optimizer checkpoint about `3.2 KB`.

Part 3 verification adds 7 component tests and 4 training/checkpoint tests in
`mj-burn`, on top of the existing 3 forward tests and the `mj-pure` suite.

## Part 4 — decoder-only Transformer

Part 4 composes the Part 3 components into a decoder-only language-model
architecture. It does not add a tokenizer, dataset pipeline, or training run.

### Positional encoding

`PositionalEncoding` computes the standard sinusoidal table on demand:

```text
PE(pos, 2i)     = sin(pos / 10000^(2i / d_model))
PE(pos, 2i + 1) = cos(pos / 10000^(2i / d_model))
```

The tensor is `[sequence, d_model]` and is unsqueezed to
`[1, sequence, d_model]` before broadcast addition to
`[batch, sequence, d_model]`. The sequence length must be nonzero and no
greater than `max_seq_len`. Computing the table per forward pass avoids storing
a non-parameter tensor in the module record; it is cheap for the planned small
context sizes.

### Layer normalization

`LayerNorm` wraps Burn `LayerNorm` with a typed MiniJarvis configuration.
Burn provides learnable `gamma` and optional `beta`, biased variance over the
last axis, and an epsilon for numerical stability. The wrapper validates a
positive width and epsilon and rejects zero-sized or wrong-width inputs.

### Causal self-attention

`SelfAttentionConfig` gained a `causal` flag and `with_causal` builder. When
enabled, the forward pass creates Burn's autoregressive mask for
`[batch, sequence, sequence]` and passes it as `mask_attn`. Burn fills masked
future scores with its minimum float before softmax, so position `t` cannot
attend to positions greater than `t`.

The existing non-causal behavior is preserved as the default.

### Transformer block

`TransformerBlock` is pre-norm:

```text
x = x + dropout(attention(layer_norm(x)))
x = x + dropout(feed_forward(layer_norm(x)))
```

Attention is always causal in this block. Dropout is applied to both residual
branches and also inside Burn attention and feed-forward modules. Calling
`Module::valid()` clears the dropout training flags for evaluation. Calling
`Module::no_grad()` alone does not disable dropout.

### Transformer model and head

`Transformer` holds:

- `TokenEmbedding`;
- `PositionalEncoding`;
- `Vec<TransformerBlock>`;
- final `LayerNorm`;
- `LanguageModelHead`.

`LanguageModelHead` is a `Linear` projection from `d_model` to `vocab_size`.
The forward path is:

```text
[batch, sequence] -> [batch, sequence, d_model]
                  -> [batch, sequence, d_model]
                  -> [batch, sequence, vocab_size]
```

Input IDs are checked against the vocabulary, and sequence length is checked
against `max_seq_len`.

`TransformerConfig::small()` provides the starting CPU configuration: vocabulary
`1024`, width `128`, 2 layers, 4 heads, feed-forward width `512`, context `128`,
and dropout `0.1`.

### Greedy generation

`Transformer::generate` switches a clone into validation mode, validates the
prompt, checks that prompt length plus `max_new_tokens` fits the context, and
repeatedly takes the argmax over the last position's vocabulary logits. It
returns the prompt plus new token IDs. There is no sampling, beam search, stop
token, or KV cache.

### Part 4 tests

`crates/mj-burn/tests/transformer.rs` adds 11 tests for positional shapes,
layer normalization, causal masking, future-token leakage, block/model shapes,
invalid IDs, context limits, greedy generation, and training/inference dropout
behavior.

## Part 5A — character-level tokenizer

`mj-tokenizer` is a standalone baseline tokenizer. It does not consume Burn
tensors and adds no dependency on either neural-network crate. Its only external
dependency is `thiserror`.

### Vocabulary model

Each Unicode scalar value is one character token. The vocabulary reserves:

| Token | Id |
| --- | ---: |
| PAD | 0 |
| UNK | 1 |
| BOS | 2 |
| EOS | 3 |

Discovered characters start at id 4. `Vocabulary::from_chars` deduplicates and
sorts characters by Unicode scalar value, so vocabulary construction is
deterministic for the same set of local texts.

Tamil text remains a sequence of Unicode scalar values, including combining
marks. Decoding concatenates those values, which preserves the original UTF-8
text. The tokenizer deliberately avoids case folding, Unicode normalization,
and whitespace collapsing because they would break exact round-trips.

### Encoding and decoding

`Tokenizer::encode` inserts BOS/EOS only when enabled by `TokenizerConfig`.
Characters absent from the vocabulary map to UNK. `Tokenizer::decode` skips PAD,
BOS, and EOS and renders UNK as `U+FFFD`; ids outside the vocabulary return
`MjTokenizerError::InvalidTokenId`.

### Persistence

Vocabulary and tokenizer files are line-oriented text with a versioned header.
Special-token ids are explicit, and character records store decimal Unicode
scalar values, so spaces, tabs, newlines, `#`, and Tamil characters require no
escaping. `Vocabulary::save`/`load` persist only the vocabulary.
`Tokenizer::save`/`load` also preserve the BOS/EOS configuration. Loading
verifies the header, fixed special-token ids, duplicate ids/characters, valid
Unicode scalar values, and contiguous character ids.

### Part 5A tests

`crates/mj-tokenizer/tests/tokenizer.rs` adds 11 tests for English, Tamil,
mixed Tamil + English, numbers and punctuation, whitespace, Unicode round-trip,
unknown characters, empty input, vocabulary/tokenizer save/load, special-token
handling, and invalid decode ids. These bring the workspace total to 81 tests.

## Part 5B — local dataset pipeline

`mj-dataset` prepares local text for causal language-model training. It is
separate from Burn and only depends on `mj-tokenizer`, `serde_json`, and
`thiserror`.

### Loading and validation

- `.txt` files are read as one UTF-8 document per file.
- `.jsonl` files are streamed line by line with `BufReader`.
- JSONL blank lines are skipped.
- JSONL records are JSON objects; the configurable text field defaults to
  `text`.
- Invalid UTF-8, malformed JSON, missing fields, and non-string fields return
  typed errors with the source path and line number where available.
- TXT invalid UTF-8 reports the byte offset and resulting line.

`.txt` loading necessarily reads one complete document into memory. JSONL
loading and dataset construction are streaming: only one source record or
document is held while it is cleaned, split, tokenized, and chunked.

### Cleaning and document splitting

`CleaningConfig` independently controls line-ending normalization, removal of
control characters except newline/tab, whitespace collapsing, and whole-text
trimming. The default preserves the source exactly. Cleaning never normalizes
Unicode or removes combining marks, so Tamil text remains intact.

`DocumentSplitConfig` can keep each loaded record as one document or split by a
configured delimiter with a minimum character count. Split document ids append
a deterministic `#index`. The `blank_line` helper uses `\n\n` after line-ending
normalization.

### Splitting and chunking

`SplitConfig` contains a validation fraction and seed. `stable_hash(seed,
document_id)` selects a bucket, and the whole document is assigned to train or
validation before tokenization and chunking. Every chunk therefore carries the
document id and one split; overlapping windows from one document cannot appear
in both splits.

For fixed sequence length `N`, the tokenizer output for a document is sliced
into overlapping windows of `N + 1` ids with a configurable stride. Each window
becomes:

```text
input  = window[0..N]
target = window[1..N + 1]
```

Documents shorter than `N + 1` are counted as skipped. Empty documents are
counted and do not produce samples.

### Dataset and batching

`Dataset::from_documents` processes an in-memory document iterator.
`Dataset::from_paths` uses the streaming loader. The resulting `Dataset` stores
`NextTokenSample` values with document id, split, input, and target, plus
`DatasetStatistics` for loaded/split/empty documents, split document and token
counts, skipped short documents, and sequence counts. `batches` and
`Dataset::{train_batches, validation_batches}` create small in-memory
`NextTokenBatch` values with configurable batch size. There is no epoch
shuffling, padding, packing, caching, or background prefetch yet.

### Part 5B tests

`crates/mj-dataset/tests/dataset.rs` adds 16 integration tests for TXT and
JSONL loading, custom fields, invalid records, Tamil and mixed-language
preservation, cleaning, document splitting, invalid UTF-8, deterministic
splitting, document-level leakage prevention, chunking, next-token alignment,
empty documents, statistics, batching, path integration, and configuration
validation. The workspace total at the end of Part 5B was 97 tests.

## Part 5C — causal language-model training

Part 5C integrates `mj-tokenizer`, `mj-dataset`, the Burn Transformer, Burn
autodiff, and Adam. The model trains from random initialization on local
next-token batches. This is a small CPU training and checkpoint pipeline, not a
production pretraining system.

### Training flow

```text
local text
  -> Tokenizer
  -> Dataset windows
  -> NextTokenBatch input/target ids
  -> Transformer forward: [batch, sequence, vocab] logits
  -> causal language-model loss
  -> backward through the complete Transformer
  -> optional global-norm gradient clipping
  -> Adam step
  -> train/validation loss, token count, cumulative steps
```

`LanguageModelTrainer::fit_dataset` uses `Dataset::{train_batches,
validation_batches}` with the trainer's batch size. `fit` and
`fit_with_validation` accept pre-batched `NextTokenBatch` values directly.
Validation runs on a `valid()` model clone, so dropout is disabled.

### Loss

`causal_language_model_loss` accepts logits `[batch, sequence, vocab_size]` and
targets `[batch, sequence]`. It:

- rejects empty batches, empty sequences, and empty vocabularies;
- rejects target shapes that do not exactly match batch and sequence;
- rejects negative targets and ids outside the vocabulary;
- checks the `batch * sequence` token count for overflow;
- flattens positions into `[batch * sequence, vocab_size]`;
- applies numerically stable log-softmax;
- gathers the target log-probability at every position;
- negates and averages over all tokens.

Dataset batches are fixed length and have no padding, so every target position
contributes to the mean. The transformer's causal attention prevents each
position from seeing future target tokens.

### Trainer

`LanguageModelTrainerConfig` contains epochs, learning rate, optional
global-norm clipping, and the dataset batch size. `LanguageModelTrainingReport`
contains epoch and step counts, train token count, per-epoch train and
validation losses, and initial/final train and validation losses.

The trainer requires parameters on an autodiff device. It uses Burn Adam,
`GradientsParams::from_grads`, and `ModuleOptimizer::step`. The classifier
`Trainer` and its `Batch` API are unchanged; language-model training has its own
batch conversion and loss path.

### Checkpoints

Language-model checkpoints are directories containing:

| File | Contents |
| --- | --- |
| `model.bpk` | Transformer parameters |
| `optimizer.bpk` | Adam moments and optimizer state |
| `metadata.txt` | Version, cumulative step, trainer config, model config |

The metadata file begins with `minijarvis-lm-checkpoint 1`. Loading validates
the version and exact Transformer configuration, restores model and optimizer
records, restores the cumulative step count, and resumes with the saved trainer
configuration. The optimizer is rebuilt from the saved gradient-clipping
configuration before its state is loaded.

### Part 5C tests and experiment

`crates/mj-burn/tests/language_model.rs` adds 10 tests:

1. cross-entropy expected value;
2. numerical stability for large logits;
3. target-shape rejection;
4. invalid target-id rejection;
5. backpropagation through the complete Transformer;
6. overfitting a tiny deterministic batch;
7. optimizer parameter updates and cumulative step counting;
8. deterministic validation without dropout plus validation reporting;
9. model/optimizer/step/config checkpoint round-trip;
10. Tamil + English tokenizer, dataset, training, and generation integration.

The `mj-burn-lm-train` example trains a 2-layer, 4-head, width-128,
feed-forward-512 Transformer with context length 128 and batch size 2 on a local
Tamil + English corpus. The observed debug-build run used 6 epochs and 24 Adam
steps. Training loss fell from `4.423379626` to `1.290117792`; validation loss
moved from `4.421975422` to `4.083799839`. The training loop took `14.883 s`,
process wall time was `15.28 s`, and peak RSS was `115,092 KB` (~`112.4 MiB`).
Greedy output was not fluent language.

The workspace total after Part 5C is 107 tests.

## Part 5D — language-model evaluation

Part 5D adds `mj-burn/src/evaluation.rs`. It evaluates existing next-token
datasets and batches without changing training code.

`EvaluationConfig` selects batch size and dataset split. `EvaluationReport`
stores mean cross-entropy loss, optional perplexity (`exp(loss)`), token-level
accuracy, total tokens, and total batches. `EvaluationComparison` stores deltas
against a baseline report.

`LanguageModelEvaluator`:

- validates config and model device;
- validates tokenizer vocabulary size against model vocabulary;
- optionally loads a model checkpoint (`load_language_model_checkpoint_model`);
- prepares dataset batches as int tensors on the model device with the same
  shape/context/vocabulary checks as training;
- runs a `valid()` model clone (dropout disabled), with no backward pass or
  optimizer step;
- computes stable cross-entropy, argmax token accuracy, and token-weighted
  totals;
- rejects empty datasets/batches and non-finite logits/loss.

`validate_disjoint_documents` checks that evaluation document ids do not overlap
training document ids. This is a guard for held-out evaluation; it does not
replace careful corpus curation.

Observed held-out example: Tamil loss/PPL/acc 3.923731062/50.588843/0.194444,
English 3.559075942/35.130719/0.125000, mixed 2.882658508/17.861696/0.250000,
combined 3.468564303/32.090637/0.181452, deterministic true. The corpus is tiny
and not evidence of language understanding.

The workspace total after Part 5D is 117 tests.

## Part 6A — byte-level BPE tokenizer

Part 6A adds `mj-tokenizer/src/bpe.rs` alongside the Part 5A character
tokenizer. It does not modify the existing character vocabulary, tokenizer
configuration, or special-token API, and it is not connected to `mj-dataset` or
the Burn training/evaluation pipeline yet.

### Vocabulary and ids

`ByteBpeTokenizer` reserves the same special ids and then includes all 256 raw
byte values:

| Token | Id |
| --- | ---: |
| PAD | 0 |
| UNK | 1 |
| BOS | 2 |
| EOS | 3 |
| Raw byte `0x00` | 4 |
| Raw byte `0xFF` | 259 |
| Learned merges | 260 upward |

The minimum target vocabulary size is `260`. Learned merge ids are contiguous
in training order, and `BpeTrainConfig` controls the target size and minimum
pair frequency. `ByteBpeConfig` independently controls BOS/EOS insertion.

### Training and encoding

Training converts each input document to raw UTF-8 byte-token ids. Documents
remain separate sequences, so no pair is counted or merged across a document
boundary. Pair counts use a `BTreeMap`; the most frequent pair wins, and equal
counts are broken by the lexicographically lower pair of token ids. Training
stops when the target vocabulary size is reached or the best count is below
`min_pair_frequency`. Each accepted pair receives the next contiguous merge id.

Encoding starts from the raw bytes and repeatedly applies the lowest-rank
available merge. Since merge ids increase in training order, the lowest id is
the earliest learned merge. Because all 256 bytes are present, valid UTF-8 text
never encodes to UNK. BOS/EOS are inserted only when configured. No Unicode
normalization, case folding, whitespace collapsing, or language-specific
segmentation is performed, so valid input round-trips exactly.

Decoding concatenates the byte sequences represented by the token ids, skips
PAD/BOS/EOS, and renders UNK as `U+FFFD`. Unknown ids return
`MjTokenizerError::InvalidTokenId`; manually constructed byte sequences that do
not form UTF-8 return `MjTokenizerError::InvalidUtf8`.

### Persistence

BPE files are line-oriented text with a versioned header, BOS/EOS flags, four
special-token records, 256 byte records, and merge records. Saving is
deterministic. Loading verifies the header, supported version, duplicate
version/BOS/EOS records, fixed special-token ids, complete byte coverage,
contiguous merge ids, unknown merge references, duplicate merge pairs, and
special-token ids inside merges. Token byte sequences are rebuilt from the
validated rules.

### Comparison and tests

`crates/mj-tokenizer/examples/tokenizer-compare.rs` trains both tokenizers on the
same Tamil + English corpus and checks exact round-trips. On this machine the
character vocabulary was 62 and the BPE vocabulary was 314 with 54 merges. The
same six cases totaled 287 UTF-8 bytes, 236 character tokens, and 148 BPE
tokens. This is a token-count comparison on a tiny local corpus, not a language
quality claim.

`crates/mj-tokenizer/tests/bpe.rs` adds 13 tests covering all 256 bytes, Tamil
and English round-trips, whitespace/punctuation/combining marks, unseen
Unicode, BOS/EOS, invalid ids, deterministic training and serialization,
save/load, malformed and duplicate records, frequency tie-breaking, document
boundaries, vocabulary limits, and special-token merge rejection. The workspace
total after Part 6A is 130 tests.

## Part 6B — BPE dataset integration

Part 6B adds `mj-dataset/src/tokenizer.rs` with a small `DatasetTokenizer` trait
implemented by both `Tokenizer` and `ByteBpeTokenizer`, plus a `TokenizerKind`
identifier (`Character`, `ByteBpe`). The trait exposes encoding, vocabulary
size, special tokens, and BOS/EOS flags. Its contract requires encoded ids to be
inside the vocabulary and encoding to leave tokenizer state unchanged.

Existing character constructors keep their signatures and delegate through the
same internal builder. BPE-specific constructors accept an already-trained
`ByteBpeTokenizer`:

- `Dataset::from_documents_with_bpe`;
- `Dataset::from_path_with_bpe`;
- `Dataset::from_paths_with_bpe`;
- `Dataset::from_paths_with_loader_and_bpe`.

`Dataset::from_documents_with_tokenizer` exposes the internal abstraction for
tests and future tokenizers. Dataset construction validates the vocabulary size,
special-token ids, and every encoded token id, returning
`MjDatasetError::InvalidTokenId` with the document id when an id is out of
range.

The pipeline shape is unchanged: clean, optionally split, assign a split by
document id, encode each document independently, then emit
`sequence_length + 1`-token windows where the first ids are input and the
shifted ids are target. Windows never span documents. BPE training is not part
of dataset construction; callers must train the tokenizer separately on training
documents only. `SplitConfig::assign` is public so callers can identify those
documents before training.

`Dataset` stores only small tokenizer/configuration metadata. `DatasetMetadata`
is computed on demand from that plus `DatasetStatistics`, avoiding duplicate
sample/token counters. It includes tokenizer kind, vocabulary size, BOS/EOS
flags, sequence length, stride, document counts, sample counts, token counts,
and their train/validation breakdowns. Batch generation is unchanged, including
partial final batches.

`crates/mj-dataset/examples/dataset-tokenizer-compare.rs` trains both tokenizers
on the same 17 training documents from a 24-document Tamil + English corpus. At
sequence length 8 and stride 4, the character dataset produced 383 train and
145 validation samples from 2,270 source tokens; the BPE dataset produced 102
train and 74 validation samples from 860 source tokens. Vocabulary sizes were
72 and 384 (124 merges). Construction took 0.000574 s and 0.035846 s
respectively in the final observed debug run. The example verifies aligned samples,
vocabulary bounds, batches, and both splits; it does not claim better language
quality from fewer tokens.

`crates/mj-dataset/tests/bpe_dataset.rs` adds 20 tests covering Tamil, English,
mixed text, empty/short documents, next-token alignment, sequence length and
stride, partial batches, train/validation separation, cross-document windows,
tokenizer immutability, validation-document exclusion, invalid ids and
vocabulary mismatch, character compatibility, determinism, statistics and
metadata, multiple windows, BOS/EOS behavior, local paths, split document ids,
and learned-merge samples. The workspace total after Part 6B is 150 tests.

## Part 6C — corpus preparation and tokenizer benchmarking

Part 6C adds `mj-dataset/src/corpus.rs` and `mj-dataset/src/benchmark.rs`.
`CorpusConfig` combines the existing loader, cleaning, document-splitting, and
split configuration. `Corpus::from_directory` recursively discovers `.txt` and
`.jsonl` files in deterministic sorted order; `Corpus::from_documents` supports
tests and the demonstration corpus. Unsupported files, symlinks, invalid UTF-8,
malformed JSONL, and missing/non-string text fields become typed
`CorpusIssue` values instead of silent drops.

The corpus retains original loaded documents for auditing and separately stores
cleaned, optionally split `CorpusDocument` values for splitting, tokenizer
training, and benchmarking. Each prepared document records its original index,
assigned split, and duplicate group.

Exact duplicates are grouped by cleaned-text equality. The lexicographically
smallest document id is canonical, and the whole group receives
`SplitConfig::assign(canonical_id)` before tokenizer training. The audit reports
duplicate groups/documents, groups that would cross a naive per-document split,
and documents crossing the final split (expected zero). Near-duplicate
detection is out of scope.

`CorpusAudit` also records original/cleaned UTF-8 bytes, empty and
whitespace-only documents, invalid records, Unicode scalar-value length
statistics (average/min/median/p90/p99/max), and approximate Tamil, Latin,
digit, punctuation, whitespace, and other code-point counts. It records
documents containing Tamil, Latin, or both scripts. The classifier is a fixed
Unicode-range script audit, not language identification; Tamil marks and Tamil
digits count as Tamil because classification order is Tamil, Latin, numeric,
punctuation, whitespace, other. Percentiles use nearest rank.

`CorpusBenchmark::run` trains the character vocabulary and byte-level BPE only
from `corpus.training_texts()`, then encodes the same prepared documents with
both frozen tokenizers. The BPE vocabulary and minimum pair frequency are
explicit configuration. Datasets are built with the corpus's already-assigned
splits through the new borrowed-document API
`Dataset::from_assigned_document_refs_with_tokenizer`, so the benchmark neither
reassigns splits nor clones every document.

For each tokenizer the benchmark reports vocabulary size, BPE merge count,
tokenizer-training time, dataset-construction time, UTF-8 bytes, train and
validation token counts, average and distribution of tokens per document, and
train/validation sample counts. Comparison fields cover the character/BPE token
ratio, BPE token reduction fraction, and UTF-8 bytes/token. It verifies token
accounting, vocabulary bounds, next-token alignment, disjoint split document
ids, and duplicate-group consistency. Peak RSS comes from
`/proc/self/status` `VmHWM` on Linux.

Reports use format `minijarvis-corpus-tokenizer-benchmark` version `1`, include
configuration and verification metadata, and never include raw corpus text.
Source paths and issue messages may still be private metadata. Tokenized samples
are held in `Vec`s during measurement and are not written to disk; both original
and cleaned source text stay in memory, so this is not a packed or
memory-mapped corpus store.

The required example is
`crates/mj-dataset/examples/corpus-tokenizer-benchmark.rs`. With no `--corpus`,
it builds a demonstration-only Tamil + English corpus and labels the result
accordingly. With `--corpus`, it reads a local directory. CLI options include
report path, validation fraction, seed, sequence length, stride, BPE target
vocabulary, minimum pair frequency, JSONL text field, and cleaning mode.

The observed demonstration run had 80 documents (74/6 train/validation),
21,202 cleaned UTF-8 bytes, four exact duplicate documents in four groups, and
no duplicate crossing either the naive or final split. Character vocabulary was
88; BPE vocabulary was 512 with 252 merges. Character/BPE total tokens were
16,340 vs 2,688; samples were 3,631/323 vs 484/57; the token ratio was 6.079,
BPE reduction 0.835, and UTF-8 bytes/token 1.298 vs 7.888. Peak RSS was 4,160
KB; direct debug-example wall time was about 1.74 s. These measure compression
and runtime only, not language quality.

`crates/mj-dataset/tests/corpus_benchmark.rs` adds 20 tests for script/category
counts, empty and whitespace-only documents, exact duplicate groups,
deterministic directory order, duplicate-aware split consistency, naive/final
crossing reports, invalid UTF-8, malformed JSONL, custom JSONL fields,
character/BPE consistency, vocabulary bounds, training-only fitting,
validation isolation, reproducibility, length percentiles, empty corpora, large
documents, and absence of raw corpus text from JSON. The workspace total after
Part 6C is 170 tests.

## Logging

- `mj-burn` and `mj-pure` libraries use the `tracing` facade only.
- `mj-burn` logs classifier and language-model epochs, train/validation losses,
  token counts, and optimizer steps at `info`/`debug` levels.
- `mj-tokenizer` and `mj-dataset` do not log; they are deterministic
  text-processing crates.
- Examples/tests configure `tracing-subscriber` with `EnvFilter`, so
  `RUST_LOG=debug` controls output.
- No global subscriber is installed by library code, which keeps embedding in a
  future Android/JNI host flexible.

## Error handling

- `thiserror` provides typed errors in all four crates.
- Configuration and shape validation happen before matrix/Burn operations,
  returning errors rather than panicking where practical.
- Matrix indexing has both `Option`-returning and error-returning variants.
- Part 2 adds typed errors for binary-shape mismatches, scalar requirements,
  gradient-shape mismatches, backward arity, invalid targets, layer-norm shapes,
  invalid hyperparameters, missing gradients, gradient-check failures, and
  optimizer-state shape mismatches.
- Part 5A adds typed errors for tokenizer I/O, malformed vocabulary files, and
  invalid token ids during decode.
- Part 6A adds typed errors for invalid BPE configuration, malformed BPE files,
  invalid token ids, and decoded byte sequences that are not valid UTF-8.
- Part 6B adds `MjDatasetError::InvalidTokenId` for tokenizer/dataset vocabulary
  mismatches, including the offending document id.
- Part 6C adds `MjDatasetError::Tokenizer` to wrap tokenizer errors during corpus
  benchmarking. Corpus loading records malformed, unsupported, and
  non-followable input as typed `CorpusIssue` values instead of returning early
  or silently dropping records.
- Part 5B adds typed errors for dataset I/O, unsupported formats, invalid
  UTF-8, malformed JSONL records and fields, and invalid dataset configuration.
- Part 5C adds typed errors for language-model target shapes and ids, dataset
  conversion, language-model configuration, checkpoint metadata, and checkpoint
  I/O. Dataset errors convert into `MjBurnError::Dataset`.

## Directories reserved for later parts

- `datasets/`: local corpora; ignored by git.
- `tokenizer/`: vocabulary/config assets for Tamil, English, and code-switching,
  including files saved by `mj-tokenizer`.
- `checkpoints/`: training state; ignored by git.
- `models/`: exported weights; ignored by git.
- `tests/`: reserved for cross-crate integration tests and shared fixtures.
- `docs/`: design notes.

## Known limitations / open items

- The Android build target (Exynos ABI) has not been configured or tested yet.
- Part 4 provides a Transformer architecture; tokenizer, dataset, and
  language-model training arrive in Parts 5A–5C. There is no assistant runtime,
  quantization, or Android packaging yet.
- Generation is greedy only and recomputes the full prefix because there is no
  KV cache.
- No pretrained or downloaded weights are used anywhere.
- The `flex` backend is CPU-only by design; GPU acceleration on the RTX 4050 is
  not used.
- Part 2 and Part 3 training validation uses tiny synthetic classifiers, not a
  real language-model training run.
- Part 4 does not add a tokenizer, real dataset pipeline, Transformer training
  run, sampling strategies, KV cache, learning-rate scheduler, validation split,
  checkpoint manifest, or Android build. Parts 5A–5C add tokenizer, dataset,
  validation, training, and checkpoint metadata.
- Part 5A is the character-level baseline. Part 6A adds byte-level BPE with
  deterministic training and versioned persistence, Part 6B integrates BPE into
  dataset construction, and Part 6C adds corpus auditing and character-vs-BPE
  benchmarking. BPE is not yet used by language-model training or evaluation.
  No subword regularization, vocabulary pruning, Unicode normalization,
  corpora download, near-duplicate detection, or dataset packing is implemented.
- Part 6C keeps the original and cleaned corpus in memory and holds tokenized
  samples in memory while measuring. It reports approximate Unicode script
  counts, not language detection; exact cleaned-text duplicates only; no
  memory mapping, parallel tokenizer training, packing, caching, or
  distributed processing. Benchmark reports contain no raw corpus text but may
  contain source paths and error messages.
- Part 5B is a local dataset pipeline. It does not implement dataset packing,
  memory-mapped storage, shuffled epochs, padding, caching, or prefetch. TXT
  loading reads one complete file as one document; JSONL records and dataset
  construction are streamed.
- Part 5C training is tiny CPU experimentation, not production pretraining. It
  trains from random initialization and does not use pretrained weights.
- The LM example validates the training path but does not produce fluent Tamil
  or English. Its small corpus, small model, and short run are insufficient for
  useful language quality.
- No learning-rate scheduler, warmup, early stopping, gradient accumulation,
  mixed precision, shuffled epochs, dataset packing, or KV cache exists yet.
- Checkpoint loading requires the exact saved Transformer configuration and
  restores the saved trainer configuration; it does not migrate between model
  shapes.
