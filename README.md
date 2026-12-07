# MiniJarvis

MiniJarvis is a fully offline personal AI assistant for **Tamil, English, and
Tamil-English code-switching**. It is designed to run locally on a
Samsung Galaxy A16 (4 GB RAM, Exynos CPU) without external AI APIs, cloud
services, or pretrained model downloads.

> **Status: Part 9 — real Tamil & English corpus preparation and baseline training.**
> Parts 1–8 established the workspace, math, autograd, Transformer, character
> and byte-level BPE tokenizers, dataset pipeline, causal LM training,
> bits-per-byte evaluation, checkpoint metadata v2, deterministic tokenizer
> artifact packaging, CPU inference, and the Model Evaluation Framework. Part 9
> adds `PreparedCorpus` (deduplication, whitespace normalization, and 3-way
> Train/Validation/Test splitting), `datasets/starter_ta_en.jsonl`,
> `docs/DATASET_SOURCES.md`, and `run_baseline_training` /
> `mj-burn-train-baseline` with safe non-overwriting checkpoints and resume
> support. No quantization or Android packaging is implemented yet.

## Workspace layout

```text
.
├── Cargo.toml                 # workspace manifest
├── crates/
│   ├── mj-burn/               # neural networks and LM training via Burn
│   │   ├── examples/{mj-burn-smoke,mj-burn-train,mj-burn-transformer}.rs
│   │   ├── examples/mj-burn-lm-train.rs
│   │   ├── examples/mj-burn-lm-eval.rs
│   │   ├── src/{lib,error,model,components,experiment,training}.rs
│   │   ├── src/{positional,normalization,transformer,generation}.rs
│   │   ├── src/{language_model,lm_training,evaluation}.rs
│   │   └── tests/{forward,components,training,transformer,language_model,evaluation}.rs
│   ├── mj-pure/               # neural networks via hand-written Rust ops
│   │   ├── examples/mj-pure-smoke.rs
│   │   ├── src/{lib,error,matrix,nn}.rs
│   │   ├── src/{autograd,gradcheck,optim}.rs
│   │   └── tests/{public_api,training_smoke}.rs
│   ├── mj-tokenizer/          # Tamil + English character and byte-BPE tokenizers
│   │   ├── examples/tokenizer-compare.rs
│   │   ├── src/{lib,error,tokenizer,vocabulary,bpe}.rs
│   │   └── tests/{tokenizer,bpe}.rs
│   └── mj-dataset/            # local corpus, dataset, and tokenizer benchmark
│       ├── examples/corpus-tokenizer-benchmark.rs
│       ├── examples/dataset-tokenizer-compare.rs
│       ├── src/{lib,error,loader,document,cleaning}.rs
│       ├── src/{dataset,batching,split,statistics,tokenizer}.rs
│       ├── src/{corpus,benchmark}.rs
│       └── tests/{dataset,bpe_dataset,corpus_benchmark}.rs
├── datasets/                  # local training/evaluation data (not committed)
├── tokenizer/                 # tokenizer assets and configuration
├── checkpoints/               # training checkpoints (not committed)
├── models/                    # exported model weights (not committed)
├── docs/                      # architecture and design notes
├── tests/                     # reserved for cross-crate tests and fixtures
├── README.md
└── .gitignore
```

## Crates

### `mj-burn`

Neural-network building blocks implemented with [Burn](https://burn.dev/).
It provides the existing two-layer `Mlp`, reusable sequence components, a
complete decoder-only Transformer, classifier training, and causal
language-model training, and evaluation. `Trainer` runs classifier Adam
training. `LanguageModelTrainer` consumes tokenized `NextTokenBatch` values,
computes next-token cross-entropy, reports train/validation losses and
cumulative optimizer steps, supports optional global-norm gradient clipping, and
saves/loads model, optimizer, and versioned metadata checkpoints.
`LanguageModelEvaluator` runs deterministic, inference-mode evaluation on
datasets, batches, or loaded checkpoints without updating parameters or
optimizer state.

Part 3 components and training API:

- **Components:** `TokenEmbedding`, `TokenEmbeddingConfig`, `AttentionOutput`,
  `SelfAttention`, `SelfAttentionConfig`, `FeedForward`, `FeedForwardConfig`,
  and `residual`.
- **Training:** `Batch`, `Classifier`, `Trainer`, `TrainerConfig`,
  `TrainingReport`, and `CheckpointInfo`.
- **Checkpoints:** `Trainer::{save_checkpoint, load_checkpoint}`, `save_model`,
  and `load_model`.
- **Devices:** `cpu_device()` and autodiff-enabled `cpu_training_device()`.
- **Experiment:** `synthetic_classification_batches` and the
  `mj-burn-train` example.

Part 4 Transformer API:

- **Encoding and normalization:** `PositionalEncoding`,
  `PositionalEncodingConfig`, `LayerNorm`, and `LayerNormConfig`.
- **Causal attention:** `SelfAttentionConfig::with_causal`, `SelfAttention`,
  `TransformerBlock`, and `TransformerBlockConfig`.
- **Model:** `Transformer`, `TransformerConfig`, `LanguageModelHead`, and
  `LanguageModelHeadConfig`.
- **Forward/generation:** `Transformer::forward` and
  `Transformer::generate` (greedy decoding).
- **Default config:** `TransformerConfig::small()` uses vocabulary `1024`,
  width `128`, 2 layers, 4 heads, feed-forward width `512`, context `128`, and
  dropout `0.1`.

Part 5C language-model training API:

- **Loss:** `causal_language_model_loss` and `language_model_loss` for logits
  `[batch, sequence, vocab]` and targets `[batch, sequence]`.
- **Training:** `LanguageModelTrainer`, `LanguageModelTrainerConfig`, and
  `LanguageModelTrainingReport`.
- **Batch integration:** `LanguageModelTrainer::{fit, fit_with_validation,
  fit_dataset, evaluate_loss, evaluate_dataset}`.
- **Checkpoints:** `LanguageModelCheckpointInfo`,
  `LanguageModelCheckpointMetadata`,
  `LANGUAGE_MODEL_CHECKPOINT_VERSION`, and trainer `save_checkpoint` /
  `load_checkpoint` methods.
- **Example:** `mj-burn-lm-train`.

Part 5D evaluation API:

- **Metrics:** `perplexity_from_loss`, `evaluate_language_model_logits`.
- **Evaluation:** `EvaluationConfig`, `EvaluationReport`,
  `LanguageModelEvaluator`.
- **Comparison:** `EvaluationComparison`, `compare_evaluation_reports`.
- **Integrity checks:** `validate_disjoint_documents` and tokenizer-vocabulary
  validation.
- **Checkpoint evaluation:** `LanguageModelEvaluator::from_checkpoint` and
  `from_checkpoint_with_tokenizer`.
- **Example:** `mj-burn-lm-eval`.

The training and dataset modules use `mj-tokenizer` and `mj-dataset` for local
text integration. The classifier `Trainer` and its `Batch` API remain unchanged.

The components use Burn's own embedding, multi-head attention, position-wise
feed-forward, layer-normalization, GELU, and dropout modules, with added
MiniJarvis shape and configuration validation. Causal attention uses Burn's
autoregressive mask. Generation is architecture validation only: weights are
random, so generated token IDs are not meaningful text.

Burn is configured with the **`flex`** backend: a pure-Rust CPU backend that
targets `std`, `no_std`, and WebAssembly. This is the safest match for the
Exynos/Android target. Burn's `ndarray` backend is deprecated as of 0.22, and
GPU backends (`wgpu`, `vulkan`, `cuda`) are not required for the offline phone
target. Part 3 enables Burn's `optim` feature, which also enables autodiff.

`mj-burn` uses Burn **0.22.1** (the current stable release at the time of
setup). Burn 0.22 requires Rust **1.95 or newer**.

### `mj-pure`

A dependency-light reference implementation with every operation written by
hand. It depends only on `thiserror` and `tracing`, which keeps it easy to
audit, test, and eventually port to constrained devices.

Part 2 public API:

- **Matrix:** `Matrix::{from_vec, from_rows, zeros, dims, data, get, try_get,
  row, matmul, add, sub, hadamard, transpose, scale, scalar, sum, mean, set,
  ensure_finite}`.
- **Activations and losses:** `relu`, `gelu`, `gelu_grad`, `softmax_rows`,
  `log_softmax_rows`, `layer_norm_rows`, `cross_entropy_with_logits`.
- **Autograd:** `Var` with `leaf`, `constant`, `data`, `grad`, `set_data`,
  `set_grad`, `zero_grad`, `item`, `backward`, and differentiable ops
  `add`, `sub`, `mul`, `matmul`, `transpose`, `scale`, `relu`, `gelu`,
  `softmax_rows`, `log_softmax_rows`, `layer_norm`,
  `cross_entropy_with_logits`, `sum`, and `mean`.
- **Gradient checking:** `check_gradients` and `GradientCheck`.
- **Optimization:** `Sgd`, `Adam`, `AdamW`, `clip_grad_global_norm`, and
  `clip_grad_value`.

The autograd engine builds an `Rc<RefCell<..>>` graph and runs reverse-mode
differentiation over a reverse topological ordering. Gradients accumulate on
values until `zero_grad` is called. Gradient checking uses central finite
differences and restores parameter values before returning.

### `mj-tokenizer`

A standalone tokenizer crate for Tamil, English, numbers, punctuation,
whitespace, and mixed-language text. It contains the Part 5A character-level
baseline and the Part 6A byte-level BPE tokenizer. The crate depends only on
`thiserror`.

Part 5A public API:

- **Tokenizer:** `Tokenizer` and `TokenizerConfig` with `build_from_texts`,
  `build_from_texts_with_config`, `encode`, `decode`, `save`, `load`, and
  `vocab_size`.
- **Vocabulary:** `Vocabulary` with `from_chars`, `char_id`, `id_to_char`,
  `char_entries`, `save`, and `load`.
- **Special tokens:** `SpecialTokens`, `PAD_ID` `0`, `UNK_ID` `1`, `BOS_ID` `2`,
  and `EOS_ID` `3`.
- **Errors:** `MjTokenizerError` and `Result`.

BOS/EOS insertion is opt-in through `TokenizerConfig`. Decoding skips PAD, BOS,
and EOS, and renders UNK as `U+FFFD`. Known characters round-trip exactly,
including Tamil combining marks and whitespace. Vocabulary files use a
line-oriented text format with explicit Unicode scalar values, so whitespace
characters need no escaping. Fixed special-token ids are verified on load.

Part 6A BPE API:

- **Tokenizer:** `ByteBpeTokenizer` with `train`, `train_with_config`, `new`,
  `encode`, `decode`, `save`, `load`, `vocab_size`, `config`,
  `special_tokens`, `merges`, and `token_bytes`.
- **Configuration:** `BpeTrainConfig` (`target_vocab_size`,
  `min_pair_frequency`) and `ByteBpeConfig` (opt-in BOS/EOS).
- **Rules:** `MergeRule` with `left`, `right`, and `merged` ids.
- **Ids:** PAD `0`, UNK `1`, BOS `2`, EOS `3`, raw bytes `4..259`, learned
  merges from `260`.
- **Files:** versioned `minijarvis-bpe-tokenizer 1` format with explicit
  special, byte, and merge records.
- **Example:** `tokenizer-compare`.

The BPE tokenizer starts from raw UTF-8 bytes, so all valid Unicode text is
representable without UNK. It trains on each input document separately, breaks
frequency ties by the lexicographically lower token pair, and applies the
lowest-rank learned merge during encoding. Special tokens never participate in
merges. Valid input round-trips exactly with no normalization, case folding, or
whitespace collapsing. Loading rejects unsupported versions, duplicate records,
unknown merge references, non-contiguous merge ids, and special-token merges.

### `mj-dataset`

A local text pipeline that feeds future causal language-model training. It
loads `.txt` and `.jsonl`, validates UTF-8, cleans text under an explicit
policy, optionally splits documents, tokenizes with either the character
tokenizer or byte-level BPE tokenizer, assigns whole documents to train or
validation, and emits fixed-length next-token pairs. It depends on
`mj-tokenizer`, `serde_json`, and `thiserror`.

Part 5B public API:

- **Loading:** `LoaderConfig`, `TextFormat`, `load_txt`, `load_jsonl`,
  `load_documents`, `visit_documents`, `iter_jsonl`, and `JsonlDocumentIter`.
- **Documents and cleaning:** `TextDocument`, `DocumentSplitConfig`,
  `CleaningConfig`, and `clean_text`.
- **Dataset:** `Dataset`, `DatasetConfig`, `DatasetSplit`, and `SplitConfig`.
- **Samples and batches:** `NextTokenSample`, `NextTokenBatch`, and `batches`.
- **Statistics:** `DatasetStatistics`.
- **Errors:** `MjDatasetError` and `Result`.

Part 6B tokenizer integration API:

- **Abstraction:** `DatasetTokenizer` and `TokenizerKind` (`Character`,
  `ByteBpe`).
- **BPE dataset construction:** `Dataset::from_documents_with_bpe`,
  `from_path_with_bpe`, `from_paths_with_bpe`, and
  `from_paths_with_loader_and_bpe`.
- **Generic construction:** `Dataset::from_documents_with_tokenizer`.
- **Metadata:** `DatasetMetadata` and `Dataset::{metadata, tokenizer_kind,
  tokenizer_vocab_size, sequence_length, stride}`.
- **Errors:** `MjDatasetError::InvalidTokenId` and
  `MjDatasetError::Tokenizer`, plus existing configuration errors.
- **Example:** `dataset-tokenizer-compare`.

Part 6C corpus and benchmark API:

- **Corpus:** `Corpus`, `CorpusConfig`, `CorpusDocument`, `CorpusAudit`, and
  `LengthStats`.
- **Duplicates:** `DuplicateGroup` and exact cleaned-text duplicate grouping
  with deterministic, leakage-safe split assignment.
- **Issues:** `CorpusIssue` and `CorpusIssueKind` for unsupported files,
  symlinks, invalid UTF-8, malformed JSONL, and missing/non-string text fields.
- **Benchmark:** `CorpusBenchmark`, `BenchmarkConfig`, `TokenizerBenchmark`,
  `BenchmarkSplitSummary`, and `BenchmarkComparison`.
- **Reports:** `BENCHMARK_REPORT_FORMAT`, `BENCHMARK_REPORT_VERSION`,
  `to_json_value`, `to_json_string`, and `write_json`.
- **Example:** `corpus-tokenizer-benchmark`.

The BPE path accepts an already-trained `ByteBpeTokenizer`, validates token ids
against its vocabulary, and never fits or mutates the tokenizer. Existing
character-tokenizer constructors keep their signatures and behavior.

TXT files are treated as one document per file. JSONL records are streamed one
line at a time and use a configurable text field, defaulting to `text`. Blank
JSONL lines are skipped; malformed JSON, missing fields, non-string fields, and
invalid UTF-8 report file and line information. TXT loading reports invalid
UTF-8 byte offsets. Direct `Dataset` construction processes documents one at a
time, tokenizes only the current document, and keeps tokenized samples rather
than the full source corpus. The Part 6C `Corpus` benchmark intentionally keeps
the source and cleaned text for auditing.

Train/validation assignment hashes the document id with a configured seed, so
all chunks from one document remain in the same split. Fixed-length windows use
`sequence_length + 1` token ids; the first `sequence_length` ids are input and
the remaining shifted ids are target. Short documents are counted and skipped.
BOS/EOS insertion follows the supplied tokenizer configuration.

## Requirements

- Rust 1.95+ with Cargo (verified here with Rust 1.99.0)
- No model downloads or external services are required for Parts 1–6C

## Commands

```bash
# Type-check the whole workspace, including tests and examples
cargo check --workspace --all-targets

# Run all unit and integration tests
cargo test --workspace

# Run the pure-Rust forward-pass example
cargo run -p mj-pure --example mj-pure-smoke

# Run the Burn-backed forward-pass example (CPU/Flex backend)
cargo run -p mj-burn --example mj-burn-smoke

# Run the Transformer forward pass and greedy generation example
cargo run -p mj-burn --example mj-burn-transformer

# Train a tiny Tamil + English causal language model and reload its checkpoint
cargo run -p mj-burn --example mj-burn-lm-train

# Evaluate a trained checkpoint on held-out Tamil/English validation docs
cargo run -p mj-burn --example mj-burn-lm-eval

# Compare the character tokenizer and byte-level BPE on the same small corpus
cargo run -p mj-tokenizer --example tokenizer-compare

# Compare character-tokenized and BPE-tokenized datasets
cargo run -p mj-dataset --example dataset-tokenizer-compare

# Audit a local corpus and benchmark character vs byte-BPE tokenization
cargo run -p mj-dataset --example corpus-tokenizer-benchmark -- --corpus /path/to/corpus

# Run the same benchmark on the built-in demonstration-only corpus
cargo run -p mj-dataset --example corpus-tokenizer-benchmark

# Train the tiny synthetic classifier and validate checkpoints
cargo run -p mj-burn --example mj-burn-train

# Run the Burn components and training tests only
cargo test -p mj-burn --test components
cargo test -p mj-burn --test training

# Run the Transformer architecture tests only
cargo test -p mj-burn --test transformer

# Run the language-model loss, training, and checkpoint tests only
cargo test -p mj-burn --test language_model

# Run the evaluation tests only
cargo test -p mj-burn --test evaluation

# Run the tokenizer tests only
cargo test -p mj-tokenizer
cargo test -p mj-tokenizer --test bpe

# Run the dataset pipeline tests only
cargo test -p mj-dataset
cargo test -p mj-dataset --test bpe_dataset
cargo test -p mj-dataset --test corpus_benchmark

# Run the autograd and optimizer tests only
cargo test -p mj-pure autograd
cargo test -p mj-pure optim

# Logs can be filtered with RUST_LOG
RUST_LOG=debug cargo run -p mj-pure --example mj-pure-smoke
```

## Logging and error handling

`mj-burn` and `mj-pure` use `tracing` for structured logs and `thiserror` for
typed errors. Construction, forward passes, classifier training, language-model
training, and evaluation emit `info`/`debug`/`trace` events, including epoch and
validation losses, optimizer steps, and evaluation summaries. The LM examples
print their metrics directly. Public entry points validate dimensions,
hyperparameters, target indices, batch shapes, checkpoint metadata, and
evaluation inputs, returning typed errors instead of relying on panics.
`mj-tokenizer` uses `thiserror` for file, format, configuration, UTF-8, and
token-id errors and does not emit logs. `mj-dataset` uses `thiserror` and
`serde_json` for load, format, tokenizer, and configuration errors and also does
not emit logs. Corpus loading records unsupported files, symlinks, invalid
UTF-8, malformed JSONL, and missing/non-string fields as typed `CorpusIssue`
values instead of silently dropping them. Benchmark report writing returns
typed errors on serialization or I/O failure.

## Offline guarantees

- No pretrained weights are downloaded.
- No external AI APIs are called.
- Model weights, checkpoints, datasets, build output, generated benchmark
  reports, and secrets are ignored by git.
- The Burn backend is pure Rust (`flex`) and runs on the CPU.
- `mj-pure` has no third-party math or autograd dependency.

## Part 3 experiment

`cargo run -p mj-burn --example mj-burn-train` trains an `Mlp` on 72
deterministic synthetic samples from 3 classes. The observed debug-build run
used 1,080 Adam steps over 120 epochs and produced:

- initial loss `1.1455324225955539`;
- final loss `1.7747074202311018e-5`;
- accuracy `1.0`;
- wall time about `0.98–0.99 s`;
- peak RSS `17,180 KB` (~`16.8 MiB`);
- model checkpoint `1,292 bytes` and optimizer checkpoint about `3.2 KB`.

See [`docs/burn-engine.md`](docs/burn-engine.md) for API details, the test
matrix, and the `mj-pure` comparison.

## Part 4 Transformer architecture

`cargo run -p mj-burn --example mj-burn-transformer` builds the default
`TransformerConfig::small()` model on Flex CPU, runs a forward pass over four
token IDs, and generates eight greedy continuation tokens. The observed shapes
are:

- input tokens `[1, 4]`;
- logits `[1, 4, 1024]`;
- generated tokens `[1, 12]` (prompt plus eight new tokens).

The model is decoder-only and pre-norm:

```text
tokens -> embedding -> positional encoding -> N causal blocks
       -> final layer norm -> vocabulary logits
```

Each block applies causal self-attention and a feed-forward network, both with
residual connections and dropout. Causal masking prevents future-token
information leakage. Generation validates token IDs and context length,
switches to inference mode, and selects the highest-scoring next token. It does
not implement sampling and does not train the model.

See [`PART4.md`](PART4.md) for the full Part 4 report.

## Part 5A tokenizer

`mj-tokenizer` maps every Unicode scalar value to a token id:

```text
PAD=0, UNK=1, BOS=2, EOS=3, then discovered characters from id 4 upward
```

The default configuration does not add BOS/EOS automatically. Characters not
present in the vocabulary encode to UNK; decoding UNK produces `U+FFFD`.
`build_from_texts` discovers characters deterministically in Unicode scalar
order. Vocabulary and tokenizer save/load use a versioned text format; the
tokenizer file also preserves BOS/EOS configuration.

The Tamil and English tests cover pure Tamil, pure English, mixed text,
numbers, punctuation, whitespace, combining marks, emoji, unknown tokens, empty
input, save/load, special tokens, and invalid decode ids. Part 5A adds 11
integration tests, bringing the workspace total to 81 passing tests.

See [`PART5A.md`](PART5A.md) for the full Part 5A report.

## Part 5B dataset pipeline

`mj-dataset` turns local text into next-token samples:

```text
TXT/JSONL -> UTF-8 validation -> cleaning -> document split
          -> mj-tokenizer -> document-level train/validation assignment
          -> fixed-length windows -> input/target pairs -> batches
```

JSONL records are streamed, and dataset construction tokenizes one document at
a time. A split hash is computed from the document id and configured seed, so
chunks from the same document are never divided between train and validation.
The default JSONL text field is `text`; malformed records and invalid UTF-8
include file and line information.

Next-token windows use `sequence_length + 1` token ids. For example, the
sequence `[10, 11, 12, 13, 14]` with length `4` produces input
`[10, 11, 12, 13]` and target `[11, 12, 13, 14]`. The stride is configurable;
short documents are counted and skipped.

Part 5B adds 16 integration tests for TXT and JSONL loading, custom JSONL
fields, invalid records, Tamil and mixed-language preservation, cleaning,
document splitting, invalid UTF-8, deterministic splitting, leakage prevention,
chunking, next-token alignment, empty documents, statistics, batching, and
configuration validation. The workspace total is 97 passing tests.

See [`PART5B.md`](PART5B.md) for the full Part 5B report.

## Part 5D language-model evaluation

Evaluation measures the existing decoder-only Transformer on held-out
next-token samples. It does not train or modify optimizer state.

Metrics:

- Mean cross-entropy loss: token-weighted average over all evaluated targets.
- Perplexity: `exp(mean_cross_entropy_loss)`; returns `None` when loss is
  non-finite/negative or overflow would be misleading.
- Token-level accuracy: fraction of target tokens whose argmax prediction
  matches the target id.
- Total evaluated tokens and batches.

Data integrity rules:

- `validate_disjoint_documents` rejects evaluation documents whose ids overlap
  training documents.
- The evaluator clones the model in inference mode (`valid()`), so dropout is
  disabled.
- No backward pass, optimizer, or parameter mutation is performed.
- Tokenizer vocabulary size must match the model vocabulary.

Observed held-out evaluation on this machine (debug build, local tiny corpus,
checkpoint loaded and evaluated without additional training):

| Metric | Result |
| --- | ---: |
| Training steps / tokens | 52 / 3,264 |
| Training loss | 4.401859732 → 2.345556521 |
| Tamil held-out | loss 3.923731062, PPL 50.588843, acc 0.194444, tokens 144, batches 5 |
| English held-out | loss 3.559075942, PPL 35.130719, acc 0.125000, tokens 208, batches 7 |
| Mixed held-out | loss 2.882658508, PPL 17.861696, acc 0.250000, tokens 144, batches 5 |
| Combined held-out | loss 3.468564303, PPL 32.090637, acc 0.181452, tokens 496, batches 16 |
| Deterministic reports | true |
| Evaluation wall time | 0.590 s |
| Process wall / peak RSS | 11.16 s / 1,031,716 KB |

This tiny held-out corpus does not demonstrate language understanding.

Part 5D adds 10 integration tests, bringing the workspace total to 117 passing
tests. See [`PART5D.md`](PART5D.md) for the full report.

## Part 5C language-model training

Training connects the tokenizer, dataset, Transformer, Burn autodiff, and Adam:

```text
local text -> tokenizer -> dataset windows -> NextTokenBatch
           -> Transformer logits [batch, sequence, vocab]
           -> causal cross-entropy against shifted targets
           -> backward -> optional gradient clipping -> Adam step
           -> train/validation loss and cumulative step count
```

`causal_language_model_loss` validates target shape and ids, flattens
`[batch, sequence, vocab]` logits to `[batch * sequence, vocab]`, uses a stable
log-softmax, gathers each target, and averages over every token. Invalid ids or
mismatched shapes return typed errors.

`LanguageModelTrainer::fit_dataset` batches the dataset with the configured
batch size, trains for the configured epochs, evaluates validation loss after
each epoch without dropout, and returns per-epoch losses, initial/final losses,
token count, and steps. Adam uses the configured learning rate and optional
global-norm clipping.

Checkpoints are written as a directory containing:

- `model.bpk` — Transformer parameters;
- `optimizer.bpk` — Adam state;
- `metadata.txt` — format version, cumulative step, trainer configuration, and
  Transformer configuration.

Loading validates the version and model configuration, restores model and Adam
state, restores the step count, and resumes from the saved trainer
configuration.

The observed example run used 6 epochs, 24 Adam steps, batches of 2, 2 layers,
4 heads, width 128, feed-forward width 512, and context length 128 on Flex CPU:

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

The greedy output from this tiny run was not fluent language and is not
presented as a quality result. Part 5C adds 10 integration tests, bringing the
workspace total to 107 passing tests at the end of Part 5C.

See [`PART5C.md`](PART5C.md) for the full Part 5C report.

## Part 6A byte-level BPE tokenizer

`mj-tokenizer` now provides `ByteBpeTokenizer` in addition to the character
baseline. The BPE vocabulary reserves PAD/UNK/BOS/EOS and all 256 raw bytes:

```text
PAD=0, UNK=1, BOS=2, EOS=3, byte 0x00=4 ... byte 0xFF=259, merges from 260
```

Training counts adjacent byte-token pairs separately per input document, selects
the most frequent pair, and breaks ties by the lexicographically lower pair of
token ids. It stops at the configured target vocabulary size or when the best
pair count drops below `min_pair_frequency`. Merge ids are allocated in training
order and remain contiguous. Encoding repeatedly applies the lowest-rank
available merge; BOS/EOS are inserted only when configured.

Because every byte value is present, valid UTF-8 never needs UNK. Valid text
round-trips exactly, including Tamil combining marks, newlines, tabs, numbers,
punctuation, emoji, and mixed Tamil-English text. No Unicode normalization,
case folding, or whitespace collapsing is performed. Loading validates fixed
special ids, all byte records, merge contiguity, duplicate records, unknown
merge references, and unsupported versions.

The comparison example trains both tokenizers on the same local corpus and
checks exact round-trips:

Observed debug-build results on this machine:

| Case | UTF-8 bytes | Character tokens | BPE tokens |
| --- | ---: | ---: | ---: |
| Tamil | 51 | 19 | 18 |
| English | 46 | 46 | 22 |
| Mixed | 57 | 47 | 21 |
| Numbers/punctuation | 60 | 60 | 43 |
| Combining mark | 44 | 35 | 26 |
| Whitespace/control | 29 | 29 | 18 |
| **Total** | **287** | **236** | **148** |

The example used character vocabulary 62 and BPE vocabulary 314 (54 merges).
The total character/BPE token ratio was 1.595 and UTF-8 bytes per BPE token was
1.939; example wall time was 0.09 s with peak RSS 75,468 KB. Fewer tokens reduce
sequence length here but are not evidence of better language quality.

Part 6A adds 13 BPE tests, bringing the workspace total to 130 passing tests.
Part 6A left BPE unwired from the dataset; Part 6B adds that integration. See
[`PART6A.md`](PART6A.md) for the full report.

## Part 6B BPE dataset integration

`mj-dataset` now exposes a small `DatasetTokenizer` abstraction implemented by
both `Tokenizer` and `ByteBpeTokenizer`. Existing character-tokenizer functions
are unchanged. BPE construction accepts an already-trained tokenizer:

```rust
let training_texts = documents
    .iter()
    .filter(|doc| config.split.assign(doc.id()) == DatasetSplit::Train)
    .map(TextDocument::text);
let bpe = ByteBpeTokenizer::train(training_texts, BpeTrainConfig::new(384))?;
let dataset = Dataset::from_documents_with_bpe(documents, &bpe, &config)?;
```

The tokenizer is trained separately on training documents only; dataset
construction never fits or mutates it. Documents are cleaned and optionally
split, assigned to train/validation by their document id, encoded independently,
and then windowed into `sequence_length + 1` tokens. The first
`sequence_length` ids become input and the shifted ids become target. Windows
never cross document boundaries, and document-level split assignment happens
before chunking.

`DatasetMetadata` records tokenizer kind, vocabulary size, BOS/EOS flags,
sequence length, stride, document/sample/token totals, and train/validation
counts. `DatasetStatistics` remains the source of detailed loading/short-document
counts. `Dataset::batches` preserves configured batch sizes, including a partial
final batch.

The comparison example trains both tokenizers on the same 17 training documents
from a 24-document Tamil + English corpus and builds both datasets with
`sequence_length=8`, `stride=4`:

| Metric | Character | Byte-BPE |
| --- | ---: | ---: |
| Tokenizer vocabulary | 72 | 384 |
| BPE merges | n/a | 124 |
| Train / validation docs | 17 / 7 | 17 / 7 |
| Train / validation samples | 383 / 145 | 102 / 74 |
| Total samples | 528 | 176 |
| Total source tokens | 2,270 | 860 |
| Average tokens/document | 94.58 | 35.83 |
| Average tokens/sample | 4.30 | 4.89 |

Dataset construction took 0.000574 s for character and 0.035846 s for BPE in
the final observed debug run. Process wall time was 0.15 s with peak RSS
75,672 KB.

Both pipelines produced aligned next-token samples with ids inside their
vocabulary. Fewer BPE tokens reduce source sequence length; these numbers are
not evidence of better language quality.

Part 6B adds 20 BPE dataset tests, bringing the workspace total to 150 passing
tests. It does not add BPE model training or evaluation. See
[`PART6B.md`](PART6B.md) for the full report.

## Part 6C corpus preparation and tokenizer benchmarking

`mj-dataset` now has a `Corpus` preparation path and a reproducible
character-vs-BPE benchmark. The required example is:

```bash
cargo run -p mj-dataset --example corpus-tokenizer-benchmark -- \
  --corpus datasets/local-corpus \
  --report reports/corpus-benchmark.json \
  --validation-fraction 0.1 \
  --seed 42 \
  --sequence-length 8 \
  --stride 4 \
  --bpe-vocab 512 \
  --min-pair-frequency 2 \
  --jsonl-field text \
  --cleaning preserve
```

Without `--corpus`, the example generates a clearly labelled
demonstration-only Tamil + English corpus. It also accepts `.txt` files (one
document per file) and `.jsonl` files (one non-blank record per line).

The preparation sequence is:

1. Load local files; report unsupported input, symlinks, invalid UTF-8,
   malformed JSONL, and missing/non-string text fields instead of dropping them.
2. Clean with an explicit `CleaningConfig` and optionally split documents.
3. Audit UTF-8 bytes, empty/whitespace-only documents, exact duplicates,
   document lengths, and approximate Tamil/Latin/digit/punctuation/whitespace
   code-point counts.
4. Detect exact cleaned-text duplicates, choose the lexicographically smallest
   document id as canonical, and assign the whole group to one split.
5. Train the character vocabulary and byte-level BPE only on training documents.
6. Encode all prepared documents with both frozen tokenizers and build datasets
   with the existing duplicate-aware split assignments.
7. Verify token accounting, vocabulary bounds, next-token alignment, disjoint
   splits, and duplicate-group consistency.
8. Write a versioned JSON report (`minijarvis-corpus-tokenizer-benchmark` v1).

The audit's script classification is approximate and is not language
identification. Percentiles use nearest rank; lengths are Unicode scalar values.
Only exact cleaned-text duplicates are grouped; near-duplicates are out of
scope. Source and cleaned text stay in memory, tokenized samples are held in
memory during measurement, and no tokenized samples are written to disk. The
report contains no raw corpus text, though issue paths and messages may still be
sensitive.

Observed demonstration-only run (no real corpus was supplied), built debug
binary:

| Metric | Character | Byte-BPE |
| --- | ---: | ---: |
| Corpus documents (train / validation) | 74 / 6 | 74 / 6 |
| Vocabulary | 88 | 512 |
| BPE merges | n/a | 252 |
| Training time | 0.003351 s | 0.441327 s |
| Dataset construction | 0.004054 s | 0.643393 s |
| Total tokens | 16,340 | 2,688 |
| Average tokens/document | 204.25 | 33.60 |
| Samples (train / validation) | 3,631 / 323 | 484 / 57 |

The demo corpus had 80 documents, 21,202 cleaned UTF-8 bytes, 4 exact duplicate
documents in 4 groups, and no duplicate crossing either the naive or final
split. Character/BPE token ratio was `6.079`; BPE token reduction was `0.835`;
UTF-8 bytes/token was `1.298` and `7.888`; peak RSS was `4,160 KB`; direct
example wall time was about `1.74 s`. These numbers measure compression and
runtime, not language quality. Synthetic tests cover the case where a naive
per-document split would separate duplicate groups.

Part 6C adds 20 corpus/benchmark tests, bringing the workspace total to 170
passing tests. It does not train or evaluate a language model with BPE. See
[`PART6C.md`](PART6C.md) for the full report.

## Roadmap (later parts)

1. Dataset packing, caching, and larger local corpora.
2. Learning-rate scheduling, early stopping, gradient accumulation, and larger
   evaluation runs.
3. Sampling strategies, KV caching, and generation controls.
4. Quantization and Android packaging for the Galaxy A16.
5. Assistant runtime: intent handling, retrieval, and local inference.

## License

MIT OR Apache-2.0.
