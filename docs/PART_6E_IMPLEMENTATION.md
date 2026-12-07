# Part 6E — Implementation Report

**Repository:** `https://github.com/thanushayan345/ai`
**Branch:** `main`
**Base commit:** `3bc6e5c` (Part 6D)
**Rust:** 1.99.0 · **Burn:** 0.22.1 (`flex` CPU backend) · **Edition:** 2021
**Platform:** Debian VPS, CPU only, 8 GB RAM, 20 GB disk

Part 6E makes training and checkpointing tokenizer-aware, adds an honest
character-vs-BPE evaluation example, pins the toolchain and adds a CI gate. No
model architecture, tokenizer format, dataset format or dependency changed.

---

## 1. Task A — Checkpoint metadata v2

### 1.1 Format

The text format is kept, with three new fields:

```text
minijarvis-lm-checkpoint 2
steps 48
epochs 6
learning_rate 0.01
grad_clip_norm 1
batch_size 4
model_vocab_size 70
model_d_model 64
model_n_layers 2
model_n_heads 2
model_d_ff 128
model_max_seq_len 32
model_dropout 0
tokenizer_kind character
tokenizer_vocab_size 70
tokenizer_fingerprint 2a7e3c5b91d84f60
```

- `tokenizer_kind` is `character`, `byte_bpe` or `none`.
- `none` means the trainer was never bound to a tokenizer. It is an explicit
  "unknown", not a guessed identity.
- Version 1 files have no `tokenizer_*` fields and remain byte-for-byte
  untouched on disk until re-saved.

`model.bpk` and `optimizer.bpk` are unchanged. Version 2 is a metadata-only
upgrade.

### 1.2 Identity type

`crates/mj-burn/src/tokenizer.rs`

```rust
pub struct TokenizerIdentity {
    pub kind: TokenizerKind,
    pub vocab_size: usize,
    pub fingerprint: TokenizerFingerprint,
}

impl TokenizerIdentity {
    pub fn of(tokenizer: &dyn LanguageModelTokenizer) -> Self;
    pub fn ensure_matches(&self, other: &Self) -> Result<()>;
    pub fn validate(&self, tokenizer: &dyn LanguageModelTokenizer) -> Result<()>;
}
```

`ensure_matches` checks kind first, then vocabulary size, then fingerprint.
Kind-first matters: an untrained byte-BPE tokenizer has 260 ids, which a
256-character character tokenizer also reaches.

Every mismatch returns the new error:

```rust
#[error("checkpoint tokenizer mismatch: {0}")]
TokenizerMismatch(String),
```

The message names both conflicting values, for example:

```text
checkpoint tokenizer mismatch: tokenizer fingerprint 5f1c… does not match checkpoint fingerprint 2a7e…
```

### 1.3 Loading behaviour

| Method | Accepts | Tokenizer check |
|---|---|---|
| `load_checkpoint(dir)` | v2 only | compares the stored identity with the trainer's bound identity; fails if the checkpoint records an identity and the trainer has none |
| `load_checkpoint_with_tokenizer(dir, tokenizer)` | v2 only | compares kind, vocabulary and fingerprint with the stored identity |
| `load_legacy_checkpoint(dir, tokenizer)` | v1 only | caller names the tokenizer; only vocabulary size is checked; logs a warning; re-saving migrates to v2 |
| `load_language_model_checkpoint_model(model, dir)` | v1 and v2 | no tokenizer claim; restores weights and validates the model configuration only |

Additional guards:

- v2 metadata whose stored tokenizer vocabulary differs from its model
  vocabulary is rejected as internally inconsistent.
- v1 metadata containing `tokenizer_*` fields is rejected, so a malformed file
  cannot smuggle an unverified identity into the legacy path.
- Unknown versions, unknown tokenizer kinds, duplicate fields, missing fields
  and malformed fingerprints are rejected during parsing.
- A transformer-configuration mismatch still returns `InvalidConfig`, preserving
  the existing public error contract.

### 1.4 Compatibility

- Existing v1 checkpoints keep working through the explicitly named legacy path.
- A trainer that never binds a tokenizer still saves and loads v2 with
  `tokenizer_kind none`, so existing call sites and the Part 5C/6C round-trip
  test are unchanged.
- No silent fallback from v1 to v2 and no guessed fingerprint.

---

## 2. Task B — Tokenizer-aware training

### 2.1 Public API

```rust
// free function
pub fn build_tokenized_dataset(
    tokenizer: &dyn LanguageModelTokenizer,
    documents: &[TextDocument],
    config: &DatasetConfig,
) -> Result<Dataset>;

impl LanguageModelTrainer {
    pub fn with_tokenizer(self, tokenizer: &dyn LanguageModelTokenizer) -> Result<Self>;
    pub fn tokenizer_identity(&self) -> Option<TokenizerIdentity>;

    pub fn fit_tokenized(
        &mut self,
        tokenizer: &dyn LanguageModelTokenizer,
        documents: &[TextDocument],
        dataset_config: &DatasetConfig,
    ) -> Result<LanguageModelTrainingReport>;
}
```

### 2.2 How it works

```text
documents ──► Dataset::from_documents_with_tokenizer
              (private DatasetTokenizerAdapter)
                   │  forwards encode() unchanged
                   ▼
              Dataset (train/validation NextTokenBatch)
                   │
                   ▼
              fit_dataset()  → existing training loop
```

- The adapter forwards `kind`, `vocab_size`, `encode`, `special_tokens`,
  `add_bos` and `add_eos` directly. Token ids are produced once by the
  tokenizer, not copied or re-encoded.
- BOS/EOS come from the tokenizer's own configuration, exactly as in the
  existing dataset pipeline.
- `Dataset`'s deterministic `SplitConfig` assigns documents by id, so the
  character run and the BPE run see the same split.
- `fit_tokenized` binds the identity automatically, so a later
  `save_checkpoint` records it.
- Vocabulary mismatch between tokenizer and model is rejected before any
  optimizer step. Out-of-range ids are rejected by dataset construction and
  again by `prepare_batches`.
- `fit`, `fit_dataset`, `evaluate_loss`, `evaluate_dataset` and
  `fit_with_validation` are unchanged.

### 2.3 Boundary and validation tests

Covered: character, byte-BPE, Tamil-only, English-only, mixed text, BOS/EOS on
and off, vocabulary mismatch, out-of-range ids from a malicious tokenizer,
out-of-range batch ids, empty document list, and a manual-forward check of the
reported evaluation loss.

---

## 3. Task C — Character vs BPE evaluation

**File:** `crates/mj-burn/examples/mj-burn-bpb-eval.rs`

The example uses one 12-document Tamil-English corpus, one deterministic split
(`validation_fraction = 0.3`, seed `42`) and reports three separate sections:

1. tokenizer statistics (no model);
2. random-initialization bits per byte (structurally valid, not quality);
3. trained-model bits per byte (tiny CPU model, still not fluency evidence).

Both tokenizers are learned on the full corpus. This is standard tokenizer
practice and is required by the strict byte-accounting contract; the models are
trained only on the training documents. Both models use the same architecture
and hyperparameters, but their vocabularies and step counts necessarily differ.

Actual run on the VPS:

```text
=== corpus ===
documents: 12 (train 7, evaluation 5)
evaluation_document_ids: ["corpus-2", "corpus-3", "corpus-4", "corpus-6", "corpus-11"]
evaluation_utf8_bytes: 340

=== tokenizer statistics (evaluation documents, no model involved) ===
character  vocab=70    content_tokens=226    utf8_bytes=340    bytes_per_token=1.504
byte_bpe   vocab=320   content_tokens=173    utf8_bytes=340    bytes_per_token=1.965

=== random-initialization evaluation (structurally valid, NOT language quality) ===
character  bits_per_token=6.321023 bits_per_byte=4.201621 windows=17 documents=5
byte_bpe   bits_per_token=8.489398 bits_per_byte=4.319606 windows=13 documents=5

=== trained-model evaluation (tiny CPU models, still NOT evidence of fluency) ===
character  bits_per_token=5.822978 bits_per_byte=3.870568 windows=17 documents=5
           initial_loss=4.348755 final_loss=0.967683 optimizer_steps=48 train_seconds=4.70
byte_bpe   bits_per_token=8.569872 bits_per_byte=4.360553 windows=13 documents=5
           initial_loss=5.983039 final_loss=0.557453 optimizer_steps=30 train_seconds=3.50
```

Observations, stated carefully:

- Both runs use the same 340 evaluation UTF-8 bytes and the same 5 documents.
- BPE compresses 226 character tokens to 173 BPE tokens.
- The random models land near their uniform baselines (≈ 6.1 bits/token for the
  70-id model, ≈ 8.3 for the 320-id model).
- On this tiny corpus the BPE-trained model did **not** beat its random
  baseline on bits per byte (4.36 vs 4.32). That is an honest negative result
  for a 7-document training set, not evidence that BPE is worse in general.
- The character model improved on the same held-out documents (4.20 → 3.87).

`bits_per_byte` is the comparable value. `bits_per_token` is not comparable
across tokenizers.

---

## 4. Task D — Reproducible environment

### 4.1 `rust-toolchain.toml`

```toml
[toolchain]
channel = "1.99.0"
profile = "minimal"
components = ["rustfmt"]
```

`1.99.0` is the exact compiler that built and tested Parts 1–6E on the VPS.

### 4.2 `.github/workflows/ci.yml`

Runs on `ubuntu-latest` with read-only repository permissions:

1. `actions/checkout@v4`
2. `rustup toolchain install 1.99.0 --profile minimal --component rustfmt`
3. `cargo fmt --all -- --check`
4. `cargo check --workspace --all-targets`
5. `cargo test --workspace`

No cache action, no third-party build tool, no `continue-on-error`.
`repository_ci.rs` fails if the pinned toolchain or any required command is
removed from these files.

---

## 5. Tests added

| File | Tests | Focus |
|---|--:|---|
| `tests/checkpoint_v2.rs` | 15 | v2 round-trip, wrong kind, wrong vocabulary, wrong fingerprint, missing identity, legacy v1, invalid metadata, BPE identity, payload preservation, diagnostics, model-only loader |
| `tests/tokenizer_training.rs` | 12 | character, BPE, Tamil, English, mixed, BOS/EOS, vocabulary mismatch, invalid ids, manual loss, empty input, identity recording |
| `tests/bpb_comparison.rs` | 3 | identical splits, UTF-8 denominator, tokenizer statistics, reproducibility |
| `tests/repository_ci.rs` | 2 | toolchain pin, workflow commands |
| **Total** | **32** | |

No existing test was modified, skipped or weakened. One existing evaluation test
(`checkpoint_evaluation_loads_without_training`) required the model-config
mismatch to keep returning `InvalidConfig`; the implementation preserves that
contract.

---

## 6. Verification results

```text
cargo fmt --all -- --check              exit 0
cargo check --workspace --all-targets   exit 0, 0 warnings
cargo test --workspace                  218 passed, 0 failed, 0 ignored
```

Per crate:

| Crate | Tests |
|---|--:|
| `mj-burn` | 93 (61 before + 32 new) |
| `mj-dataset` | 56 |
| `mj-pure` | 45 |
| `mj-tokenizer` | 24 |
| **Total** | **218** |

Part 6D ended at 186 tests; Part 6E adds 32.

Example run: exit 0, wall time 9.55 s including the final incremental compile,
training 4.70 s + 3.50 s, peak resident set ≈ 1.0 GB (well inside 8 GB).

---

## 7. Resource usage

| Item | Value |
|---|---|
| Disk free at audit start | 2.7 GB of 20 GB |
| `target/` at audit start | 10 GB (`deps` 5.7, `examples` 3.0, `incremental` 1.3) |
| Disk free after all builds and tests | 1.8 GB |
| Cleanup performed | none — `target/` and checkpoints were not deleted |
| Model sizes used in tests | 2 layers, width 32, 2 heads, feed-forward 64, context 8–16 |
| Example model sizes | 2 layers, width 64, 2 heads, feed-forward 128, context 32 |
| Datasets | inline strings only; no dataset or checkpoint committed |

Disk headroom is now low. The next phase should budget for artifact cleanup or
additional storage before a large build.

---

## 8. Changed files

| File | Change |
|---|---|
| `crates/mj-burn/src/error.rs` | `+ TokenizerMismatch` |
| `crates/mj-burn/src/tokenizer.rs` | `+ TokenizerIdentity` |
| `crates/mj-burn/src/lm_training.rs` | v2 metadata, legacy path, tokenizer-aware training |
| `crates/mj-burn/src/lib.rs` | re-exports |
| `crates/mj-burn/tests/checkpoint_v2.rs` | new |
| `crates/mj-burn/tests/tokenizer_training.rs` | new |
| `crates/mj-burn/tests/bpb_comparison.rs` | new |
| `crates/mj-burn/tests/repository_ci.rs` | new |
| `crates/mj-burn/examples/mj-burn-bpb-eval.rs` | new |
| `rust-toolchain.toml` | new |
| `.github/workflows/ci.yml` | new |
| `docs/PART_6E_AUDIT.md` | new |
| `docs/PART_6E_IMPLEMENTATION.md` | new |

Not modified: `mj-tokenizer`, `mj-dataset`, `mj-pure`, `Cargo.toml`,
`Cargo.lock`, existing tests, existing examples, checkpoint payloads.

---

## 9. Known limitations

1. **Legacy fingerprints cannot be checked.** v1 metadata never recorded one.
   `load_legacy_checkpoint` checks only vocabulary size and requires the caller
   to name the tokenizer; the warning is logged. Re-saving migrates to v2.
2. **The tokenizer itself is not saved in the checkpoint.** v2 records identity,
   not the vocabulary or merge rules. A v2 checkpoint can detect a wrong
   tokenizer but cannot reconstruct the right one. Storing the tokenizer file
   next to the checkpoint is a natural next step.
3. **Metadata parsing is strict and version-locked.** Unknown versions are
   rejected rather than partially read. A future v3 needs an explicit parser.
4. **`fit_tokenized` builds the dataset in memory.** This matches the existing
   pipeline and is fine for small corpora; it is not a streaming trainer.
5. **The evaluation examples are not quality evidence.** Twelve documents and a
   few dozen optimizer steps cannot show language ability. The negative BPE
   result on the tiny split is reported, not hidden.
6. **CI is configured but was not executed on GitHub in this session.** The
   workflow file is validated by a repository test and by local execution of the
   same three commands with the same pinned toolchain.
7. **No KV cache.** Evaluation recomputes every window.
8. **Disk headroom.** 1.8 GB free after the builds; no cleanup was performed
   because `target/` and checkpoints are protected.

---

## 10. Next development phase (not started)

**Part 7 — tokenizer artifacts, real-corpus evaluation, quantization.**

1. Save the tokenizer next to the checkpoint and load it by identity.
2. Scale to a modest real Tamil-English corpus with a streaming path and a
   bits-per-byte budget per tokenizer.
3. Add a held-out evaluation report with confidence intervals, not single-run
   numbers.
4. Only then consider quantization and the Android build.
