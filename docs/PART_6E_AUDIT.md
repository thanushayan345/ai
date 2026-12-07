# Part 6E — Audit Report

**Repository:** `https://github.com/thanushayan345/ai`
**Branch:** `main`
**Audit baseline:** `3bc6e5c` — *Part 6D: repair tokenizer and bits-per-byte evaluation*
**Date:** 2026-12-07
**Platform:** Debian VPS, 4 vCPU, 7.8 GB RAM, 20 GB disk, CPU-only
**Toolchain found:** `rustc 1.99.0 (b940084d7 2026-09-28)` via rustup, no
`rust-toolchain.toml`, no `.github/` directory.

---

## 1. What already worked

Confirmed by inspection and by the Part 6D test run:

| Area | State |
|---|---|
| Character tokenizer | Unicode scalar mapping, special tokens 0–3, BOS/EOS configuration |
| Byte-level BPE | 256-byte base vocabulary, deterministic merges, lossless decode |
| Dataset pipeline | `Dataset`, `DatasetConfig`, `TextDocument`, deterministic `SplitConfig`, `NextTokenBatch` |
| Transformer | Decoder-only, causal LM loss, `max_seq_len`, `vocab_size` |
| Training | `LanguageModelTrainer::{fit, fit_dataset, evaluate_loss}` |
| Checkpoints | v1 text metadata + `model.bpk` + `optimizer.bpk` |
| Evaluation | perplexity, bits-per-byte, tokenizer-neutral byte accounting |
| Tests | 186 workspace tests passing |

The Part 6D trait `LanguageModelTokenizer` and the dataset-side
`DatasetTokenizer` trait already define compatible encoding contracts. This is
the key enabler for Part 6E: no new abstraction is needed to bridge tokenizers
and the dataset pipeline.

---

## 2. Findings

### H-1 — Checkpoint metadata is tokenizer-blind (v1)

| Field | Value |
|---|---|
| **Problem** | `metadata.txt` records only `steps`, training configuration and the transformer configuration. Resuming a run with a different tokenizer, or evaluating a checkpoint with the wrong tokenizer, is undetected. |
| **Affected files** | `crates/mj-burn/src/lm_training.rs` |
| **Severity** | High for any real training run. |
| **Constraint** | `model.bpk` and `optimizer.bpk` must stay readable; Part 5C/6C v1 checkpoints must not stop loading. |
| **Required outcome** | v2 metadata with tokenizer identity, strict validation, and a clearly separated legacy path. |

### H-2 — No tokenizer-aware training entry point

| Field | Value |
|---|---|
| **Problem** | Training consumes pre-tokenized `NextTokenBatch` values only. The dataset pipeline can already tokenize with either tokenizer, but `LanguageModelTrainer` has no method that accepts a `LanguageModelTokenizer`. |
| **Affected files** | `crates/mj-burn/src/lm_training.rs` |
| **Severity** | High — the BPE path requires hand-written glue outside the crate. |
| **Constraint** | Do not invent a second dataset abstraction. `Dataset`/`NextTokenBatch` are authoritative. |

### M-1 — No honest character-vs-BPE evaluation example

| Field | Value |
|---|---|
| **Problem** | There is no example that reports tokenizer statistics and bits per byte for both tokenizers on the same Tamil-English corpus with the same document split. Previous examples print one model only. |
| **Severity** | Medium — without it, tokenizer choice is made on compression ratio rather than measured model cost. |
| **Risk** | A comparison of two random models presented as quality evidence would be misleading. The example must label random-initialization and trained-model sections separately. |

### M-2 — No pinned toolchain

| Field | Value |
|---|---|
| **Problem** | The workspace requires a recent Rust but only `README.md` states a version. A different compiler can change formatting or diagnostics. |
| **Severity** | Medium. |

### M-3 — No CI gate

| Field | Value |
|---|---|
| **Problem** | `fmt`, `check` and `test` are documented but never enforced. Part 6D started from a commit that did not compile. |
| **Severity** | Medium; High long-term. |

### L-1 — Disk pressure

| Field | Value |
|---|---|
| **Observation** | At audit start `/data` had 2.7 GB free of 20 GB; `target/` was 10 GB (`deps` 5.7 GB, `examples` 3.0 GB, `incremental` 1.3 GB). |
| **Decision** | Do not run `cargo clean`, do not delete `target/` or checkpoints. Tests use tiny models and short inline corpora. Builds are incremental and offline. |
| **Severity** | Low for this phase; a real risk for future long builds. |

### L-2 — Strict byte accounting rejects unknown characters

Character tokenizers built from a small corpus emit `UNK` for unseen characters,
and `evaluate_bits_per_byte` rejects special ids in the content window. This is
deliberate (Part 6D) and constrains the example: both tokenizers must be learned
on the full corpus, not only on the training split. The models still train on
the training split only.

### L-3 — Model payload compatibility

`model.bpk` and `optimizer.bpk` are written by the Burn record machinery and are
independent of metadata. Version 2 therefore changes only `metadata.txt`; no
weight-format migration is required.

---

## 3. Design decisions taken before coding

1. **Identity type.** Add `TokenizerIdentity { kind, vocab_size, fingerprint }`
   next to `TokenizerFingerprint`. Validation order is kind → vocabulary →
   fingerprint, because a character vocabulary and a BPE vocabulary can share a
   size (e.g. 260 ids).
2. **Metadata format.** Keep the line-oriented text format. Header becomes
   `minijarvis-lm-checkpoint 2`; append `tokenizer_kind`,
   `tokenizer_vocab_size`, `tokenizer_fingerprint`. A v2 checkpoint saved by a
   trainer with no tokenizer writes `tokenizer_kind none` — explicit
   "unknown", never a guessed identity.
3. **Legacy path.** `load_checkpoint` accepts only v2.
   `load_legacy_checkpoint(directory, tokenizer)` accepts only v1 and requires
   the caller to name the tokenizer; only its vocabulary size can be checked.
   Re-saving migrates to v2.
4. **Model-only loader.** `load_language_model_checkpoint_model` continues to
   load weights from v1 or v2. It makes no tokenizer claim, because it has no
   tokenizer argument; callers that need identity checks use the trainer.
5. **Tokenizer-aware training.** Add `fit_tokenized(tokenizer, documents,
   dataset_config)` and expose `build_tokenized_dataset(...)`. Both reuse
   `Dataset::from_documents_with_tokenizer` through a small private adapter.
   No token ids are duplicated; the adapter forwards `encode` directly.
6. **Error compatibility.** A transformer-config mismatch keeps returning
   `MjBurnError::InvalidConfig`; the existing evaluation test depends on that
   contract. New identity conflicts use `MjBurnError::TokenizerMismatch`.
7. **Toolchain.** Pin the already-tested `1.99.0`, not a newer stable, so the
   server and CI format and compile with the same compiler.
8. **CI.** Minimal workflow: checkout, install the pinned toolchain with
   `rustfmt`, run the three required commands. No caching action, no third-party
   build tooling.

---

## 4. Files expected to change

| File | Reason |
|---|---|
| `crates/mj-burn/src/error.rs` | add `TokenizerMismatch` |
| `crates/mj-burn/src/tokenizer.rs` | add `TokenizerIdentity` |
| `crates/mj-burn/src/lm_training.rs` | v2 metadata, legacy path, tokenizer-aware training |
| `crates/mj-burn/src/lib.rs` | re-exports |
| `crates/mj-burn/tests/checkpoint_v2.rs` | new |
| `crates/mj-burn/tests/tokenizer_training.rs` | new |
| `crates/mj-burn/tests/bpb_comparison.rs` | new |
| `crates/mj-burn/tests/repository_ci.rs` | new |
| `crates/mj-burn/examples/mj-burn-bpb-eval.rs` | new |
| `rust-toolchain.toml` | new |
| `.github/workflows/ci.yml` | new |
| `docs/PART_6E_*.md` | new |

No change is planned to `mj-tokenizer`, `mj-dataset`, `mj-pure`, `Cargo.toml`
or `Cargo.lock`.

---

## 5. Verification plan

| Step | Command |
|---|---|
| Formatting | `cargo fmt --all -- --check` |
| Compilation | `cargo check --workspace --all-targets` |
| Tests | `cargo test --workspace` |
| Example | `cargo run -p mj-burn --example mj-burn-bpb-eval` |
| Legacy proof | v1 metadata rewritten from a v2 checkpoint, then loaded via the legacy path |
| Resource check | `df -h /data`, `/usr/bin/time -v` on the example |
