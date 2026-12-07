# Part 6D — Implementation Report

**Repository:** `https://github.com/thanushayan345/ai`
**Branch:** `main`
**Rust:** 1.99.0 · **Burn:** 0.22.1 (`flex` CPU backend) · **Edition:** 2021

Part 6D adds a tokenizer-neutral language-model metric: **bits per byte**. It
lets the character tokenizer and the byte-level BPE tokenizer be compared on the
same model and corpus without the result depending on how the text was split
into tokens.

This part repairs an interrupted work-in-progress. It adds no new model
architecture, no training change, no pretrained weights and no network access.

---

## 1. Implemented features

### 1.1 `LanguageModelTokenizer` — a shared encoding contract

`crates/mj-burn/src/tokenizer.rs`

A trait implemented by both `mj_tokenizer::Tokenizer` (character) and
`mj_tokenizer::ByteBpeTokenizer`:

| Method | Contract |
|---|---|
| `kind()` | `TokenizerKind::Character` or `TokenizerKind::ByteBpe` |
| `vocab_size()` | number of ids the tokenizer can emit |
| `encode(text)` | ids using the tokenizer's own BOS/EOS configuration |
| `encode_with_boundaries(text, add_bos, add_eos)` | explicit boundary control |
| `decode(ids)` | lossless decoding of content ids |
| `special_tokens()` | PAD/UNK/BOS/EOS ids |
| `add_bos()` / `add_eos()` | configured boundary defaults |
| `token_byte_len(id)` | UTF-8 bytes represented by a content token; `None` for specials |
| `fingerprint()` | stable content-derived identity |

The trait is object-safe, so evaluation accepts `&dyn LanguageModelTokenizer`.

`token_byte_len` is the key primitive: for the character tokenizer it is
`char::len_utf8()`, for BPE it is the length of the byte sequence a token
represents. Special tokens deliberately have no byte length, because they carry
no source text.

### 1.2 `TokenizerFingerprint`

An FNV-1a 64-bit hash over a documented, prefix-tagged byte stream:

```text
"minijarvis-language-model-tokenizer-v1"
kind              (length-prefixed string)
add_bos, add_eos  (one byte each)
vocab_size        (little-endian u64)
special tokens    (id + name, for each)
character vocab   (id + scalar value)   -- character tokenizer
merge rules       (left, right, merged) -- BPE tokenizer
```

Properties verified by tests: identical tokenizers produce identical
fingerprints; character and BPE never collide in practice; changing BOS/EOS
configuration changes the fingerprint; the value is stable across processes and
displays as 16 hex digits.

### 1.3 `evaluate_bits_per_byte`

`crates/mj-burn/src/bpb.rs`

```rust
pub fn evaluate_bits_per_byte(
    model: &Transformer,
    tokenizer: &dyn LanguageModelTokenizer,
    documents: &[&str],
    config: BitsPerByteConfig,          // max_seq_len
) -> Result<BitsPerByteReport>
```

For each document:

1. Encode with exactly one BOS and no EOS.
2. Verify the first id is BOS.
3. Verify every content id is in range and not special.
4. Sum `token_byte_len` over content tokens.
5. Decode the content tokens and require an exact match with the source text.
6. Require the summed token bytes to equal the source UTF-8 length.

Only then is the loss computed. Any mismatch is reported as
`MjBurnError::ByteAccounting` instead of producing a plausible-looking but wrong
number.

Windowing uses non-overlapping target groups of at most `max_seq_len`, each with
one preceding context token, so every content token is scored exactly once and
no token is counted twice:

```text
tokens:  [BOS, t1, t2, t3, t4, t5]
window 1 target [t1 t2 t3]  input [BOS t1 t2]
window 2 target [t4 t5]     input [t3  t4]
```

Metrics returned in `BitsPerByteReport`:

| Field | Definition |
|---|---|
| `mean_loss` | total NLL / content tokens (nats per token) |
| `total_nll_bits` | total NLL / ln 2 |
| `bits_per_token` | `total_nll_bits / content_tokens` |
| `bits_per_byte` | `total_nll_bits / utf8_bytes` |
| `content_tokens`, `utf8_bytes`, `windows`, `documents` | denominators and counts |
| `tokenizer_kind`, `tokenizer_vocab_size`, `tokenizer_fingerprint` | provenance |

`bits_per_byte` is the comparable number: it is independent of tokenization, so
character-tokenized and BPE-tokenized runs of the same corpus can be compared
directly.

### 1.4 Validation

| Condition | Error |
|---|---|
| `max_seq_len == 0` | `InvalidConfig` |
| `max_seq_len > model.max_seq_len()` | `ContextLengthExceeded` |
| `tokenizer.vocab_size() != model.vocab_size()` | `InvalidConfig` |
| Empty document | skipped |
| All documents empty | `EmptyDataset` |
| Special id inside content | `ByteAccounting` |
| Content token without byte length | `ByteAccounting` |
| Decoded text ≠ source | `ByteAccounting` |
| Byte sum ≠ source length | `ByteAccounting` |
| Non-finite logits/loss/metric | `NonFinite` |

---

## 2. Architecture

```text
mj_tokenizer::Tokenizer ─────┐
                             ├─► LanguageModelTokenizer (mj-burn)
mj_tokenizer::ByteBpeTokenizer┘        │
                                       ├─ token_byte_len()  → UTF-8 accounting
                                       ├─ fingerprint()     → provenance
                                       └─ encode_with_boundaries()
                                                │
                                                ▼
                            evaluate_bits_per_byte(model, tokenizer, docs, cfg)
                                                │
                            windowing → Transformer::forward → causal LM loss
                                                │
                                                ▼
                            BitsPerByteReport { bits_per_byte, … }
```

The evaluator is read-only: it clones the model in `valid()` mode, performs no
backward pass and mutates no optimizer state. It runs on the CPU `flex`
backend only, so it stays compatible with the future Android target.

---

## 3. API changes

Additive only. No existing signature changed.

```rust
// crates/mj-burn/src/lib.rs
pub mod bpb;
pub mod tokenizer;

pub use bpb::{evaluate_bits_per_byte, BitsPerByteConfig, BitsPerByteReport};
pub use tokenizer::{LanguageModelTokenizer, TokenizerFingerprint};
```

Removed (private, unused): five imports in `lm_training.rs`. No public item was
removed or renamed.

---

## 4. Repair notes

| Defect | Repair |
|---|---|
| `crate::tokenizer` unresolved | modules declared in `lib.rs` |
| dead `bpb` module | registered and re-exported |
| 5 unused imports | removed from `lm_training.rs` |
| fmt failures in 3 files | `cargo fmt --all` (Part 6D files only) |
| no tests for new API | `tests/tokenizer_bpb.rs`, 16 tests |

`lm_training.rs` is intentionally **not** tokenizer-aware yet. Wiring the
tokenizer into training would change the checkpoint format; that is scheduled
for the next phase with a version bump (see section 7).

---

## 5. Tests performed

```bash
cargo fmt --all -- --check
cargo check --workspace --all-targets
cargo test --workspace
```

New file: `crates/mj-burn/tests/tokenizer_bpb.rs` — 16 tests.

| # | Test | Covers |
|---|---|---|
| 1 | `character_tokenizer_reports_character_kind_and_round_trips` | kind, vocab = 4 + unique chars, round-trip |
| 2 | `byte_bpe_tokenizer_reports_bpe_kind_and_round_trips` | kind, vocab = 4 + 256 + merges, round-trip |
| 3 | `unicode_tamil_text_round_trips_with_combining_marks` | Tamil, multi-byte chars, byte accounting |
| 4 | `english_text_round_trips` | English |
| 5 | `mixed_tamil_english_text_round_trips` | code-switching |
| 6 | `special_tokens_have_no_source_byte_length` | PAD/UNK/BOS/EOS → `None` |
| 7 | `invalid_token_ids_are_rejected` | out-of-range `token_byte_len` and `decode` |
| 8 | `fingerprints_are_stable_and_distinguish_tokenizers` | determinism, cross-kind difference, hex format |
| 9 | `fingerprint_changes_with_boundary_configuration` | BOS/EOS affects identity |
| 10 | `byte_accounting_is_exact_for_both_tokenizers` | Σ`token_byte_len` = source bytes, exact decode |
| 11 | `bits_per_byte_denominators_match_the_corpus` | token/byte/window counts and metric identities |
| 12 | `bits_per_byte_supports_the_bpe_tokenizer` | BPE path, tokens ≤ bytes |
| 13 | `empty_documents_are_skipped_but_all_empty_is_an_error` | skip + `EmptyDataset` |
| 14 | `context_length_configuration_is_validated` | zero and over-long `max_seq_len`, default |
| 15 | `vocabulary_mismatch_is_rejected` | model/tokenizer vocab guard |
| 16 | `checkpoint_round_trip_preserves_step_count` | save/load, step count, config, file sizes |

### Test results

| Command | Result |
|---|---|
| `cargo fmt --all -- --check` | **exit 0** |
| `cargo check --workspace --all-targets` | **exit 0**, 0 warnings |
| `cargo test --workspace` | **186 passed, 0 failed, 0 ignored** |

Per-crate breakdown: `mj-burn` 61 (45 existing + 16 new), `mj-dataset` 56,
`mj-pure` 45, `mj-tokenizer` 24. Part 6C ended at 170 tests; Part 6D adds 16,
for 186.

No existing test was modified, skipped or weakened.

---

## 6. Resource safety

- No pretrained models, no downloads, no external services.
- Test models: 2 layers, width 32, 2 heads, feed-forward 64, context 16
  (≈ 20 K parameters) on tiny inline Tamil/English strings.
- Checkpoint test writes one tiny checkpoint to a unique temp directory and
  deletes it before returning.
- Everything stays on the `flex` CPU backend; no parallelism beyond the test
  harness; no Android-incompatible dependency was added.
- Peak footprint is a few MB of RAM; no dataset is stored on disk.

---

## 7. Known limitations

1. **Checkpoint metadata is still tokenizer-blind.** `metadata.txt` records the
   transformer config only. Resuming training with a different tokenizer is not
   detected. Planned: bump `LANGUAGE_MODEL_CHECKPOINT_VERSION` and add
   `tokenizer_kind`, `tokenizer_vocab_size`, `tokenizer_fingerprint`; reject
   mismatches on load.
2. **Training does not use the new trait.** `LanguageModelTrainer` still consumes
   pre-tokenized `NextTokenBatch` values. Tokenizer-aware dataset construction
   already exists in `mj-dataset`; wiring it through training is the next step.
3. **Strict byte accounting rejects unknown characters.** A character tokenizer
   built from a small corpus emits `UNK` for unseen text; the evaluator then
   refuses to report a number. This is deliberate. A future option could score
   UNK as a fixed number of bytes, but that would weaken the exactness guarantee.
4. **`bits_per_byte` is a metric, not evidence of quality.** The model is still
   randomly initialized in toylike tests. Numbers are structurally correct; they
   say nothing about Tamil or English fluency.
5. **No pinned toolchain file and no CI**, so the `fmt`/`check`/`test` gate is
   still manual.
6. **No KV cache.** Evaluation recomputes each window from scratch, which is
   fine at test scale and slow on real corpora.

---

## 8. Next development step

**Part 6E — tokenizer-aware training and honest evaluation on a real corpus.**

1. Version the checkpoint metadata (v2) and store tokenizer identity; reject
   mismatched loads. Bump only the metadata version, keep the model/optimizer
   payloads unchanged so Part 5C checkpoints remain readable.
2. Add a `LanguageModelTrainer::fit_tokenized` path that builds batches directly
   from a `LanguageModelTokenizer`, so BPE training needs no character-tokenizer
   fallback.
3. Add `examples/mj-burn-bpb-eval.rs` that trains a small model on a local
   corpus and reports character vs BPE `bits_per_byte` side by side, so the
   tokenizer choice is made on evidence rather than compression ratios.
4. Add `rust-toolchain.toml` and a minimal GitHub Actions workflow running
   `cargo fmt --check`, `cargo check --all-targets` and `cargo test` on push,
   so a non-compiling commit cannot land on `main` again.
5. Then, and only then, scale the corpus and move toward quantization and the
   Android build.
