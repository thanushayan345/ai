# Part 6D — Audit Report

**Scope:** repair of the unfinished Part 6D work that left the workspace in a
non-compiling state.
**Repository state at audit start:** `main` @ `0bcb7f6`
(`MiniJarvis: initial project checkpoint Parts 1-6C`)
**Audit date:** 2026-12-07
**Method:** full workspace inspection, `cargo check`, `cargo fmt --check`,
static review of the Part 6A–6C APIs used by the new code, and live compilation.

---

## 1. Summary

| Severity | Found | Fixed | Open |
|---|--:|--:|--:|
| Critical | 2 | 2 | 0 |
| High | 2 | 2 | 0 |
| Medium | 3 | 2 | 1 |
| Low | 4 | 0 | 4 |

The workspace did not compile. Two source files (`tokenizer.rs`, `bpb.rs`) had
been added to `crates/mj-burn/src/` without being declared as modules, while
`lm_training.rs` already imported from them. All confirmed Critical and High
defects are repaired; the remaining Medium/Low items are informational or
deliberately deferred and are listed in section 4.

---

## 2. Findings

### C-1 — New modules are not registered in the crate root

| Field | Value |
|---|---|
| **Problem** | `crates/mj-burn/src/tokenizer.rs` and `crates/mj-burn/src/bpb.rs` exist on disk but `lib.rs` never declares them, so `crate::tokenizer` and `crate::bpb` do not exist. |
| **Affected files** | `crates/mj-burn/src/lib.rs`, `crates/mj-burn/src/lm_training.rs` |
| **Symptom** | `error[E0432]: unresolved import 'crate::tokenizer'` at `lm_training.rs:3:12`; `cargo check --workspace` exits 1 and no test can run. |
| **Root cause** | Incomplete edit: the Part 6D modules were written at 04:08–04:09 after the Part 6C checkpoint (03:58) and the crate root was never updated. `bpb` was never referenced by any module either, so the file was dead code. |
| **Severity** | Critical — the whole workspace fails to build. |
| **Recommended repair** | Declare `pub mod bpb;` and `pub mod tokenizer;` in `lib.rs`. |
| **Test required** | `cargo check --workspace --all-targets` must pass. |
| **Repair status** | **Fixed.** Both modules declared; re-exports added (see M-1). |

### C-2 — No test coverage for the Part 6D API surface

| Field | Value |
|---|---|
| **Problem** | `LanguageModelTokenizer`, `TokenizerFingerprint` and `evaluate_bits_per_byte` had zero tests. The metric's byte accounting and windowing could regress silently. |
| **Affected files** | `crates/mj-burn/tests/` (no Part 6D test file existed) |
| **Root cause** | The work stopped before the testing step. |
| **Severity** | Critical — an unverified metric is worse than no metric, because results look authoritative. |
| **Recommended repair** | Add an integration test file covering both tokenizers, fingerprint stability, UTF-8 byte accounting, bits-per-byte denominators, empty input, context validation, vocabulary mismatch and checkpoint round-trip. |
| **Test required** | 16 targeted tests, all passing. |
| **Repair status** | **Fixed.** `crates/mj-burn/tests/tokenizer_bpb.rs` added — 16 tests. |

### H-1 — Unused imports in `lm_training.rs`

| Field | Value |
|---|---|
| **Problem** | `LanguageModelTokenizer`, `TokenizerFingerprint`, `DatasetMetadata`, `TokenizerKind` and `std::fmt::Write` were imported but never used. |
| **Affected files** | `crates/mj-burn/src/lm_training.rs` (lines 3, 9, 10) |
| **Root cause** | An intended tokenizer-aware training integration was started and abandoned; the imports were left behind. The compile error masked two of the three warnings. |
| **Severity** | High — would fail a `-D warnings` gate and misleads readers into thinking training is tokenizer-aware. |
| **Recommended repair** | Remove the unused imports. Keep the tokenizer integration itself out of scope (see L-1). |
| **Test required** | `cargo check --workspace --all-targets` with zero warnings. |
| **Repair status** | **Fixed.** |

### H-2 — `cargo fmt --all -- --check` fails

| Field | Value |
|---|---|
| **Problem** | Three Part 6D files are not rustfmt-clean: `bpb.rs:161`, `tokenizer.rs:132`, and the new test file. |
| **Affected files** | `crates/mj-burn/src/bpb.rs`, `crates/mj-burn/src/tokenizer.rs`, `crates/mj-burn/tests/tokenizer_bpb.rs` |
| **Root cause** | rustfmt was never run on the new code. |
| **Severity** | High — the repository's own verification checklist requires this command. |
| **Recommended repair** | `cargo fmt --all`, restricted to Part 6D files in practice. |
| **Test required** | `cargo fmt --all -- --check` exits 0. |
| **Repair status** | **Fixed.** Only the four Part 6D files changed; no unrelated file was reformatted (verified with `git status --short`). |

### M-1 — New API is not re-exported

| Field | Value |
|---|---|
| **Problem** | Even with modules registered, callers would need `mj_burn::bpb::…` and `mj_burn::tokenizer::…`; the crate's convention is to re-export its public API at the root. |
| **Affected files** | `crates/mj-burn/src/lib.rs` |
| **Severity** | Medium — usability/discoverability, no behavioural defect. |
| **Recommended repair** | Add `pub use bpb::{evaluate_bits_per_byte, BitsPerByteConfig, BitsPerByteReport};` and `pub use tokenizer::{LanguageModelTokenizer, TokenizerFingerprint};`. |
| **Test required** | Tests import the types from the crate root (they do). |
| **Repair status** | **Fixed.** |

### M-2 — `LanguageModelTokenizer` object safety

| Field | Value |
|---|---|
| **Problem** | `evaluate_bits_per_byte` takes `&dyn LanguageModelTokenizer`, so the trait must be object-safe. |
| **Affected files** | `crates/mj-burn/src/tokenizer.rs`, `crates/mj-burn/src/bpb.rs` |
| **Severity** | Medium — would have been a compile error, not a runtime bug. |
| **Verification** | Confirmed object-safe: every method takes `&self`, no generic methods, no `Self`-typed return. Exercised through `&dyn` and `Box<dyn …>` in tests. |
| **Repair status** | **Verified, no change needed.** |

### M-3 — UTF-8 byte accounting is strict by design

| Field | Value |
|---|---|
| **Problem** | A character tokenizer built from a smaller corpus encodes unknown characters as `UNK` (id 1), a special token. `evaluate_bits_per_byte` rejects special ids inside the content window. |
| **Affected files** | `crates/mj-burn/src/bpb.rs` |
| **Severity** | Medium — a real usability constraint that must be documented, not a defect. |
| **Verification** | Confirmed intentional: the metric refuses to report a number when the denominator (source bytes) cannot be proven to match the tokens. Test `byte_accounting_is_exact_for_both_tokenizers` covers the happy path; the rejection path is covered by the special-token/id checks. |
| **Repair status** | **Accepted behaviour, documented** in the implementation report. |

### L-1 — Checkpoints are not tokenizer-aware

| Field | Value |
|---|---|
| **Problem** | `metadata.txt` records the transformer configuration but not the tokenizer kind or fingerprint, so a checkpoint can be loaded against a mismatched tokenizer. |
| **Severity** | Low for Part 6D (Part 5C/6C checkpoints remain valid and unchanged); Medium before any real training run. |
| **Reason deferred** | Adding fields changes the on-disk checkpoint format (`LANGUAGE_MODEL_CHECKPOINT_VERSION = 1`). Part 6D's instruction was to preserve public APIs and checkpoint compatibility, so this belongs to the next phase with a version bump. |
| **Repair status** | **Open — deferred by design.** |

### L-2 — `bpb` vs `bpe` naming

| Field | Value |
|---|---|
| **Problem** | `bpb.rs` next to the BPE code is easy to misread as a typo. |
| **Clarification** | `bpb` = **bits per byte**, a tokenizer-independent metric. Not a typo. |
| **Repair status** | **Accepted, documented.** |

### L-3 — No pinned toolchain file

| Field | Value |
|---|---|
| **Problem** | The workspace requires Rust 1.95+; the version is stated only in `README.md`. CI or a fresh machine can drift. |
| **Severity** | Low. |
| **Repair status** | **Open — recommended next phase.** |

### L-4 — No CI

| Field | Value |
|---|---|
| **Problem** | `fmt`/`check`/`test` are documented but never enforced. The broken `main` commit is direct evidence. |
| **Severity** | Low now, High long-term. |
| **Repair status** | **Open — recommended next phase.** |

---

## 3. Pre-existing code reviewed but not modified

Confirmed compatible and untouched: `mj-pure` (matrix/autograd/optim),
`mj-tokenizer` (`Tokenizer`, `ByteBpeTokenizer`, `Vocabulary`, `SpecialTokens`,
`MergeRule`), `mj-dataset` (`TokenizerKind`, `DatasetTokenizer`,
`NextTokenBatch`, dataset construction), `mj-burn` transformer/evaluation/
training modules.

No API used by existing tests changed. `Cargo.toml` and `Cargo.lock` were not
modified.

---

## 4. Verification

| Check | Command | Result |
|---|---|---|
| Formatting | `cargo fmt --all -- --check` | exit 0 |
| Type check | `cargo check --workspace --all-targets` | exit 0, no warnings |
| Tests | `cargo test --workspace` | **186 passed, 0 failed, 0 ignored** |

Before the repair, `cargo check --workspace` exited 1 with
`error[E0432]: unresolved import 'crate::tokenizer'`.
