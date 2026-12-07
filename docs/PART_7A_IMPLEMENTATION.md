# Part 7A — Implementation Report

**Commit base:** `a1211c0b750d3d128fb722f7f33ae918649aa440`  
**Date:** 2026-12-07

---

## 1. Artifact Format Specification (`minijarvis-tokenizer-artifact 1`)

Tokenizer artifacts use a deterministic, line-oriented UTF-8 text format (`\n` line endings, zero unordered map iteration, zero external dependencies):

```text
minijarvis-tokenizer-artifact 1
format_version 1
kind <character|byte_bpe>
vocab_size <usize>
add_bos <true|false>
add_eos <true|false>
tokenizer_fingerprint <16-hex-digits>
special 0 <pad>
special 1 <unk>
special 2 <bos>
special 3 <eos>
# For character tokenizers (id 4..vocab_size):
char <id> <unicode_scalar_u32>
# For byte-BPE tokenizers (id 4..260, then merges 0..N):
byte <id> <byte_u8>
merge <index> <left> <right> <merged>
checksum <16-hex-digits>
```

### Validation Rules on Load (`TokenizerArtifact::from_bytes`)
- Rejects invalid UTF-8 (`CorruptedArtifact`).
- Verifies trailing `checksum` over the exact preceding payload bytes (`CorruptedArtifact`).
- Rejects missing/malformed headers and unsupported future versions (`UnsupportedArtifactVersion`).
- Rejects duplicate fields, unknown records, and missing required fields (`InvalidArtifact`).
- Validates all 4 special tokens (`0..=3`: `<pad>`, `<unk>`, `<bos>`, `<eos>`).
- For `character`: rejects `byte`/`merge` records, duplicate IDs, duplicate characters, invalid Unicode scalar values, non-contiguous IDs, and `vocab_size` mismatches.
- For `byte_bpe`: rejects `char` records, missing/duplicate base bytes, out-of-order merge indices, invalid `merged` IDs, unknown merge inputs, and `vocab_size` mismatches.
- Reconstructs the concrete tokenizer and verifies `tokenizer_fingerprint` matches (`CorruptedArtifact` on mismatch).

---

## 2. Serialization API (`mj-tokenizer::artifact`)

Added in `crates/mj-tokenizer/src/artifact.rs` and re-exported from `mj-tokenizer`:

- `TokenizerArtifact`:
  - `from_character(&Tokenizer) -> Self`
  - `from_byte_bpe(&ByteBpeTokenizer) -> Self`
  - `to_bytes(&self) -> Vec<u8>`
  - `from_bytes(bytes: &[u8]) -> Result<Self>`
  - `to_tokenizer(&self) -> Result<LoadedTokenizer>`
  - `save(&self, path: impl AsRef<Path>) -> Result<()>`
  - `load(path: impl AsRef<Path>) -> Result<Self>`
  - Accessors: `format_version()`, `kind()`, `vocab_size()`, `add_bos()`, `add_eos()`, `special_tokens()`, `char_entries()`, `bpe_merges()`, `tokenizer_fingerprint()`, `checksum()`
- `LoadedTokenizer`: `Character(Tokenizer) | ByteBpe(ByteBpeTokenizer)` with `kind()`, `vocab_size()`, `encode()`, `decode()`, `special_tokens()`, `as_character()`, `as_byte_bpe()`, `into_character()`, `into_byte_bpe()`.
- Convenience functions: `save_artifact`, `load_artifact`, `save_character_artifact`, `save_bpe_artifact`, `load_tokenizer_artifact`, `tokenizer_fingerprint_char`, `tokenizer_fingerprint_bpe`.

---

## 3. Fingerprint and Integrity Distinction

1. **Artifact integrity (`checksum`):** 64-bit FNV-1a over domain tag `b"minijarvis-tokenizer-artifact-checksum-v1"` and all canonical payload bytes preceding the `checksum` line. Detects file corruption or truncation.
2. **Tokenizer identity (`tokenizer_fingerprint`):** 64-bit FNV-1a over domain tag `b"minijarvis-language-model-tokenizer-v1"`, `kind`, `add_bos`, `add_eos`, `vocab_size`, `special_tokens`, and either `char_entries` (Character) or `merges` (ByteBpe). Owned by `mj-tokenizer` and shared with `mj-burn::TokenizerFingerprint`.
3. **Checkpoint metadata identity (`metadata.txt`):** `TokenizerIdentity { kind, vocab_size, fingerprint }` recorded in v2 checkpoint metadata to bind `model.bpk` weights to the exact tokenizer used during training.

---

## 4. Checkpoint Integration (`mj-burn`)

Checkpoint directory layout for tokenizer-aware runs:

```text
checkpoints/<experiment>/
  model.bpk
  optimizer.bpk
  metadata.txt
  tokenizer/
    artifact.txt
```

- `LanguageModelTokenizer` gains `fn to_artifact(&self) -> Option<TokenizerArtifact>` (default `None` for custom mock tokenizers; `Some(...)` for `Tokenizer`, `ByteBpeTokenizer`, and `LoadedTokenizer`).
- `LanguageModelTrainer::save_checkpoint` atomically writes `tokenizer/artifact.txt` when a tokenizer artifact is bound.
- New loading APIs:
  - `LanguageModelTrainer::load_checkpoint_with_artifact(&dir) -> Result<(Self, LoadedTokenizer)>`
  - `load_checkpoint_tokenizer(&dir) -> Result<LoadedTokenizer>`
  - `load_language_model_checkpoint_with_tokenizer(model, &dir) -> Result<(Transformer, LoadedTokenizer)>`
  - `identity_from_artifact(&TokenizerArtifact) -> TokenizerIdentity`
- All validations (metadata v2, model config, artifact integrity, and `TokenizerIdentity` match) run **before** loading `model.bpk` or `optimizer.bpk`.
- Backward compatibility preserved for legacy v1 checkpoints (`load_legacy_checkpoint`), Part 6E v2 checkpoints without `tokenizer/` (`load_checkpoint`, `load_checkpoint_with_tokenizer`), and model-only loading (`load_language_model_checkpoint_model`). If `tokenizer/artifact.txt` *is* present on disk, `load_checkpoint` and `load_checkpoint_with_tokenizer` also verify it.

---

## 5. Security, Atomic Saving, and Error Behavior

- **Atomic writes:** `TokenizerArtifact::save` creates a unique temporary file in the destination directory (`.<name>.tmp.<pid>.<seq>` with `create_new(true)`), calls `write_all`, `flush`, and `sync_all`, and atomically renames over the target, cleaning up the temp file on failure.
- **Path safety:** Rejects empty paths, paths without a filename, and paths containing `..` (`Component::ParentDir`).
- **No `unsafe` Rust** and **no new external crate dependencies**.
- **Structured errors:** `MjTokenizerError::{UnsupportedArtifactVersion, CorruptedArtifact, InvalidArtifact}` and `MjBurnError::{Checkpoint, TokenizerMismatch, Tokenizer}`.

---

## 6. Verification Results

Executed with pinned `rustc 1.99.0`:

- `cargo fmt --all -- --check`: passed (exit 0)
- `cargo check --workspace --all-targets`: passed (exit 0, 0 warnings)
- `cargo test --workspace`: passed (exit 0, **230 tests passed, 0 failed, 0 ignored**)
  - `mj-burn`: 97 passed (including 4 new tests in `tests/tokenizer_artifact_checkpoint.rs` and 15 in `tests/checkpoint_v2.rs`)
  - `mj-dataset`: 56 passed
  - `mj-pure`: 45 passed
  - `mj-tokenizer`: 32 passed (including 8 new tests in `tests/artifact.rs`)

---

## 7. Limitations

- Checksum and fingerprint use non-cryptographic 64-bit FNV-1a (sufficient for accidental corruption and identity matching, not adversarial tamper resistance).
- Legacy v1 checkpoints and Part 6E v2 checkpoints created before Part 7A do not contain `tokenizer/artifact.txt` and still require the caller to supply the matching tokenizer externally.
