# Part 9 — Implementation Report

**Audit baseline:** `813cd147db7e800a3fc6f4594bfd6fee8950e1f6`  
**Date:** 2026-12-07

---

## 1. Corpus Preparation Pipeline (`crates/mj-dataset/src/prepare.rs`)

- **`ThreeWaySplit` & `ThreeWaySplitConfig`:** deterministic `Train` / `Validation` / `Test` split assignment via `stable_hash` keyed on cleaned document content.
- **`CorpusLanguageCategory`:** classifies documents into `TamilOnly`, `EnglishOnly`, `CodeSwitched`, or `Other` by Unicode Tamil (`U+0B80..=U+0BFF`) and Latin script ranges.
- **`PreparedCorpus` & `CorpusPreparationConfig`:**
  - Loads `.txt` and `.jsonl` files with UTF-8 validation (recording invalid UTF-8 / JSONL issues in `issues()`).
  - Applies `CleaningConfig::normalize_whitespace()`, filters empty/whitespace-only documents, and removes exact duplicates.
  - Emits `PreparedCorpusStats` and `TokenSplitStats` (`token_statistics(&dyn DatasetTokenizer)`).
- **Starter Corpus & Sources:**
  - `datasets/starter_ta_en.jsonl`: 30 curated Tamil, English, and Tamil-English code-switched sentences (MIT / Apache-2.0).
  - `docs/DATASET_SOURCES.md`: documents starter corpus provenance and open-licensed external sources.

---

## 2. Baseline Training & Safe Checkpointing (`crates/mj-burn/src/baseline_training.rs`)

- **`BaselineConfig`:** configurable `tokenizer_kind` (`ByteBpe` / `Character`), `vocab_size`, `min_pair_frequency`, `d_model`, `n_layers`, `n_heads`, `d_ff`, `sequence_length`, `stride`, `batch_size`, `learning_rate`, `grad_clip_norm`, `epochs`, `max_steps`, `seed`, and `eval_max_new_tokens`.
- **`safe_checkpoint_dir(base_dir, run_name, step)`:** creates `<base_dir>/<run_name>_step_<step:06>`, rejecting `..`/invalid names and refusing to overwrite existing checkpoints.
- **`run_baseline_training` & `resume_baseline_training`:**
  - Trains tokenizer strictly on `Train` split (zero validation/test leakage).
  - Trains/resumes `LanguageModelTrainer` with step cap (`max_steps`), saves a v2 checkpoint + `tokenizer/artifact.txt`, verifies integrity via `ModelEvaluator::from_checkpoint`, and evaluates on held-out `Test` Tamil, English, and code-switched data.
- **CLI Example (`crates/mj-burn/examples/mj-burn-train-baseline.rs`):** end-to-end configurable baseline training and resume CLI.

---

## 3. Verification Results

Executed with pinned `rustc 1.99.0` and `-j 2`:
- `cargo fmt --all -- --check`: exit `0`
- `cargo test -j 2 --workspace`: exit `0`, **242 passed, 0 failed, 0 ignored**:
  - `mj-burn`: 107 passed (including 2 new tests in `tests/baseline_training.rs`)
  - `mj-dataset`: 58 passed (including 2 new tests in `tests/prepare.rs`)
  - `mj-pure`: 45 passed
  - `mj-tokenizer`: 32 passed
- `cargo clippy -j 2 -p mj-burn --tests --examples`: exit `0` (0 warnings in Part 9 code)
- `mj-burn-train-baseline` 5-step smoke run on `datasets/starter_ta_en.jsonl`: exit `0`
