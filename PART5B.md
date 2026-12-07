# Part 5B — local dataset pipeline

## Scope

Part 5B adds `mj-dataset`, a local text pipeline for future MiniJarvis causal
language-model training. It loads `.txt` and `.jsonl` files, validates UTF-8,
cleans text under explicit policies, optionally splits documents, tokenizes
through `mj-tokenizer`, assigns whole documents to train or validation, and
emits fixed-length next-token samples and small batches.

This part does not implement Transformer training, dataset downloads, BPE,
padding, packing, caching, epoch shuffling, prefetching, or Android work. Parts
1–5A remain unchanged except for workspace and documentation updates.

## New crate

```text
crates/mj-dataset/
├── Cargo.toml
├── src/
│   ├── lib.rs
│   ├── loader.rs
│   ├── document.rs
│   ├── cleaning.rs
│   ├── dataset.rs
│   ├── batching.rs
│   ├── split.rs
│   ├── statistics.rs
│   └── error.rs
└── tests/dataset.rs
```

`mj-dataset` was added to the workspace members. Dependencies:

- `mj-tokenizer` by local path;
- `serde_json` for correct JSONL parsing;
- `thiserror` for typed errors.

No neural-network crate is used.

## Pipeline

```text
local .txt/.jsonl
  -> UTF-8 validated document loader
  -> configurable cleaning
  -> optional document splitting
  -> mj-tokenizer
  -> deterministic document-level train/validation assignment
  -> fixed-length token windows
  -> next-token input/target samples
  -> small batches
```

## Loading

- `.txt` is read as one document per file.
- `.jsonl` is read line by line through `BufReader`.
- JSONL blank lines are skipped.
- JSONL records must be objects and use a configurable text field, defaulting
  to `text`.
- Unknown file extensions are rejected.
- Invalid UTF-8 reports path, line, and byte offset where applicable.
- Malformed JSON reports path and line.
- Missing or non-string JSONL text fields report path, line, and field name.
- The JSONL iterator is public for streaming use; `load_jsonl` and
  `load_documents` are collection conveniences.

Example record:

```json
{"text":"Hello தமிழ்","id":1}
```

## Cleaning

`CleaningConfig` independently controls:

- CRLF/CR to LF normalization;
- removal of control characters except newline and tab;
- whitespace collapsing;
- whole-document trimming.

The default policy preserves the source exactly. `normalize_whitespace()`
enables all four. Cleaning operates on Unicode scalar values and does not
normalize Unicode or remove Tamil combining marks.

## Document splitting

`DocumentSplitConfig` either keeps each loaded record as one document or splits
by a configured delimiter. A minimum character count can discard short
fragments. Split ids append a deterministic `#index`, for example
`corpus.txt:3#0`. `DocumentSplitConfig::blank_line()` uses `\n\n` after
line-ending normalization.

## Train/validation splitting

`SplitConfig` contains `validation_fraction` and `seed`. A deterministic stable
hash of the document id and seed selects a bucket. The document is assigned
before tokenization and chunking, so every chunk from one document receives the
same split and overlapping windows cannot leak across train and validation.

The split fraction is validated to be finite and within `[0, 1]`.

## Sequence generation

For sequence length `N`, tokenized documents are sliced into windows of `N + 1`
ids using a configurable positive stride. Each window produces:

```text
input  = window[0..N]
target = window[1..N + 1]
```

Example for `[10, 11, 12, 13, 14]` with `N = 4`:

```text
input  = [10, 11, 12, 13]
target = [11, 12, 13, 14]
```

Documents shorter than `N + 1` are counted and skipped. Empty documents are
counted and produce no samples. BOS/EOS behavior follows the supplied
`mj-tokenizer` configuration.

## Statistics

`DatasetStatistics` tracks:

- loaded input documents;
- documents after splitting;
- non-empty documents;
- empty documents;
- train/validation document counts;
- skipped short documents;
- total, train, and validation token counts;
- train/validation sequence counts.

`total_sequences()` and `total_tokens()` provide aggregate values.

## Batching

`NextTokenSample` stores document id, split, input, and target. `NextTokenBatch`
stores a small set of input and target rows. `batches` validates sample shapes
and a nonzero batch size. `Dataset::{train_batches, validation_batches}` select
the split before batching. Final partial batches are allowed.

## Public API

### Loading

- `LoaderConfig`, `LoaderConfig::new`, `with_text_field`
- `TextFormat::{from_path, Txt, Jsonl}`
- `load_txt`, `load_jsonl`, `load_documents`, `load_documents_with_config`
- `visit_documents`, `iter_jsonl`, `JsonlDocumentIter`

### Documents and cleaning

- `TextDocument::{new, id, source, record, text, char_count, is_empty, into_text}`
- `DocumentSplitConfig::{none, delimiter, blank_line, with_min_chars, split}`
- `CleaningConfig::{preserve, normalize_whitespace, with_*}`
- `clean_text`

### Dataset and batching

- `Dataset::{from_documents, from_path, from_paths, from_paths_with_loader}`
- `Dataset::{train, validation, statistics, is_empty}`
- `Dataset::{batches, train_batches, validation_batches}`
- `DatasetConfig::{new, with_stride, with_cleaning, with_document_split, with_split, validate}`
- `DatasetSplit::{Train, Validation}`
- `SplitConfig::{new, with_seed, validate, assign}`
- `stable_hash`
- `NextTokenSample::{new, from_tokens, sequence_length}`
- `NextTokenBatch::{batch_size, sequence_length}`
- `batches`

### Statistics and errors

- `DatasetStatistics` and aggregate methods
- `MjDatasetError::{Io, UnsupportedFormat, InvalidUtf8, InvalidJson, MissingTextField, NonStringTextField, InvalidConfig}`
- `Result<T>`

## Memory behavior

- JSONL loading and dataset construction are streaming: one line or document is
  held while it is processed.
- Dataset construction processes documents one at a time and stores tokenized
  samples, not the original corpus.
- TXT loading reads one complete file as one document, which is necessary for
  whole-document processing in this phase.
- Batching clones samples into small owned batches. There is no memory mapping,
  sample cache, background prefetch, or packed token file yet.
- Validation is deterministic and does not require random shuffling of chunks.

## Tests

Part 5B adds 16 integration tests in
`crates/mj-dataset/tests/dataset.rs`:

1. TXT loading.
2. JSONL loading with default and custom text fields.
3. Invalid JSON, missing fields, and non-string fields.
4. Tamil and mixed-language preservation.
5. Configurable cleaning without removing combining marks.
6. Invalid UTF-8 in TXT and JSONL.
7. Document splitting with minimum length.
8. Deterministic document-level splitting.
9. Train/validation leakage prevention.
10. Configurable stride chunking.
11. Next-token input/target alignment.
12. Empty documents.
13. Dataset statistics.
14. Small batch generation.
15. Dataset construction from local paths.
16. Dataset and sample configuration validation.

Verified workspace test totals:

| Suite | Tests |
| --- | ---: |
| `mj-burn` | 25 |
| `mj-pure` | 45 |
| `mj-tokenizer` | 11 |
| `mj-dataset` | 16 |
| **Total** | **97** |

Doc-tests: 0. All 97 tests passed.

## Verification

The following commands were run from `/data/home/ai`:

```bash
cargo fmt --all -- --check
cargo check --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

All four commands completed successfully. The final workspace test run reported
97 passing tests and 0 failures.

## Limitations

- No Transformer training or model integration in this phase.
- No dataset downloads; all input is local.
- No BPE or subword tokenization; tokenization is the Part 5A character
  tokenizer.
- No padding, packing, token-file caching, memory mapping, shuffled epochs,
  weighted sampling, or background prefetch.
- TXT files are loaded whole as one document; very large individual TXT files
  still require memory for that document.
- Tokenized samples are stored in memory; there is no disk-backed dataset yet.
- Splitting is deterministic by document hash but does not guarantee an exact
  validation percentage for small document counts.
- No Android packaging or performance benchmark.
