# Part 6C — corpus preparation and tokenizer benchmarking

Part 6C adds a reproducible local-corpus preparation path and compares the
existing character tokenizer with the Part 6A byte-level BPE tokenizer on the
same cleaned documents. It does not train or evaluate a language model.

The implementation is local-only: it reads a user-supplied directory of `.txt`
and `.jsonl` files, reports malformed or unsupported input instead of silently
dropping it, assigns whole duplicate groups to one split, and writes a
versioned JSON report without corpus text.

## Required example

Run with a local corpus directory:

```bash
cargo run -p mj-dataset --example corpus-tokenizer-benchmark -- \
  --corpus /path/to/corpus \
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

Run without `--corpus` to use the clearly labelled demonstration corpus:

```bash
cargo run -p mj-dataset --example corpus-tokenizer-benchmark
```

Defaults: report `corpus-benchmark-report.json`, validation fraction `0.1`,
seed `42`, sequence length `8`, stride `4`, BPE target vocabulary `512`, and
minimum pair frequency `2`.

Input handling:

- Each `.txt` file is one document.
- Each non-blank `.jsonl` line is one document.
- `--jsonl-field` selects the text field; the default is `text`.
- Supported files are discovered recursively in deterministic sorted order.
- Symlinks are not followed and are reported as issues.
- Unsupported files, invalid UTF-8, malformed JSON, missing text fields, and
  non-string text fields are reported. They are never silently discarded.
- Cleaning is explicit. `--cleaning preserve` is the default; `normalize`
  enables the configured line-ending, control-character, whitespace, and trim
  policy.

## Corpus preparation

`CorpusConfig` combines the existing loader, cleaning, document-splitting, and
split-assignment configuration. `Corpus::from_directory` loads a directory;
`Corpus::from_documents` supports tests and the demo.

The corpus keeps both forms of the data:

- original loaded documents, used for original-byte and issue auditing;
- cleaned and optionally split `CorpusDocument` values, used for splitting,
  tokenizer training, and benchmarking.

A `CorpusDocument` records its document, original index, assigned split, and
duplicate group. The split is assigned before tokenizer training or benchmark
encoding.

### Duplicate handling

Duplicate identity is exact equality of cleaned text. Documents with the same
text form a `DuplicateGroup`. The group's canonical document is the member with
the lexicographically smallest document id, and the whole group receives
`SplitConfig::assign(canonical_id)`.

The audit reports the number of duplicate groups, duplicate documents,
documents inside duplicate groups, groups that would cross a naive per-document
split, and documents crossing the final duplicate-aware split. The final count
is expected to be zero. Near-duplicate detection, fuzzy hashing, and semantic
deduplication are not implemented.

## Audit

`CorpusAudit` and `LengthStats` provide:

- input file, source document, and prepared document counts;
- original and cleaned UTF-8 byte counts;
- empty and whitespace-only document counts, before and after cleaning;
- duplicate-group and split-crossing counts;
- invalid-record count;
- Unicode scalar-value document lengths: average, minimum, median, p90, p99,
  and maximum;
- Tamil, Latin, digit, punctuation, whitespace, and other code-point counts;
- documents containing Tamil, documents containing Latin, and documents
  containing both.

The script audit is an approximate Unicode-range classifier, not language
identification. Tamil uses U+0B80–U+0BFF and U+11FC0–U+11FFF. Latin uses a
fixed set of Latin-script ranges. Digits use `char::is_numeric`; punctuation
uses ASCII/common punctuation ranges; whitespace uses `char::is_whitespace`.
Characters are classified in that order, so Tamil marks and Tamil digits count
as Tamil rather than punctuation or digits. "Mixed" means Tamil and Latin
characters occur in the same document; it does not identify the language of the
document.

Percentiles use the nearest-rank method. Median uses the mean of the two middle
values for an even count. Lengths are Unicode scalar values, not grapheme
clusters or display columns.

## Leakage-safe benchmark

`CorpusBenchmark::run` performs the following sequence:

1. Clean and optionally split documents.
2. Group exact duplicates and assign each group one split.
3. Collect only training-document text.
4. Train the character vocabulary from exactly that training text.
5. Train byte-level BPE from exactly the same training text.
6. Encode the same prepared documents with each frozen tokenizer.
7. Build datasets with the corpus's already-assigned splits.
8. Verify token accounting, token-id bounds, next-token alignment, disjoint
   train/validation document ids, and duplicate-group split consistency.
9. Write the versioned report.

The BPE target vocabulary and minimum pair frequency are recorded in the report.
The tokenizer is never fitted or mutated during dataset construction.

`Dataset::from_assigned_document_refs_with_tokenizer` accepts borrowed
documents plus explicit assigned splits. This avoids both leaking a new split
assignment into the benchmark and cloning every document.

## Report

The JSON report has format `minijarvis-corpus-tokenizer-benchmark` and version
`1`. It includes:

- `demonstration_only` and a corpus label;
- sequence length, stride, BPE target/minimum frequency, split settings,
  loader field, cleaning flags, and document-splitting settings;
- corpus audit and typed issues;
- split document/byte counts and seed;
- per-tokenizer vocabulary, merge count, training time, dataset-construction
  time, UTF-8 bytes, token counts, token-length statistics, and sample counts;
- character/BPE compression ratio, token reduction fraction, and UTF-8
  bytes/token;
- verification flags;
- peak RSS (`VmHWM` on Linux) and the in-memory-sample flag.

The report never includes raw corpus text. It can include source paths and error
messages in the issue list, so reports from private corpora should still be
handled as private metadata.

Peak RSS is measured inside the benchmark process from `/proc/self/status`.
Running through `cargo run` adds Cargo's own memory; measure the built example
binary when comparing process memory.

The dataset stores tokenized samples in `Vec`s during measurement. The
benchmark measures one tokenizer at a time and does not write tokenized samples
to disk. Source and cleaned corpus text remain in memory for the duration of
the benchmark. This is an in-memory tool, not a packed or memory-mapped corpus
store.

## Observed demonstration run

No real corpus was provided in this workspace, so the committed example output
is demonstration-only. The built debug binary produced:

```text
corpus: files=0 source_docs=80 prepared_docs=80 train/validation=74/6
utf8 bytes: original=21202 cleaned=21202 train=19408 validation=1794
empty=1 whitespace_only=1 duplicate_groups=4 duplicate_docs=4 invalid_records=0
duplicate leakage: naive_groups_crossing=0 final_docs_crossing=0
unicode: tamil=2431 latin=10745 digits=503 punctuation=523 whitespace=2138 other=0 mixed_tamil_latin_docs=78
document chars: avg=204.25 min=0 median=209.00 max=240 p90=233 p99=240
```

| Metric | Character | Byte-BPE |
| --- | ---: | ---: |
| Vocabulary | 88 | 512 |
| BPE merges | n/a | 252 |
| Tokenizer training time | 0.003351 s | 0.441327 s |
| Dataset construction time | 0.004054 s | 0.643393 s |
| Train / validation tokens | 15,006 / 1,334 | 2,423 / 265 |
| Total tokens | 16,340 | 2,688 |
| Average tokens/document | 204.25 | 33.60 |
| Median tokens/document | 209.00 | 32.00 |
| p90 / p99 tokens/document | 233 / 240 | 59 / 77 |
| Train / validation samples | 3,631 / 323 | 484 / 57 |

Character/BPE token ratio: `6.079`. BPE token reduction fraction: `0.835`.
UTF-8 bytes/token: character `1.298`, BPE `7.888`. Peak RSS was `4,160 KB`;
direct example wall time was about `1.74 s`. The demonstration has no duplicate
group crossing the naive split; synthetic tests cover groups that do.

These numbers measure compression and runtime only. They are not evidence of
better language quality, and the demo corpus is not a real-world benchmark.

## Tests

`crates/mj-dataset/tests/corpus_benchmark.rs` adds 20 tests for:

- Tamil, Latin, mixed-script, digit, punctuation, whitespace, and other counts;
- empty and whitespace-only documents;
- exact duplicate groups and deterministic directory ordering;
- duplicate groups remaining in one split;
- naive and final duplicate split-crossing reports;
- invalid UTF-8 and malformed JSONL;
- custom JSONL text fields;
- character/BPE benchmark consistency and vocabulary bounds;
- training-only BPE fitting and validation isolation;
- reproducible reports;
- averages, median, p90, and p99;
- empty corpora and large documents;
- absence of raw corpus text from report JSON.

The workspace total is now 170 passing tests.

## Verification

Final checks on this workspace:

```bash
cargo fmt --all -- --check
cargo check --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo run -p mj-dataset --example corpus-tokenizer-benchmark
```

All checks passed. The workspace has 170 passing tests and zero failures. The
demonstration-only example completed successfully and wrote the versioned
report. A second smoke run used a temporary local directory containing TXT,
nested JSONL, an unsupported file, and malformed JSON; it completed, reported
the issues, and produced the expected report without including corpus text.

## Limitations

- The audit is approximate and is not a language detector.
- Only exact cleaned-text duplicates are grouped; near duplicates are not.
- The whole corpus and both text forms stay in memory.
- There is no dataset packing, caching, memory mapping, streaming tokenization,
  parallel tokenizer training, or distributed processing.
- The report is metadata-only, but source paths and issue messages can still be
  sensitive.
- Part 6C does not choose a production tokenizer from these compression numbers,
  train a model, measure language quality, add Android support, or start Part 6D.
