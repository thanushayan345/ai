# Part 6B — BPE Dataset Integration

## Scope

Part 6B integrates the Part 6A `ByteBpeTokenizer` into `mj-dataset` while
preserving the existing Part 5B character-tokenizer pipeline. The dataset crate
now accepts either tokenizer through a small encoding abstraction, validates
token ids and vocabulary compatibility, and exposes dataset metadata for later
training/evaluation use.

This part does not change `mj-tokenizer`, train a BPE language model, alter the
Transformer, add optimizers/schedulers, use a GPU, quantize weights, package
Android, add MiniASR/MiniTTS, download datasets, or retrain tokenizers during
dataset construction. The existing character dataset API and behavior remain
available.

## Tokenizer abstraction

New module: `crates/mj-dataset/src/tokenizer.rs`

- `DatasetTokenizer` — encoding contract implemented by `Tokenizer` and
  `ByteBpeTokenizer`.
- `TokenizerKind` — `Character` or `ByteBpe`, with `as_str` and `Display`.

`DatasetTokenizer` exposes:

```text
kind() -> TokenizerKind
vocab_size() -> usize
encode(text) -> Vec<u32>
special_tokens() -> SpecialTokens
add_bos() -> bool
add_eos() -> bool
```

The contract requires every encoded id to be smaller than `vocab_size`, encoding
to leave tokenizer state unchanged, and BOS/EOS insertion to follow the
tokenizer's own configuration. Dataset construction never trains or fits a
tokenizer.

Existing character constructors keep their signatures:

```text
Dataset::from_documents(... &Tokenizer ...)
Dataset::from_path(... &Tokenizer ...)
Dataset::from_paths(... &Tokenizer ...)
Dataset::from_paths_with_loader(... &Tokenizer ...)
```

They now delegate through the same internal builder used by BPE.

## BPE dataset constructors

New BPE-compatible constructors accept an already-trained tokenizer:

```text
Dataset::from_documents_with_bpe(documents, &ByteBpeTokenizer, &DatasetConfig)
Dataset::from_path_with_bpe(path, &ByteBpeTokenizer, &DatasetConfig)
Dataset::from_paths_with_bpe(paths, &ByteBpeTokenizer, &DatasetConfig)
Dataset::from_paths_with_loader_and_bpe(paths, loader_config,
                                       &ByteBpeTokenizer, &DatasetConfig)
```

A generic entry point is also available for the abstraction:

```text
Dataset::from_documents_with_tokenizer(documents, &dyn DatasetTokenizer,
                                      &DatasetConfig)
```

All paths use one builder; there is no duplicated BPE dataset pipeline.

## Construction flow

The pipeline keeps the Part 5B order:

```text
document -> cleaning -> optional document split -> deterministic split by id
         -> tokenizer.encode -> token-id validation
         -> sequence_length + 1 windows -> input/target samples
         -> statistics + metadata
```

For each usable document:

- `NextTokenSample.input` is the first `sequence_length` token ids of a window.
- `NextTokenSample.target` is the same window shifted by one token.
- Windows use the configured `stride`.
- A window never crosses a document boundary.
- Document ids are preserved, including `doc#N` ids from document splitting.
- Empty and short documents are counted separately.
- Batches preserve a partial final batch.

The builder validates every encoded token id before windowing. An out-of-range
id returns:

```text
MjDatasetError::InvalidTokenId {
    token_id,
    vocab_size,
    document_id,
}
```

It also rejects zero-sized vocabularies and special-token ids outside the
vocabulary as `MjDatasetError::InvalidConfig`.

## Training the BPE tokenizer separately

BPE merge learning is not part of dataset construction. Train the tokenizer on
training documents only, then pass the frozen tokenizer to the dataset:

```rust
let training_texts = documents
    .iter()
    .filter(|document| config.split.assign(document.id()) == DatasetSplit::Train)
    .map(TextDocument::text);

let bpe = ByteBpeTokenizer::train(
    training_texts,
    BpeTrainConfig::new(384),
)?;

let dataset = Dataset::from_documents_with_bpe(documents, &bpe, &config)?;
```

This prevents validation text from influencing merge rules. `SplitConfig::assign`
is public specifically so callers can identify training documents before BPE
training. If `DocumentSplitConfig` is enabled, the dataset assigns splits using
the generated `original-id#partition` ids; callers should prepare the same
cleaned/split document ids before training, or use one input document per source
document as the comparison example does.

Dataset construction calls only `encode`, which takes `&self`. Tests verify that
merges, vocabulary size, and encodings are unchanged after construction.

## Metadata

`DatasetMetadata` is computed from stored tokenizer/config fields and
`DatasetStatistics`, avoiding duplicate counters:

```text
tokenizer_kind
tokenizer_vocab_size
add_bos / add_eos
sequence_length / stride
documents
train_documents / validation_documents
samples
train_samples / validation_samples
tokens
train_tokens / validation_tokens
```

`Dataset::metadata()` returns it. Convenience accessors also expose
`tokenizer_kind`, `tokenizer_vocab_size`, `sequence_length`, and `stride`.
`DatasetStatistics` remains available for detailed input/split/empty/short
document counts.

## Comparison example

Command:

```bash
cargo run -p mj-dataset --example dataset-tokenizer-compare
```

The example uses the same 24-document Tamil + English corpus for both paths. It
trains both tokenizers on the same **17 training documents only**, then builds
both datasets with `sequence_length=8`, `stride=4`, validation fraction `0.25`,
and seed `42`.

Observed debug-build output:

```text
Dataset tokenizer comparison
same corpus; both tokenizers trained only on the 17 training documents
split: validation_fraction=0.25 seed=42 | sequence_length=8 stride=4

metric                                    character           byte_bpe
tokenizer vocabulary size                        72                384
BPE merges                                      n/a                124
dataset construction time (s)              0.000574           0.035846
input documents                                  24                 24
split documents                                  24                 24
usable documents                                 24                 24
train / validation docs                      17 / 7             17 / 7
train / validation samples                383 / 145           102 / 74
total samples                                   528                176
total source tokens                            2270                860
avg tokens/document                           94.58              35.83
avg tokens/sample                              4.30               4.89
window input tokens                               8                  8

Both datasets produced valid aligned next-token samples.
Lower token counts are not by themselves evidence of better language quality.
```

The example checks tokenizer-kind/vocabulary metadata, exact input/target
alignment, vocabulary bounds, non-empty train and validation batches, and both
splits. Process wall time was `0.15 s`; peak RSS was `75,672 KB`.

BPE emits fewer source tokens on this corpus because subword merges shorten the
token stream. That is a sequence-length result, not a language-quality claim.

## Tests

`crates/mj-dataset/tests/bpe_dataset.rs` adds 20 tests:

1. BPE encoding of Tamil documents.
2. BPE encoding of English documents.
3. Mixed Tamil + English documents.
4. Empty and short documents.
5. Next-token input/target alignment.
6. Sequence length and stride.
7. Partial final batches.
8. Document-level train/validation separation.
9. No cross-document token windows.
10. No tokenizer mutation during construction.
11. Validation documents excluded from tokenizer training.
12. Invalid token ids and vocabulary mismatch.
13. Character-tokenizer compatibility.
14. Deterministic dataset construction.
15. Statistics and metadata correctness.
16. Multiple windows from large documents.
17. BOS/EOS behavior for BPE and character tokenizers.
18. BPE datasets from local TXT/JSONL paths.
19. Preserved split document ids.
20. Valid windows with learned BPE merges.

The existing 16 Part 5B dataset tests still pass unchanged.

## Files created or changed

Created:

- `crates/mj-dataset/src/tokenizer.rs`
- `crates/mj-dataset/tests/bpe_dataset.rs`
- `crates/mj-dataset/examples/dataset-tokenizer-compare.rs`
- `PART6B.md`

Changed:

- `crates/mj-dataset/src/dataset.rs`
- `crates/mj-dataset/src/error.rs`
- `crates/mj-dataset/src/lib.rs`
- `crates/mj-dataset/Cargo.toml` (description only)
- `README.md`
- `docs/architecture.md`
- `tests/README.md`

No file in `mj-tokenizer`, `mj-pure`, or `mj-burn` was changed for Part 6B.

## Verification

Run from `/data/home/ai`:

```bash
cargo fmt --all -- --check
cargo check --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo run -q -p mj-dataset --example dataset-tokenizer-compare
```

Observed results:

- `cargo fmt --all -- --check`: pass.
- `cargo check --workspace --all-targets`: pass.
- `cargo clippy --workspace --all-targets -- -D warnings`: pass.
- `cargo test --workspace`: 150 passed, 0 failed (`mj-burn` 45, `mj-pure` 45,
  `mj-tokenizer` 24, `mj-dataset` 36, 0 doc-tests).
- Dataset comparison example: exit 0; both datasets valid.

Git diff inspection was not possible because `/data/home/ai` is not a Git
repository (`fatal: not a git repository`).

## Limitations

- BPE datasets are implemented, but BPE language-model training and evaluation
  are not.
- The comparison corpus is tiny and local; token counts are not evidence of
  language quality.
- Tokenizer training is a caller responsibility because it must use training
  documents only.
- Document-split ids must be accounted for when preparing training-only text for
  tokenizer fitting.
- No dataset packing, caching, memory mapping, shuffling, padding, prefetch, or
  on-disk token storage.
- No BPE subword regularization, vocabulary pruning, or multilingual balancing.
- The dataset still stores tokenized samples in memory.
