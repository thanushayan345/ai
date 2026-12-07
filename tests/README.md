# Cross-crate tests and fixtures

This directory is reserved for integration tests and shared fixtures that span
multiple crates (for example, parity checks between the two forward
implementations or tokenizer-to-model token-id checks).

Crate-local tests currently live next to their crates:

- `crates/mj-burn/tests/forward.rs`
- `crates/mj-burn/tests/components.rs`
- `crates/mj-burn/tests/training.rs`
- `crates/mj-burn/tests/transformer.rs`
- `crates/mj-burn/tests/language_model.rs`
- `crates/mj-burn/tests/evaluation.rs`
- `crates/mj-pure/tests/public_api.rs`
- `crates/mj-pure/tests/training_smoke.rs`
- `crates/mj-tokenizer/tests/tokenizer.rs`
- `crates/mj-tokenizer/tests/bpe.rs`
- `crates/mj-dataset/tests/dataset.rs`
- `crates/mj-dataset/tests/bpe_dataset.rs`
- `crates/mj-dataset/tests/corpus_benchmark.rs`

Run everything with:

```bash
cargo test --workspace
```

The Burn component tests cover embeddings, self-attention, feed-forward,
residual shape handling, and invalid configurations. The Burn training tests
cover synthetic loss reduction, plain-device rejection, invalid configuration,
and model-plus-optimizer checkpoint round-trips. The Transformer tests cover
positional encoding, layer normalization, causal masks, future-token leakage,
block/model dimensions, invalid token IDs, context limits, greedy generation,
and training/inference dropout behavior. The character-tokenizer tests cover
Tamil, English, mixed text, numbers, punctuation, whitespace, Unicode
round-trips, unknown tokens, empty input, special tokens, save/load, and invalid
token ids. The BPE tests cover all 256 byte values, exact Tamil/English/mixed
round-trips, whitespace and combining marks, unseen Unicode, BOS/EOS, invalid
ids, deterministic training and serialization, save/load, malformed and
duplicate records, tie-breaking, document boundaries, vocabulary limits, and
special-token merge rejection.

The dataset tests cover TXT/JSONL loading, custom JSONL fields, invalid records,
cleaning, document splitting, invalid UTF-8, deterministic document-level
splitting, leakage prevention, chunking, next-token alignment, empty documents,
statistics, and batching. The BPE dataset tests cover Tamil, English, and mixed
documents, empty/short inputs, sequence length and stride, partial batches,
train/validation separation, no cross-document windows, tokenizer immutability,
validation-only tokenizer-training exclusion, invalid token ids and vocabulary
mismatch, character-path compatibility, deterministic construction, statistics
and metadata, multiple windows, BOS/EOS behavior, local paths, split document
ids, and datasets built with learned BPE merges. The corpus benchmark tests
cover Tamil/Latin/mixed script counts, digit/punctuation/whitespace/other
code-points, empty and whitespace-only documents, exact duplicate groups,
duplicate-aware split consistency, naive duplicate split-crossing reports,
deterministic directory order, invalid UTF-8, malformed JSONL, custom JSONL
fields, character/BPE benchmark consistency, vocabulary bounds, training-only
BPE fitting, validation isolation, reproducible reports, length percentiles,
empty corpora, large documents, and absence of raw corpus text from report JSON.
The language-model tests cover causal cross-entropy
values and numerical stability, target shape/id validation, full-Transformer
backpropagation, optimizer updates and step counting, deterministic validation
without dropout, validation reporting, tiny-corpus overfitting, checkpoint
round-trips, and Tamil + English tokenizer/dataset/training integration.

The evaluation tests cover perplexity, token accuracy, evaluation loss,
empty datasets/batches, invalid logits, inference-mode dropout, no-parameter-update
evaluation, checkpoint evaluation, Tamil/English/mixed held-out documents, and
deterministic report comparison.

The current workspace total is 170 passing tests.
