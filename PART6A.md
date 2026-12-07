# Part 6A — Byte-Level BPE Tokenizer

## Scope

Part 6A adds a deterministic, Unicode-safe byte-level BPE tokenizer to
`mj-tokenizer`. It lives alongside the Part 5A character tokenizer; the existing
`Tokenizer`, `TokenizerConfig`, `Vocabulary`, and special-token APIs are
unchanged.

This part does not wire BPE into `mj-dataset`, change Transformer training, add
a new model, use a GPU, quantize weights, package an Android build, or add
MiniASR/MiniTTS. The dataset pipeline continues to use the character tokenizer.

## Implemented API

New module: `crates/mj-tokenizer/src/bpe.rs`

- `ByteBpeTokenizer` — train, encode, decode, save, load, inspect merges and
  token bytes.
- `BpeTrainConfig` — target vocabulary size and minimum pair frequency.
  `BpeTrainConfig::default()` uses target size `512` and minimum frequency `2`.
  The minimum supported target is `260`.
- `ByteBpeConfig` — opt-in BOS/EOS insertion, independent of text merging.
- `MergeRule` — `left`, `right`, and `merged` token ids.
- Constants: `BPE_FILE_HEADER`, `BPE_VERSION`, `BYTE_VOCAB_SIZE`,
  `BYTE_TOKEN_BASE`.
- Re-exports from `mj_tokenizer::lib`.

Main methods:

```text
ByteBpeTokenizer::train(texts, BpeTrainConfig)
ByteBpeTokenizer::train_with_config(texts, BpeTrainConfig, ByteBpeConfig)
ByteBpeTokenizer::new(ByteBpeConfig, Vec<MergeRule>)
ByteBpeTokenizer::encode(&str) -> Vec<u32>
ByteBpeTokenizer::decode(&[u32]) -> Result<String>
ByteBpeTokenizer::save(path)
ByteBpeTokenizer::load(path)
ByteBpeTokenizer::vocab_size()
ByteBpeTokenizer::config()
ByteBpeTokenizer::special_tokens()
ByteBpeTokenizer::merges()
ByteBpeTokenizer::token_bytes(id)
```

## Token-id layout

| Token | Id |
| --- | ---: |
| PAD | 0 |
| UNK | 1 |
| BOS | 2 |
| EOS | 3 |
| Raw byte `0x00` | 4 |
| Raw byte `0xFF` | 259 |
| Learned merges | 260 upward |

All 256 byte values are always present. Learned merge ids are contiguous in
training order. The vocabulary size is `260 + number_of_merges`.

## Training algorithm

1. Split the input into documents. Each document becomes a separate sequence of
   byte-token ids; documents are never concatenated.
2. Count adjacent token pairs inside each sequence with a `BTreeMap`.
3. Select the most frequent pair. Ties are broken deterministically by the
   lexicographically lower pair of token ids.
4. Stop if the best pair is below `min_pair_frequency` or the target vocabulary
   size is reached.
5. Assign the next contiguous merge id, concatenate the two tokens' byte
   sequences, record the `MergeRule`, and apply the merge non-overlappingly to
   every document sequence.
6. Repeat until stopped.

Because special-token ids are never inserted into training sequences, PAD, UNK,
BOS, and EOS can never participate in a merge.

## Encoding and decoding

Encoding starts from the raw UTF-8 bytes of the input, then repeatedly applies
the lowest-rank available learned merge. Since merge ids are allocated in
training order, the lowest merge id is the earliest learned merge.

BOS and EOS are inserted only when enabled by `ByteBpeConfig`. Valid UTF-8 text
never encodes to UNK because the byte vocabulary is complete. No Unicode
normalization, case folding, whitespace collapsing, or language-specific
segmentation is performed.

Decoding concatenates the byte sequences for the token ids, skips PAD, BOS, and
EOS, and renders UNK as `U+FFFD`. Valid encoded text round-trips byte-for-byte.
Ids outside the vocabulary return `MjTokenizerError::InvalidTokenId`; manually
constructed byte sequences that are not valid UTF-8 return
`MjTokenizerError::InvalidUtf8`.

## Persistence

The line-oriented, versioned file format contains:

```text
minijarvis-bpe-tokenizer 1
version 1
add_bos false
add_eos false
special 0 <pad>
special 1 <unk>
special 2 <bos>
special 3 <eos>
byte 4 0
...
byte 259 255
merge <left> <right> <merged>
...
```

Saving is deterministic. Loading validates:

- the exact header and supported version;
- duplicate version/BOS/EOS records;
- fixed special-token ids and required special records;
- all 256 byte records, their ids, and duplicate bytes;
- contiguous merge ids starting at `260`;
- unknown merge references;
- duplicate merge pairs;
- special-token ids inside merge rules;
- malformed or unrecognized records.

Merge byte sequences are rebuilt from the validated rules, so a file cannot
silently disagree with the recorded merge tree.

## Character vs BPE comparison

Example: `cargo run -p mj-tokenizer --example tokenizer-compare`

The example trains both tokenizers on the same small Tamil + English corpus and
checks exact round-trips for every case.

Observed debug-build results on this machine:

| Case | UTF-8 bytes | Character tokens | BPE tokens | Bytes/BPE |
| --- | ---: | ---: | ---: | ---: |
| Tamil | 51 | 19 | 18 | 2.833 |
| English | 46 | 46 | 22 | 2.091 |
| Mixed | 57 | 47 | 21 | 2.714 |
| Numbers/punctuation | 60 | 60 | 43 | 1.395 |
| Combining mark | 44 | 35 | 26 | 1.692 |
| Whitespace/control | 29 | 29 | 18 | 1.611 |
| **Total** | **287** | **236** | **148** | **1.939** |

| Result | Value |
| --- | ---: |
| Character vocabulary | 62 |
| BPE vocabulary | 314 |
| BPE merges | 54 |
| Character/BPE token ratio | 1.595 |
| Example wall time | 0.09 s |
| Peak RSS | 75,468 KB |

Fewer BPE tokens reduce sequence length in this tiny example, but these numbers
are not evidence of better language quality, generalization, or downstream
model accuracy.

## Tests

`crates/mj-tokenizer/tests/bpe.rs` adds 13 tests:

1. All 256 byte values are representable.
2. Tamil, English, and mixed text round-trip exactly.
3. Spaces, punctuation, newlines, numbers, and Tamil combining marks round-trip.
4. Previously unseen Unicode uses bytes rather than UNK.
5. BOS/EOS insertion and empty input.
6. Invalid decode ids return typed errors.
7. Training and serialization are deterministic.
8. Save/load preserves merges, token bytes, and BOS/EOS configuration.
9. Malformed files, unsupported versions, duplicate records, and bad merge
   references are rejected.
10. Frequency ties prefer the lexicographically lower pair regardless of input
    order.
11. No merge is learned across document boundaries.
12. Minimum pair frequency and target vocabulary limits are enforced.
13. Special tokens never appear in merges, and manually constructed bad merge
    rules are rejected.

## Verification

Run from `/data/home/ai`:

```bash
cargo fmt --all -- --check
cargo check --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
cargo run -q -p mj-tokenizer --example tokenizer-compare
```

Observed test total after Part 6A: 130 passed, 0 failed (`mj-burn` 45,
`mj-pure` 45, `mj-tokenizer` 24, `mj-dataset` 16, 0 doc-tests).

## Limitations

- BPE is implemented and tested but not yet connected to `mj-dataset`,
  language-model training, or evaluation.
- The comparison corpus is tiny and local; token-count reduction is not a
  language-quality claim.
- No subword regularization, dropout, vocabulary pruning, byte-level
  pretokenization rules, or multilingual balancing is implemented.
- No Unicode normalization or language-specific Tamil segmentation is applied.
- The implementation favors clarity and deterministic behavior over large
  corpus throughput.
