# Part 5A — Tamil + English character-level tokenizer

## Scope

Part 5A adds a reusable character-level tokenizer for Tamil, English, and mixed
Tamil-English text. It is a baseline for the existing Part 4 Transformer; it
does not implement BPE, subword merges, dataset downloads, dataset packing,
Transformer training, sampling, or Android integration.

Parts 1–4 remain unchanged. The new `mj-tokenizer` crate is independent of
`mj-burn` and `mj-pure`. Its only external dependency is `thiserror`.

## New crate

```text
crates/mj-tokenizer/
├── Cargo.toml
├── src/
│   ├── lib.rs
│   ├── error.rs
│   ├── tokenizer.rs
│   └── vocabulary.rs
└── tests/tokenizer.rs
```

`mj-tokenizer` was added to the workspace members in the root `Cargo.toml`.

## Design

Each Unicode scalar value is one character token. The vocabulary reserves four
ids:

| Token | Id |
| --- | ---: |
| PAD | 0 |
| UNK | 1 |
| BOS | 2 |
| EOS | 3 |

Characters discovered from local texts start at id 4. Discovery deduplicates
characters and sorts them by Unicode scalar value, making vocabulary
construction deterministic for the same input set.

Tamil combining marks are preserved as separate Unicode scalar values. Encoding
and decoding concatenate scalar values without normalization, case folding, or
whitespace collapsing, so known text round-trips exactly. English case,
numbers, punctuation, tabs, carriage returns, newlines, spaces, emoji, and
mixed-script text are all ordinary character tokens.

Unknown characters encode to UNK. Decoding UNK produces the Unicode replacement
character `U+FFFD`, because the original character cannot be recovered.
Decoding skips PAD, BOS, and EOS. Decoding an id outside the vocabulary returns
a typed error.

BOS/EOS insertion is opt-in:

```rust
let config = TokenizerConfig::new().with_bos(true).with_eos(true);
let tokenizer = Tokenizer::build_from_texts_with_config(["தமிழ்"], config);
```

## Public API

### `Tokenizer`

- `Tokenizer::build_from_texts(texts)`
- `Tokenizer::build_from_texts_with_config(texts, config)`
- `Tokenizer::new(vocabulary, config)`
- `Tokenizer::with_config(config)`
- `Tokenizer::encode(text) -> Vec<u32>`
- `Tokenizer::decode(ids) -> Result<String>`
- `Tokenizer::save(path) -> Result<()>`
- `Tokenizer::load(path) -> Result<Tokenizer>`
- `Tokenizer::vocab_size()`
- `Tokenizer::vocabulary()`
- `Tokenizer::config()`
- `Tokenizer::special_tokens()`

### `TokenizerConfig`

- `TokenizerConfig::new()`
- `TokenizerConfig::with_bos(bool)`
- `TokenizerConfig::with_eos(bool)`
- Public fields `add_bos` and `add_eos`

### `Vocabulary`

- `Vocabulary::from_chars(chars)`
- `Vocabulary::char_id(character)`
- `Vocabulary::id_to_char(id)`
- `Vocabulary::contains_char(character)`
- `Vocabulary::char_entries()`
- `Vocabulary::special_tokens()`
- `Vocabulary::save(path) -> Result<()>`
- `Vocabulary::load(path) -> Result<Vocabulary>`
- `Vocabulary::len()`, `Vocabulary::is_empty()`, and `Vocabulary::vocab_size()`

### `SpecialTokens`

- `SpecialTokens::new()` / `Default`
- `pad()`, `unk()`, `bos()`, `eos()`, and `count()`
- `entries()`, `name(id)`, `id(name)`, and `is_special(id)`

### Constants and errors

- `PAD_ID`, `UNK_ID`, `BOS_ID`, `EOS_ID`, `SPECIAL_TOKEN_COUNT`
- `PAD_TOKEN`, `UNK_TOKEN`, `BOS_TOKEN`, `EOS_TOKEN`
- `MjTokenizerError::{Io, InvalidFormat, InvalidTokenId}`
- `Result<T>`

## Persistence format

Vocabulary and tokenizer files are versioned, line-oriented UTF-8 text:

```text
minijarvis-tokenizer 1
add_bos true
add_eos true
special 0 <pad>
special 1 <unk>
special 2 <bos>
special 3 <eos>
char 4 32
char 5 10
char 6 2997
```

`add_bos` and `add_eos` lines are written by `Tokenizer::save`; they are
accepted but ignored by `Vocabulary::load`. Character records store decimal
Unicode scalar values, so whitespace and punctuation require no escaping.

Loading validates:

- the versioned header;
- fixed PAD/UNK/BOS/EOS ids and names;
- duplicate special-token ids;
- duplicate character ids and duplicate characters;
- valid Unicode scalar values;
- contiguous character ids starting at 4;
- missing or extra special tokens.

Parent directories are created automatically when saving.

## Tests

Part 5A adds 11 integration tests in
`crates/mj-tokenizer/tests/tokenizer.rs`:

1. English round-trip and vocabulary size.
2. Tamil round-trip.
3. Mixed Tamil + English round-trip.
4. Numbers and punctuation round-trip.
5. Whitespace round-trip.
6. Unicode round-trip with accented text, combining marks, emoji, and Tamil.
7. Unknown character mapping to UNK and lossy decode.
8. Empty text and empty vocabulary behavior.
9. Tokenizer and vocabulary save/load.
10. Special-token ids, BOS/EOS insertion, PAD/BOS/EOS skipping, and UNK decode.
11. Invalid token id rejection on decode.

Verified workspace test totals:

| Suite | Tests |
| --- | ---: |
| `mj-burn` | 25 |
| `mj-pure` | 45 |
| `mj-tokenizer` | 11 |
| **Total** | **81** |

Doc-tests: 0. All 81 tests passed.

## Verification

The following commands were run from `/data/home/ai`:

```bash
cargo fmt --all -- --check
cargo check --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

All passed with no formatting, check, clippy, or test failures.

## Limitations

- Character-level only; no BPE, WordPiece, SentencePiece, or subword merging.
- No Unicode normalization, case folding, or script-specific segmentation.
- Unknown characters are unrecoverable after decoding.
- Vocabulary construction requires text already in memory; there is no corpus
  downloader, file walker, frequency threshold, or dataset packing pipeline.
- No integration with Transformer training or model vocabularies yet.
- No tokenizer performance benchmark or Android packaging.
- No byte-level fallback, so arbitrary binary input is not supported.
