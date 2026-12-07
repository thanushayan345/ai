# Part 4 — Complete Transformer architecture

## Scope

Part 4 turns the Part 3 sequence components into a decoder-only Transformer
architecture for future Tamil + English causal language-model training.

This part is architecture only. It does not implement a tokenizer, a real
dataset pipeline, language-model training, MiniASR, MiniTTS, or Android
packaging. The model is randomly initialized, so generated tokens are not
meaningful language output.

## What was built

- Sinusoidal positional encoding with sequence-length and width validation.
- Layer normalization with learnable scale and bias, configurable epsilon, and
  input validation.
- Causal multi-head self-attention using Burn's attention mask support.
- Pre-norm Transformer blocks with causal attention, feed-forward layers, and
  residual connections.
- A configurable decoder-only Transformer model with token embeddings, final
  layer normalization, and a language-model output projection.
- A language-model head producing `[batch, sequence, vocab_size]` logits.
- Greedy autoregressive generation with token validation, context-length
  checks, inference mode, and no sampling strategies.
- A small forward/generation example.
- Eleven Transformer-specific integration tests.

## New files

- `crates/mj-burn/src/positional.rs`
- `crates/mj-burn/src/normalization.rs`
- `crates/mj-burn/src/transformer.rs`
- `crates/mj-burn/src/generation.rs`
- `crates/mj-burn/tests/transformer.rs`
- `crates/mj-burn/examples/mj-burn-transformer.rs`
- `PART4.md`

## Modified files

- `crates/mj-burn/src/components.rs` — added causal masking to
  `SelfAttention`.
- `crates/mj-burn/src/error.rs` — added invalid-token and context-length
  errors.
- `crates/mj-burn/src/lib.rs` — exported the Part 4 API.
- `README.md` — Part 4 status, API, commands, and roadmap.
- `docs/architecture.md` — Part 4 architecture and limitations.
- `docs/burn-engine.md` — Transformer engine notes and tensor shapes.
- `tests/README.md` — Part 4 test inventory.

Existing Part 1–3 code and tests remain in place. `mj-pure` is unchanged.

## Public API

### Positional encoding

- `PositionalEncoding`
- `PositionalEncodingConfig`
- `PositionalEncoding::{new, encoding, forward}`

### Layer normalization

- `LayerNorm`
- `LayerNormConfig`
- `LayerNorm::{new, forward}`

### Attention and blocks

- `SelfAttentionConfig::{new, with_dropout, with_causal}`
- `SelfAttention::{forward, is_causal}`
- `TransformerBlock`
- `TransformerBlockConfig`
- `TransformerBlock::{new, forward}`

### Transformer and language-model head

- `Transformer`
- `TransformerConfig`
- `TransformerConfig::{new, small, with_dropout}`
- `Transformer::{new, forward, generate}`
- `LanguageModelHead`
- `LanguageModelHeadConfig`
- `LanguageModelHead::{new, forward}`

## Default model configuration

`TransformerConfig::small()` uses:

| Setting | Value |
| --- | ---: |
| Vocabulary size | 1,024 |
| Embedding width (`d_model`) | 128 |
| Transformer layers | 2 |
| Attention heads | 4 |
| Feed-forward width (`d_ff`) | 512 |
| Maximum sequence length | 128 |
| Dropout | 0.1 |

These are starting defaults for CPU experimentation, not performance
guarantees. Tests use much smaller configurations.

## Architecture

The model is decoder-only and pre-norm:

```text
token ids [batch, sequence]
  -> token embedding
  -> sinusoidal positional encoding
  -> Transformer block 1
  -> ...
  -> Transformer block N
  -> final layer normalization
  -> language-model head
  -> logits [batch, sequence, vocab_size]
```

Each Transformer block is:

```text
x = x + dropout(causal_self_attention(layer_norm(x)))
x = x + dropout(feed_forward(layer_norm(x)))
```

Causal self-attention prevents a position from attending to later positions.

## Tensor dimensions

| Stage | Shape |
| --- | --- |
| Input token IDs | `[batch, sequence]` |
| Token embedding | `[batch, sequence, d_model]` |
| Positional encoding | `[1, sequence, d_model]` added by broadcast |
| Attention context | `[batch, sequence, d_model]` |
| Attention weights | `[batch, n_heads, sequence, sequence]` |
| Feed-forward output | `[batch, sequence, d_model]` |
| Transformer hidden states | `[batch, sequence, d_model]` |
| Vocabulary logits | `[batch, sequence, vocab_size]` |

For the default configuration with a 4-token input, logits have shape
`[batch, 4, 1024]`.

## Causal masking

`SelfAttentionConfig::with_causal(true)` builds Burn's autoregressive mask for
each forward pass. The mask is `[batch, sequence, sequence]`; future positions
are masked before softmax.

Part 4 tests verify both:

- future attention weights are zero within tolerance;
- changing future input tokens does not change logits at earlier positions
  within numerical tolerance.

## Generation

`Transformer::generate(input_tokens, max_new_tokens)`:

1. switches a model clone into validation mode;
2. validates batch, sequence length, and every token ID;
3. rejects requests whose prompt plus new tokens exceed `max_seq_len`;
4. runs a forward pass and takes the last-position logits;
5. selects the highest-scoring token for each batch item;
6. appends the token and repeats.

The method returns the prompt plus generated tokens as
`Tensor<2, Int>` with shape `[batch, prompt_sequence + max_new_tokens]`.
Only greedy decoding is implemented. Sampling, temperature, top-k, top-p,
beam search, KV caching, and stop-token handling are not implemented.

Example:

```bash
cargo run -p mj-burn --example mj-burn-transformer
```

The example uses `TransformerConfig::small()` and prints the logits shape and a
greedy continuation. Because weights are random, the generated IDs are not
meaningful text.

## Tests

`crates/mj-burn/tests/transformer.rs` adds 11 tests:

1. positional encoding shape and sinusoidal pattern;
2. layer-normalization output;
3. layer-normalization width validation;
4. causal attention mask;
5. future-token information leakage;
6. Transformer block forward pass;
7. multiple blocks and language-model logits;
8. invalid token IDs;
9. context-length validation;
10. greedy generation;
11. training-mode versus inference-mode dropout behavior.

## Verification

Commands:

```bash
cargo fmt --all -- --check
cargo check --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
```

All required commands passed. Actual workspace test result:

```text
mj-burn:  0 unit + 7 component + 3 forward + 4 training + 11 transformer = 25
mj-pure: 42 unit + 2 public API + 1 training smoke = 45
total:   70 passed; 0 failed
```

Observed workspace test run: wall time `0:03.62`, maximum RSS `1,018,584 KB`.
Doc-tests: `0` for both crates.

The Transformer example also ran successfully:

```bash
cargo run -p mj-burn --example mj-burn-transformer
```

Observed with the default small configuration:

- logits shape `[1, 4, 1024]`;
- generated shape `[1, 12]` for a 4-token prompt plus 8 new tokens;
- wall time `0.40 s`;
- maximum RSS `17,736 KB` (`~17.3 MiB`).

The generated token IDs in that run were
`[1, 2, 3, 4, 800, 770, 708, 768, 281, 875, 761, 741]`. They come from random
weights and are not meaningful text.

## Known limitations

- No tokenizer, dataset loader, or trained language model.
- Random initialization only; greedy output is not meaningful language.
- No KV cache; generation recomputes the full prefix each step.
- No sampling, beam search, temperature, top-k, top-p, or stop-token logic.
- No learning-rate schedule, validation split, checkpoint manifest, or training
  experiment for the Transformer yet.
- No learned positional embeddings, rotary embeddings, or ALiBi.
- No padding mask, batched variable-length prompts, or packed sequences.
- CPU Flex backend only; no GPU support is claimed.
- Android/Exynos packaging and release-size measurement are not included.

## Recommended Part 5

Implement the tokenizer and a tiny local next-token dataset pipeline, then add a
Transformer training smoke test that verifies loss reduction and checkpoint
round-trips. Real Tamil/English training should wait until the tokenizer,
dataset validation, and training/evaluation loop are in place.
