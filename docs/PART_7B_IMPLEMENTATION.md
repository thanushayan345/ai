# Part 7B — Implementation Report

**Commit base:** `c7e64e22d6a57f01dc3ae6b3d97db8a9f636bb78`  
**Date:** 2026-12-07

---

## 1. Inference Architecture (`crates/mj-burn/src/inference.rs`)

- `LanguageModelInference`:
  - `load(checkpoint_dir)`: reads `metadata.txt` via `read_language_model_checkpoint_metadata`, initializes `Transformer` on `cpu_device()` (`Device::flex()`), validates `metadata.txt`, `tokenizer/artifact.txt`, and `TokenizerIdentity` via `load_language_model_checkpoint_with_tokenizer`, and stores `model.valid()` (inference mode, dropout disabled, no autodiff/optimizer).
  - `from_parts(model, tokenizer)`: validates `tokenizer.vocab_size() == model.vocab_size()` and wraps `model.valid()`.
- `GenerationConfig`: validated configuration (`max_new_tokens`, `sampling`, `stop_on_eos`, `seed`, `add_bos`).
- `SamplingStrategy`: `Greedy`, `Temperature { temperature }`, `TopK { k, temperature }`.
- `GenerationOutput` and `GenerationStats`: returns prompt, decoded generated text, token IDs, and timing/throughput metrics (`prompt_encoding_seconds`, `forward_seconds`, `total_seconds`, `tokens_per_second`).

---

## 2. Next-Token Prediction & Context-Window Handling

- `encode_prompt(prompt, add_bos)` encodes via `LoadedTokenizer::encode_with_boundaries(prompt, use_bos, false)` (never appends EOS to the prompt). If the prompt encodes to an empty sequence, `[bos]` is prepended so the Transformer always receives `sequence >= 1`.
- `next_token_logits(token_ids)` validates non-empty sequence, `sequence <= max_seq_len`, and all IDs `< vocab_size`, runs a single `model.forward` pass, extracts the final position `[vocab_size]` logits via `try_to_vec::<f32>()`, and rejects non-finite values (`MjBurnError::NonFinite`).
- `generate(prompt, config)` checks `prompt_len + max_new_tokens <= max_seq_len` up front and rejects exceeding the context window with `MjBurnError::ContextLengthExceeded` (never silently truncating).

---

## 3. Sampling & EOS / Decoding Behavior

- **Greedy:** selects the lowest token ID achieving the maximum finite logit.
- **Temperature:** validates `temperature.is_finite() && temperature > 0.0`, applies max-shifted `exp(logit / temperature)` softmax, and samples using a deterministic `SplitMix64` PRNG seeded by `config.seed`.
- **Top-K:** validates `k > 0` and `temperature > 0.0`, sorts candidates deterministically (logit descending, token ID ascending on ties), truncates to `k.min(vocab_size)`, and samples from the renormalized distribution.
- **EOS stopping:** when `stop_on_eos` is enabled and `next_token == eos_id`, generation stops immediately without appending EOS to `generated_token_ids`, setting `stats.stopped_on_eos = true`.
- **Decoding:** `decode_generated_tokens` uses `LoadedTokenizer::decode` (which skips PAD/BOS/EOS and preserves Tamil/English UTF-8). For byte-level BPE, if `max_new_tokens` cuts off mid-UTF-8-sequence, `decode_bpe_lossy` falls back to `String::from_utf8_lossy` over token bytes so output is always valid UTF-8.

---

## 4. CLI Usage (`crates/mj-burn/examples/mj-burn-generate.rs`)

```bash
cargo run -p mj-burn --example mj-burn-generate -- \
  --checkpoint /path/to/checkpoint \
  --prompt "வணக்கம்" \
  --max-new-tokens 32 \
  --strategy greedy
```

Supports `--strategy greedy | temperature | top-k`, `--temperature`, `--top-k`, `--seed`, and `--no-eos-stop`.

---

## 5. Verification Results

Executed with pinned `rustc 1.99.0`:

- `cargo fmt --all -- --check`: exit `0`
- `cargo check --workspace --all-targets`: exit `0` (0 warnings)
- `cargo test -p mj-burn --test inference`: exit `0` (**5 passed, 0 failed**, `0.56s`)
- `cargo test --workspace`: exit `0` (**235 passed, 0 failed, 0 ignored**)
  - `mj-burn`: 102 passed (97 existing + 5 new in `tests/inference.rs`)
  - `mj-dataset`: 56 passed
  - `mj-pure`: 45 passed
  - `mj-tokenizer`: 32 passed
- `cargo run -p mj-burn --example mj-burn-generate -- --help`: exit `0`

---

## 6. Known Limitations

- Autoregressive decoding recomputes the full sequence forward pass at each step (no KV cache in Part 7B).
- Random-initialized or tiny test models do not produce coherent language; Part 7B verifies mechanical correctness, determinism, and checkpoint/tokenizer integrity rather than linguistic quality.
