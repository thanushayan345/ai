# Part 5D — Language Model Evaluation

## Scope

Part 5D adds a small, deterministic evaluation framework for the existing Burn
decoder-only language model. It evaluates held-out next-token datasets or
batches, reports standard metrics, compares reports, and can evaluate a loaded
Part 5C checkpoint without further training.

This part does not implement BPE, GPU backends, Android packaging, quantization,
MiniASR, MiniTTS, large-scale training, or new training algorithms.

## Implemented API

New module: `crates/mj-burn/src/evaluation.rs`

- `EvaluationConfig` — batch size + `DatasetSplit` (train/validation) selection.
- `EvaluationReport` — `mean_loss`, `perplexity`, `token_accuracy`, `tokens`,
  `batches`.
- `EvaluationComparison` — baseline/candidate deltas.
- `LanguageModelEvaluator` — evaluation over `NextTokenBatch` values, datasets,
  or a loaded checkpoint.
- `evaluate_language_model_logits` — metric calculation from logits/targets.
- `perplexity_from_loss` — safe perplexity conversion.
- `validate_disjoint_documents` — guard against document-id overlap.
- `compare_evaluation_reports` — baseline-vs-candidate comparison.
- `load_language_model_checkpoint_model` (in `lm_training`) — model-only
  checkpoint load used by evaluator checkpoint loading.

## Metric definitions

- **Mean cross-entropy loss**: token-weighted average negative log-probability
  over all evaluated targets.
  `loss = -(1/N) * sum(log p(target_t | context_t))`
- **Perplexity**: `PPL = exp(loss)`. `perplexity_from_loss` returns `None` for
  non-finite/negative loss or non-finite exponentiation.
- **Token-level accuracy**: exact argmax match rate.
  `accuracy = correct_tokens / total_tokens`
- **Totals**: `tokens` is total evaluated target positions; `batches` is the
  number of evaluated batches.

## Data integrity and reproducibility

- Evaluation clones the model with `valid()` so dropout is disabled.
- No backward pass, optimizer update, or model parameter mutation occurs.
- The evaluator validates tokenizer vocabulary size against model vocab size.
- Batch rows, sequence lengths, context length, and token ids are validated.
- Non-finite logits/loss are rejected as typed errors.
- `validate_disjoint_documents` rejects overlapping document ids between train
  and evaluation datasets.
- Repeated evaluations are deterministic for fixed model/dataset/device state.

## Tamil + English held-out evaluation

Example: `cargo run -p mj-burn --example mj-burn-lm-eval`

The example trains a tiny random-initialized Transformer on a local Tamil,
English, and mixed corpus, saves a checkpoint, reloads it, and evaluates
separate held-out Tamil, English, mixed, and combined documents. The held-out
documents are separate document ids and are checked with
`validate_disjoint_documents`.

Observed debug-build results on this machine:

| Metric | Result |
| --- | ---: |
| Training documents / vocab | 12 / 67 |
| Training samples | 51 train |
| Training run | 4 epochs, 52 steps, 3,264 tokens |
| Training loss | 4.401859732 -> 2.345556521 |
| Training wall time | 9.084 s |
| Checkpoint | model 438,796 B, optimizer 883,200 B, metadata 218 B |
| Tamil held-out | loss 3.923731062, PPL 50.588843, accuracy 0.194444, tokens 144, batches 5 |
| English held-out | loss 3.559075942, PPL 35.130719, accuracy 0.125000, tokens 208, batches 7 |
| Mixed held-out | loss 2.882658508, PPL 17.861696, accuracy 0.250000, tokens 144, batches 5 |
| Combined held-out | loss 3.468564303, PPL 32.090637, accuracy 0.181452, tokens 496, batches 16 |
| Deterministic repeated report | true |
| Evaluation wall time | 0.590 s |
| Process wall time | 11.16 s |
| Peak RSS (`/usr/bin/time -v`) | 1,031,716 KB |

These numbers are from one tiny local corpus/model and are not a language
quality claim.

## Checkpoint evaluation

The test and example paths load a saved Part 5C-style checkpoint model and
evaluate without training. Checkpoint loading validates metadata version and
exact model configuration. Tokenizer vocabulary compatibility is checked before
evaluation.

## Tests

`crates/mj-burn/tests/evaluation.rs` adds 10 tests:

1. Perplexity calculation and overflow/invalid handling.
2. Token accuracy from argmax predictions.
3. Evaluation loss matches causal language-model loss.
4. Empty dataset/batch rejection.
5. Invalid/non-finite logits rejection.
6. Inference-mode dropout behavior (deterministic).
7. No parameter updates during evaluation.
8. Checkpoint evaluation without training.
9. Tamil/English/mixed held-out evaluation and leakage guard.
10. Deterministic reports and report comparison.

## Verification

Run from `/data/home/ai`:

```bash
cargo fmt --all -- --check
cargo check --workspace --all-targets
cargo clippy --workspace --all-targets -- -D warnings
cargo test --workspace
/usr/bin/time -v cargo run -q -p mj-burn --example mj-burn-lm-eval
```

Observed test total: 117 passed, 0 failed (45 mj-burn, 45 mj-pure, 11
mj-tokenizer, 16 mj-dataset, 0 doc-tests).

## Limitations

- Tiny synthetic/local corpora; metrics are not evidence of language
  understanding or generalization.
- Character-level tokenizer and tiny model only.
- No perplexity by token class/language beyond separate dataset runs.
- No confidence intervals, bootstrap, or statistical significance tests.
- No persisted evaluation report format.
- CPU-only Flex backend; no Android runtime measurements.
