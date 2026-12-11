# MiniJarvis Part 12C.1 VPS validation infrastructure

## Baseline and historical evidence

The clean VPS checkout started at source baseline `7111cf36cbbd153afccfdfee2370a70b8a2aebeb`. A fast-forward brought in the original Part 12A documentation commit `208d2febe78e94dfab799213aa67393d77c964b9`. Its only change was the historical report. No local transferred evidence bundle was found. The Part 12B report reconstructs the supplied summary and identifies the unavailable raw Colab logs. Historical T4 smoke, bounded lifecycle, cross-backend loads and preliminary timings are evidence from those sessions.

New VPS evidence used revision `da193037ce9593178d0f2ec0733d5f2137d51b7b`, Burn 0.22.1 and Rust/Cargo 1.99.0. Instabox had 7.8 GiB RAM, 4 GiB swap and 9.5 GiB free build disk at the initial audit. The development branch carries the focused infrastructure commits and this report. See [the development branch](https://github.com/thanushayan345/ai/tree/development/pre-training) for the published tip.

## Infrastructure

- `crates/mj-burn/src/validation/{fixture,numeric,parity}.rs` and the parity and resume binaries generate and validate a SHA-256 manifest, create a shared CPU checkpoint, and compare tensors by stable names. The fixture uses independent Tamil, English and mixed text, sequence length 16, batch size 2, dropout zero, seed 42 and Adam at 0.003. It records actual vocabulary and input, target and mask metadata. The initialized checkpoint is shared across backends.
- Numeric comparisons use `abs(candidate-reference) <= atol + rtol*abs(reference)`, with FP32 defaults of `1e-5` and `1e-4`. These tolerances allow FP32 rounding in reductions and elementary operations. IDs, counters and Adam steps agree exactly. Reports include counts and absolute, relative and RMS differences. Incompatible fixture, tokenizer, model or tensor metadata is rejected.
- `validate_unicode.rs` and `scripts/validation/workflows.py` record greedy IDs, margins, raw continuation bytes, UTF-8 validity, replacement counts and stop reasons. The inference CLI prints the continuation. Invalid or incomplete sequences are exercised independently of model generation.
- `benchmark_lm.rs` measures synchronized training, evaluation and batched greedy inference with warm-up excluded from timed repetitions. JSON and CSV record individual repeats and aggregates.
- `scripts/validation/` contains host/GPU sampling, manifests, aggregation and the resumable stage runner. Cargo chooses each executable from its build messages. Evidence reuse checks the clean revision, configuration and recorded artifacts. Benchmark aggregation gates speedup on compatible workloads and profiles.
- Focused Rust tests live under `crates/mj-burn/tests/` and in the validation binaries. Python coverage is in `scripts/validation/test_evidence.py`. The exact handoff lives in [the Colab runbook](docs/validation/PART12C-COLAB-RUNBOOK.md).

## New VPS results

| Check | Verified result |
| --- | --- |
| CPU parity | 312 tensor and scalar comparisons. Maximum absolute difference 0 and zero values outside tolerance. |
| Gradients and Adam | All 37 semantic parameter tensors had finite gradients (379,067 values) and updated after one step. Captured both Adam moments, step/rank metadata, parameter deltas and post-update logits. |
| Resume | 460 comparisons with maximum absolute difference 0. Both paths reached global step 10, completed epoch 1 and next batch cursor 2. |
| CPU checkpoint portability | One additional step produced global step 2. All five source checkpoint files retained their SHA-256 digests. Both tokenizer rejection cases passed. |
| Unicode | Six greedy prompt cases matched token IDs and bytes. Two continuations contained invalid UTF-8 before lossy decoding. |
| Early stopping | Stopped at epoch 2 and step 8. Validation losses 1.218184 and 0.505271. Resuming from epoch 1 reached the same stopping step. |
| CPU regression | 256 passed, 0 failed, 0 ignored across 44 Rust test result blocks. Eight Python evidence tests passed. |
| CUDA compilation | Locked all-targets compile-only check passed in the isolated CUDA target tree. |
| Clippy | Strict checks passed for the library, new validation binaries and numerical test. Workspace strict linting exited 101 on the existing `checkpoint_v2.rs` lints at lines 354 and 467. |
| Evidence | Verified SHA-256 manifest for 312 files. The acceptance aggregate is PARTIAL with 29 passed and 6 GPU cases not run. |

The generated fixture has vocabulary 443 and SHA-256 identity `6725c5b0cb0c087aa9b4ccd62c2b70d9b375050cc9ab42e320cee8add4d971c5`. CPU evidence is retained in `/data/workspace/mj12c1-verified` on Instabox.

### Bounded CPU benchmark results

Median tokens/s over three dev-profile repetitions with two warm-ups and five measured iterations per repeat.

| Mode | B1 | B2 | B4 |
| --- | ---: | ---: | ---: |
| train | 129.65 | 168.41 | 196.59 |
| eval | 695.60 | 713.63 | 717.92 |
| infer | 44.33 | 45.09 | 45.22 |

Across the nine benchmark processes, the largest GNU time maximum RSS was 24,752 KiB. Linux build samples recorded at least 5.95 GiB available RAM and 4.91 GiB free disk. Cargo target sizes were approximately 3.3 GiB for CPU and 639 MiB for CUDA. GPU metrics were unavailable on Instabox.

### Verification commands

```bash
export CARGO_BUILD_JOBS=2 CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0
cargo fmt --all -- --check
CARGO_TARGET_DIR=$PWD/target/validation-cpu cargo check --workspace --all-targets --locked
CARGO_TARGET_DIR=$PWD/target/validation-cpu cargo test --workspace --locked
CARGO_TARGET_DIR=$PWD/target/validation-cuda cargo check --locked -p mj-burn --all-targets --features cuda
python3 -B -m unittest discover -s scripts/validation -v
bash -n scripts/validation/run_colab_validation.sh
scripts/validation/run_colab_validation.sh all --mode cpu --profile dev --evidence /data/workspace/mj12c1-verified
```

## Acceptance

| Criteria | Status |
| --- | --- |
| Repository and resource audit, source verification and historical evidence preservation | PASS |
| CPU/CUDA build isolation, Flex default, model architecture and checkpoint compatibility | PASS |
| Numerical utility, fixture, CPU forward logits, gradients, Adam update and optimizer-state comparison | PASS |
| CPU resume tensor comparison and step/cursor verification | PASS |
| Cross-backend portability stages prepared, CPU control, read-only evaluation, valid tokenizer mismatch and checksum corruption | PASS |
| Greedy token IDs, raw Unicode inspection and tokenizer round trip | PASS |
| Early stopping, periodic/best/latest checkpoints and resumed patience on CPU | PASS |
| CPU train, evaluation and inference benchmarks | PASS |
| Host monitoring and synthetic GPU parser verification | PASS |
| Evidence manifest, aggregation and resumable runner | PASS |
| Full CPU regression and CUDA compile-only validation | PASS |
| Colab commands, focused Git commits and published development branch | PASS |
| Scope limited to bounded CPU workloads on the VPS | PASS |
| Part 12C.2 hardware parity, GPU resume, transfer, early stopping and performance | NOT_RUN |

## Implementation commits

| Commit | Scope |
| --- | --- |
| `7929b42` | Reconstructed Part 12B historical evidence |
| `8987a59` | Deterministic fixture and numerical comparison |
| `3c83d19` | Greedy token and Unicode byte inspection |
| `f6d56ac` | Bounded benchmarks |
| `4916cc6` | Monitoring, manifests and aggregation |
| `fed6c62` | Resumable Colab workflow and runbook |
| `7852641` | Gradient, optimizer and resume validation |
| `da19303` | Clean revision checks and detailed evidence aggregation |

## Limitations and Colab handoff

FP32 comparison tolerances are provisional for CUDA hardware. Resume evidence covers a zero-dropout fixture and a fixed batch order. Checkpoints do not serialize RNG state. Sampled VRAM and RSS are periodic observations. CPU benchmark timings describe the bounded VPS fixture. GPU speedup and hardware resource measurements require compatible CPU and CUDA benchmark records from Part 12C.2.

```bash
export MJ_EVIDENCE_DIR=/content/part12c2-evidence
runner=scripts/validation/run_colab_validation.sh
for stage in environment cpu-reference cuda-parity resume portability unicode early-stopping benchmarks summarize; do
  "$runner" "$stage" --mode gpu --gpu-index 0 --profile release --jobs 2 || break
done
python3 scripts/validation/generate_manifest.py verify --root "$MJ_EVIDENCE_DIR"
```

Part 12C.2 acceptance requires actual T4 forward, gradient and Adam parity, ten versus five-plus-five resume, both cross-backend transfer directions, Unicode token and byte comparison, GPU early stopping and matched warmed benchmarks with resource evidence. Preserve the generated manifest and raw evidence in persistent storage.
