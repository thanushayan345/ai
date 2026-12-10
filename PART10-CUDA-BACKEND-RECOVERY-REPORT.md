# Part 10 CUDA backend recovery

## Repository audit

- Verified Part 9 baseline: `9ca161af9b0f470835e1e023a1873922a94ad3f7`. The working tree was clean and `main` matched `origin/main`. The development branch was absent locally and on origin, so `development/pre-training` was created from the baseline.
- Instabox used Rust and Cargo 1.99.0 and Burn 0.22.1. Neither an NVIDIA device node nor `nvidia-smi` was present.
- Burn 0.22.1 selects the backend through its unified `Device` type. The existing CPU helpers explicitly select Flex. Model initialization takes a device, and the language-model trainer prepares batches on its model's device and enables backpropagation through that device's autodiff context.
- The decoder-only Transformer, model dimensions, tokenizer, checkpoint format, CPU examples, inference and evaluation code retain their Part 9 implementation.

## Changes

| File | Change |
| --- | --- |
| `crates/mj-burn/Cargo.toml` | Opt-in `cuda` feature forwarding to `burn/cuda`. |
| `Cargo.lock` | Added the optional transitive package `cubek-fft` 0.3.1 and resolved feature edges. Existing package versions were retained. |
| `crates/mj-burn/src/backend.rs` | Added explicit CPU and indexed CUDA device selection, including autodiff selection for training. |
| `crates/mj-burn/src/lib.rs` | Exposed selectors and the CUDA availability error. |
| `crates/mj-burn/tests/backend.rs` | Tests Flex selection, training autodiff and the feature-disabled CUDA error. |
| `crates/mj-burn/tests/cuda_smoke.rs` | Ignored GPU smoke test for device identity, tensor allocation, matmul and finite gradients, Transformer forward and one optimizer step, checkpoint restoration and token generation. |
| `PART10-CUDA-BACKEND-RECOVERY-REPORT.md` | Audit, validation results and the GPU test command. |

`BackendKind::Cpu` is the default. Call `device_for_kind(BackendKind::Cuda(index))` for inference or `training_device_for_kind(BackendKind::Cuda(index))` for training and give the returned device to `Transformer::new`. The index is among runtime-visible CUDA devices. An unavailable request returns a CUDA error without falling back to CPU. Existing CPU helpers and CLI examples continue to select Flex explicitly.

## Validation on Instabox

| Command | Result |
| --- | --- |
| `CARGO_BUILD_JOBS=2 cargo fmt --all -- --check` | Passed. |
| `CARGO_BUILD_JOBS=2 cargo check --workspace --all-targets --locked` | Passed. |
| `CARGO_BUILD_JOBS=2 cargo test --workspace --locked` | 244 passed, 0 failed, 0 ignored. The CUDA-only file compiled as an empty test target with CUDA disabled. |
| `CARGO_BUILD_JOBS=2 cargo clippy --workspace --all-targets --locked -- -D warnings` | Failed on existing `type_complexity` and `err_expect` findings in unchanged `checkpoint_v2.rs`, lines 354 and 467. |
| `CARGO_BUILD_JOBS=2 cargo tree -p mj-burn --locked -e normal` | Default dependency tree excludes `burn-cuda`, `cubecl-cuda`, `cudarc` and `cubek-fft`. |
| `CARGO_BUILD_JOBS=2 CARGO_INCREMENTAL=0 cargo check -p mj-burn --all-targets --features cuda --locked` | Passed, including the CUDA smoke target. This check does not link or execute the GPU test. |
| `CARGO_BUILD_JOBS=2 cargo clippy -p mj-burn --lib --test backend --locked -- -D warnings` | Passed. |
| `CARGO_BUILD_JOBS=2 CARGO_INCREMENTAL=0 cargo clippy -p mj-burn --lib --test cuda_smoke --features cuda --locked -- -D warnings` | Passed. |

Instabox reported 7.8 GiB total RAM. Before validation, 483 MiB was in use and 5.1 GiB disk space was available. After validation, 740 MiB was in use and 3.7 GiB disk space was available. These are host snapshots. Peak build RAM and isolated build disk use were unmeasured.

## CUDA runtime validation on Colab Tesla T4

CUDA runtime status: **VERIFIED for the smoke test** at commit `422075c808f2eec566fb313ac000b38cac6cf0f7`. The previously unverified runtime step was executed on a Colab NVIDIA Tesla T4 (15360 MiB VRAM, driver 580.82.07, CUDA toolkit 13.0) with Rust and Cargo 1.99.0 and Burn 0.22.1.

```bash
cd /content/ai
MJ_CUDA_DEVICE=0 CARGO_BUILD_JOBS=2 \
  cargo test --locked -p mj-burn --features cuda --test cuda_smoke \
  -- --ignored --nocapture
```

The cold CUDA build finished in 8 minutes 46 seconds. The smoke test finished in 19.48 seconds with 1 passed, 0 failed, 0 ignored and exit code 0 on `Device<Cube(Cuda(Cuda(0)))>`. It exercised CUDA device selection and synchronization, tensor allocation, matmul, reverse-mode autodiff, Transformer forward, one Adam optimizer step, checkpoint save/restore and greedy token generation.

This proves the CUDA execution path works for the small smoke fixture. It does not measure GPU utilization, peak VRAM, peak system RAM, throughput, sustained load, larger models or multi-GPU behavior. No full language-model training was run. Details, evidence provenance and limitations are recorded in `PART10-CUDA-RUNTIME-VALIDATION-REPORT.md`.

## Part 11 handoff

The runtime path needed for Part 11 is now available: select CUDA explicitly with `BackendKind::Cuda(0)` while keeping `BackendKind::Cpu` as the default. Part 11 should capture `nvidia-smi`, peak VRAM, peak host RAM and tokens per second on its own workload instead of reusing the smoke-test timings. Start with a small subset and short sequences, scale the batch only while memory headroom remains, and keep the existing CPU validation path and checkpoints intact. Part 11 and Part 12 were not started.
