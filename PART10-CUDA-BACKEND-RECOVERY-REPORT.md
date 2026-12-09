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

## CUDA runtime and Part 11 handoff

CUDA runtime status: **NOT VERIFIED**. The GPU smoke test requires an NVIDIA GPU with compatible CUDA runtime libraries. No full language-model training was run.

On a T4 with the pinned Rust toolchain, capture `nvidia-smi` and the output of:

```bash
MJ_CUDA_DEVICE=0 CARGO_BUILD_JOBS=2 cargo test --locked -p mj-burn --features cuda --test cuda_smoke -- --ignored --nocapture
```

Use the GPU results to confirm allocation, kernels, optimizer execution, checkpoint restoration and token generation before relying on CUDA for Part 11. Preserve the CPU validation path and budget memory and disk for the intended training workload.
