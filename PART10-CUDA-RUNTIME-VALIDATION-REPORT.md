# Part 10 CUDA Runtime Validation Report

## Status

**PASSED — CUDA smoke test executed on a physical NVIDIA GPU.**

This report records the first runtime validation of the optional CUDA backend. It
validates the CUDA execution path for the small Transformer fixture used by the
smoke test. It does **not** validate full-model training, peak memory, throughput,
or long-running stability.

| Item | Value |
| --- | --- |
| Date | 2026-12-10 |
| Repository | `https://github.com/thanushayan345/ai` |
| Working directory | `/content/ai` |
| Branch | `development/pre-training` |
| Validated commit | `422075c808f2eec566fb313ac000b38cac6cf0f7` |
| Commit subject | `Part 10: restore optional CUDA backend integration` |
| Test binary | `crates/mj-burn/tests/cuda_smoke.rs` |
| Test name | `cuda_transformer_smoke` |
| Test log | `/content/validation-logs/part10-cuda.log` |
| Result | 1 passed, 0 failed, 0 ignored |
| Exit code | 0 |

## Repository audit at validation time

- `HEAD` was `422075c808f2eec566fb313ac000b38cac6cf0f7`.
- The working tree was clean.
- `development/pre-training` matched `origin/development/pre-training`
  (`0` commits ahead, `0` behind) before this documentation commit.
- The default backend remained `BackendKind::Cpu`, which selects Burn Flex.
- CUDA remained opt-in through the `cuda` feature on `mj-burn`.
- No model architecture, tokenizer, checkpoint format, or training logic was
  changed for this validation.

## Runtime environment

The following environment was reported by the Colab session that produced the
log. The log itself contains the compile and test output, not the host hardware
enumeration.

| Component | Value |
| --- | --- |
| GPU | NVIDIA Tesla T4 |
| VRAM capacity | 15360 MiB |
| NVIDIA driver | 580.82.07 |
| CUDA toolkit | 13.0 |
| Rust | 1.99.0 |
| Cargo | 1.99.0 |
| Burn | 0.22.1 |
| System RAM | 12 GiB |
| CPU | 2 vCPU |
| Runtime device | `Device<Cube(Cuda(Cuda(0)))>` |

The pinned toolchain in `rust-toolchain.toml` is Rust 1.99.0. `Cargo.lock`
pins Burn 0.22.1, `burn-cuda` 0.22.1, `cubecl-cuda` 0.11.4, `cudarc` 0.19.10,
and the CUDA-only `cubek-fft` 0.3.1.

## Exact test command

```bash
cd /content/ai
MJ_CUDA_DEVICE=0 CARGO_BUILD_JOBS=2 \
  cargo test --locked -p mj-burn --features cuda --test cuda_smoke \
  -- --ignored --nocapture
```

`MJ_CUDA_DEVICE` defaults to `0` in the test when unset. The test is annotated
`#[ignore = "requires an NVIDIA GPU and CUDA runtime"]`, so `--ignored` is
required to execute it. `--nocapture` exposes the runtime device line.

## Recorded results

From `/content/validation-logs/part10-cuda.log`:

| Measurement | Result |
| --- | --- |
| CUDA dependency resolution and compilation | 8 minutes 46 seconds |
| Test execution | 19.48 seconds |
| Tests | 1 passed, 0 failed, 0 ignored |
| Exit code | 0 |
| Runtime device | `Device<Cube(Cuda(Cuda(0)))>` |
| Test outcome | `test cuda_transformer_smoke ... ok` |

The log's final lines:

```text
Finished `test` profile [unoptimized + debuginfo] target(s) in 8m 46s
     Running tests/cuda_smoke.rs (target/debug/deps/cuda_smoke-ecdc3728b3af9b91)

running 1 test
Running CUDA smoke test on Device<Cube(Cuda(Cuda(0)))>
test cuda_transformer_smoke ... ok

test result: ok. 1 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 19.48s
```

## GPU operations exercised by the passing test

1. **Device selection and synchronization**
   - Enumerated CUDA devices through Burn/CubeCL.
   - Selected device index `0` via `device_for_kind(BackendKind::Cuda(0))`.
   - Built an autodiff training device via `training_device_for_kind`.
   - Asserted the device is not the CPU device, equals `Device::cuda(0)`, and is
     in autodiff mode.

2. **Tensor allocation and transfer**
   - Uploaded a `2x2` `f32` matrix to the GPU with `require_grad()`.
   - Read the result and gradient back to the host.

3. **Matrix multiplication kernel**
   - Computed `matrix.matmul(matrix)` on the GPU.
   - Verified the exact result `[7, 10, 15, 22]`.
   - Verified the result stayed on the CUDA device.

4. **Reverse-mode autodiff**
   - Called `sum().backward()` and read the matrix gradient.
   - Verified the exact gradient `[7, 11, 9, 13]` and its device placement.

5. **Transformer construction and forward pass**
   - Built a decoder-only Transformer with vocabulary 8, `d_model` 16, 1 layer,
     2 attention heads, `d_ff` 32, and maximum sequence length 8.
   - Ran a forward pass for token ids `[1, 2, 3]`.
   - Verified logits shape `[1, 3, 8]`, CUDA placement, and finite values.
   - Exercised embedding, positional encoding, self-attention, feed-forward,
     layer normalization, and the language-model head on GPU.

6. **One optimizer step**
   - Trained one epoch on one next-token batch: input `[1, 2, 3]`, target
     `[2, 3, 4]`.
   - Ran loss computation, backward propagation, and an Adam optimizer step on
     the CUDA autodiff device.
   - Reported exactly 1 step and a finite final loss.
   - Confirmed the post-step logits differ from the pre-step logits.

7. **Checkpoint save and restore**
   - Saved model, optimizer, and metadata to a temporary directory.
   - Reconstructed a trainer and loaded the checkpoint on the CUDA device.
   - Confirmed the restored step count is 1 and logits match the saved model
     within `1e-4`.

8. **Autoregressive generation**
   - Generated 1 token from prompt `[1, 2, 3]`.
   - Exercised greedy `argmax` selection and sequence concatenation on GPU.
   - Verified output shape `[1, 4]`, CUDA placement, preservation of the prompt,
     and a generated token inside the vocabulary.
   - Removed the temporary checkpoint directory.

## Measured versus unmeasured

### Measured

- The CUDA smoke test compiled and linked with `--features cuda`.
- The test ran on `Device<Cube(Cuda(Cuda(0)))>` and passed.
- Wall-clock compile duration: 8 minutes 46 seconds.
- Wall-clock test duration: 19.48 seconds.
- Result counts and exit code.
- The exact numerical results, tensor shapes, device identities, finite logits,
  changed logits after one step, checkpoint round-trip tolerance, and generated
  token constraints asserted by the test.

### Not measured

These values were **not** captured by this run and must not be inferred from the
Tesla T4 specification or from the smoke test duration:

- GPU utilization percentage.
- Peak VRAM allocated or reserved.
- Peak system RAM during compilation or test execution.
- Training or inference throughput (tokens/second, samples/second, FLOPs).
- Per-kernel timings, kernel launch counts, or memory-bandwidth utilization.
- GPU power draw, clocks, temperature, or thermal throttling.
- Host disk space used by the build, or isolated incremental build cost.
- Behavior under sustained load, long sequences, larger batches, or multi-epoch
  training.
- Multi-GPU behavior or any device index other than `0`.
- Reduced-precision paths such as `f16`, `bf16`, or mixed precision.
- Full-corpus tokenizer-bound training, evaluation, and sampling strategies.
- CUDA toolkit/driver combinations other than the reported Colab environment.
- CPU regression results on the Colab host. The 244-test CPU suite was validated
  separately on Instabox as recorded in
  `PART10-CUDA-BACKEND-RECOVERY-REPORT.md`.

## Limitations

- The fixture is intentionally small: a `2x2` matmul and a 1-layer, 16-wide
  Transformer with a 3-token sequence. It proves the CUDA path executes, not that
  it scales.
- The test performs host round-trips for exact-value assertions. Those
  synchronizations make the 19.48 seconds unsuitable as a performance metric.
- The 8 minute 46 second compilation includes dependency resolution and a cold
  debug build. It is not a benchmark of incremental builds.
- No full model training was run, and no Part 11 or Part 12 work was started.
- CUDA remains opt-in. The CPU Flex backend remains the default for development,
  tests, CLI examples, and Android.

## Repository changes for this validation

This validation commit is documentation-only:

| File | Change |
| --- | --- |
| `PART10-CUDA-RUNTIME-VALIDATION-REPORT.md` | New runtime validation report with command, environment, results, exercised operations, and limitations. |
| `PART10-CUDA-BACKEND-RECOVERY-REPORT.md` | Updated CUDA status from not verified to verified for the smoke test, with handoff notes. |

No source code, model architecture, tokenizer, checkpoint format, or training
logic changed.

## Part 11 handoff

The CUDA runtime path is now validated for the smoke fixture. Part 11 can rely on
`Device::cuda(0)` being selectable and on allocation, matmul, autodiff, a one-step
Adam update, checkpoint round-trip, and greedy generation working on the T4.

Before using CUDA for a real training workload:

1. Keep `BackendKind::Cpu` as the default and select CUDA explicitly.
2. Capture `nvidia-smi` and GPU memory before, during, and after the run.
3. Start with a small subset and a short sequence length, then scale batch size
   while watching peak VRAM.
4. Record tokens/second and peak VRAM rather than reusing smoke-test timings.
5. Preserve the existing CPU tests and checkpoints so the default path stays
   healthy.
6. Keep generated checkpoints, logs, and datasets out of Git; they are already
   covered by `.gitignore`.

Suggested first measurement command once a training configuration is chosen:

```bash
nvidia-smi --query-gpu=name,memory.total,memory.used,utilization.gpu \
  --format=csv
```

Part 10 stops here. Part 11 and Part 12 were not started, and no full model
training was executed.
