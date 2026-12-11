# Part 12A — Colab GPU Partial Validation Evidence (Preserved)

## Scope
This report preserves the Part 12A Colab GPU validation evidence before Part 12B reruns/fixes. No source code changes were made in Part 12A.

## Source / environment (audited)
- Repository: `https://github.com/thanushayan345/ai`
- Branch: `development/pre-training`
- Baseline/source commit tested: `7111cf36cbbd153afccfdfee2370a70b8a2aebeb` (`Part 11: implement device-aware training infrastructure`)
- Runtime: Google Colab Linux container, 2 vCPU, 12 GiB RAM, Tesla T4 (15360 MiB), NVIDIA driver 580.82.07, CUDA 13.0 (nvcc 13.0.88)
- Rust/Cargo: 1.99.0 (pinned toolchain)
- Burn: 0.22.1

## Successful Part 12A results (historical, evidence preserved)
- `cargo fmt --all -- --check`: PASS
- `cargo check --workspace --all-targets --locked`: PASS
- Existing CUDA smoke test on T4 (Part 11 revision): PASS
  - Command: `MJ_CUDA_DEVICE=0 cargo test --locked -p mj-burn --features cuda --test cuda_smoke -- --ignored --nocapture`
  - Evidence: `/content/part12a-evidence/part12-cuda-smoke.log` shows `Device<Cube(Cuda(Cuda(0)))>` and `1 passed; 0 failed`
- CUDA-enabled CLI builds (`train_lm`, `eval_lm`, `infer_lm`): PASS (built with `--features cuda`)
- CLI sanity checks: invalid GPU index rejected; no silent CPU fallback observed; missing checkpoint errors clear
- Bounded CUDA training run (5 steps): PASS, finite loss/perplexity, checkpoints/metrics written
- Controlled resume comparison on CUDA (Run A 10 steps uninterrupted; Run B 5+5 resumed): PASS for continuation/state restoration (global step/cursor/config/tokenizer), but **not bitwise-identical** (model/optimizer hashes differ; eval metrics slightly differ)
- CUDA evaluation (Run A/B checkpoints): PASS, finite metrics written to JSON/CSV
- CUDA inference (Tamil/English/mixed prompts): commands executed without panic (outputs degenerate/low-quality due tiny 10-step run)

## Key recorded metrics (bounded/sampled, not steady-state)
- 5-step CUDA smoke training (`train.jsonl`, batch 2, seq 16): loss `4.80807409286499`, perplexity `122.49547528639097`, tokens/s `7.983386190534128`, GPU sample 123 MiB / 15360 MiB
- Run A (10 steps) eval: loss `6.026398181915283`, perplexity `414.22039279145827`, bpb `4.305707831989781`
- Run B resumed (10 total steps) eval: loss `6.026398062705994`, perplexity `414.2203434125425`, bpb `4.30570793928171`
- Resume state equality: global_step 10, next_batch 10, same config/tokenizer fingerprint (`7840a8aa0cf3f5da`)

## Incomplete / not verified in Part 12A
- Clean full CPU workspace regression total (249 baseline) not re-established after a local binary-swap artifact
- CPU/CUDA numerical parity (logits/loss/gradients/optimizer step/greedy IDs) not completed
- Throughput benchmarks (CPU+CUDA, warmup/repeats/batch matrix) not completed
- `/usr/bin/time -v` peak RSS / min available RAM / per-run disk deltas not captured
- Read-only eval before/after hash proof incomplete; tokenizer mismatch rejection not exercised
- GPU early stopping / best-checkpoint behavior not exercised on GPU
- Checksum manifests for all artifacts incomplete (partial manifests created here)
- Final consolidated Part 12 report not finalized; no commit/push of validation docs

## Evidence preserved in this workspace
- Logs/metrics copy: `/content/part12a-evidence/` (includes smoke log, help outputs, eval JSON/CSV, inference output, nvidia-smi CSVs, run timing logs, session report)
- Checksums: `/content/part12a-evidence/SHA256SUMS.txt`
- Existing runtime artifacts (still present): `/content/minijarvis-validation/runs/` (Run A/B checkpoints + metrics), `/content/validation-logs/`

## Notes
- The 123 MiB GPU memory value is a sampled snapshot from training metrics, not a peak allocator measurement.
- Resume hash differences do not by themselves prove numeric tensor divergence, but numeric parity was not fully established either.
- No full model training was performed.
