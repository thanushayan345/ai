# Part 12C.2 Colab runbook

On the Tesla T4 runtime, obtain the development branch and record the exact revision. The infrastructure passed the VPS workflow at source revision `da193037ce9593178d0f2ec0733d5f2137d51b7b`.

```bash
git clone --branch development/pre-training https://github.com/thanushayan345/ai.git
cd ai
git pull --ff-only origin development/pre-training
git rev-parse HEAD
rustup toolchain install 1.99.0 --profile minimal --component rustfmt
nvidia-smi
```

Set the evidence path to a writable directory outside the checkout. A runtime-local path such as `/content/part12c2-evidence` is temporary. Use a mounted persistent directory if available. Both Cargo target trees are under `target/validation-{cpu,cuda}`. The runner uses matching build profiles, two jobs by default and disabled incremental compilation.

```bash
export MJ_EVIDENCE_DIR=/content/part12c2-evidence
runner=scripts/validation/run_colab_validation.sh
for stage in environment cpu-reference cuda-parity resume portability unicode early-stopping benchmarks summarize; do
  "$runner" "$stage" --mode gpu --gpu-index 0 --profile release --jobs 2 || break
done
```

Run the same individual stage again to resume after an interruption. Successful compatible stages reuse their verified artifacts. Use the same checkout revision, profile, GPU selection and job count on every invocation. Failed or changed stages produce a new artifact directory.

The CPU reference stage generates one serialized initial checkpoint and fingerprints. CUDA parity loads that checkpoint and compares forward logits, gradients, and optimizer updates. Resume runs the ten-step versus five-plus-five comparison. Portability loads and resumes checkpoints in both backend directions and hashes original checkpoint contents. Unicode compares greedy IDs and continuation bytes, and early stopping checks patience across resume. Benchmarks use warm-ups and repeated B1, B2 and B4 measurements. Resource files distinguish sampled GPU memory from process RSS and preserve unavailable values.

Inspect the stage JSON records and the aggregate status. Preserve the evidence directory and its manifest in persistent storage before ending the session. Add a documentation-only results commit to the development branch after checking the staged diff. Keep logs, checkpoints, optimizer records and credentials out of Git.

```bash
python3 scripts/validation/generate_manifest.py verify --root "$MJ_EVIDENCE_DIR"
git status -sb
git diff --cached --check
# Stage only the Part 12C.2 results document after recording the actual outcomes.
git push origin development/pre-training
git ls-remote --heads origin development/pre-training
```
