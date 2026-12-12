# Part 12C.2 CUDA numerical parity diagnostic

**Status: FAIL (diagnosed). Part 12C.2 is not complete.**
**Root cause: ordinary FP32 CPU-vs-CUDA gradient differences amplified by
first-step Adam near zero — a comparison-conditioning issue, not a CUDA
correctness or Adam-implementation defect.**
**No production repair has been implemented. The CPU backend remains the
default.**

- Source revision: `57d1f545056644f3c58a62b217fc3d15ec630b81`
- CPU reference device: `Cpu Device<Autodiff { device: Flex(Cpu), checkpointing: Disabled }>`
- CUDA candidate device: `Cuda(0) Device<Autodiff { device: Cube(Cuda(Cuda(0))), checkpointing: Disabled }>`
- Burn `0.22.1`, Rust/Cargo `1.99.0`, NVIDIA Tesla T4 (`sm_75`), declared precision `f32`
- Learning rate `0.003`, `beta1=0.9`, `beta2=0.999`, `epsilon=1e-5`, per-tensor gradient clip norm `1.0`
- Model: `d_model=128`, `n_layers=2`, `n_heads=4`, `d_ff=256`, `dropout=0`, `vocab=443`, batch `2`, sequence `16`
- Fixture fingerprint: `f46282b9825e65b6427585aec4e668fa3dfa2b95a7f3f5440df4835398fe4c9d`
- Checkpoint step `0`, optimizer global step `1` (first Adam step, bias-corrected)

This report is backed by an immutable evidence snapshot and a separate
diagnostic bundle. It intentionally contains no code change to production
training math, tolerances, assertions, tensor lists, tokenizer or checkpoint
formats.

---

## 1. Executive summary

The parity harness compared **312 tensors / 2,309,930 scalar elements** with
`atol=1e-5` and `rtol=1e-4`. It reported **275 passed, 37 failed**, with
**3,135 out-of-tolerance elements** and **zero NaN/infinity**:

| Operation | Failed comparisons | Out-of-tolerance elements |
| --- | ---: | ---: |
| `update` | 21 | 890 |
| `updated` | 15 | 656 |
| `post_update` (`logits`) | 1 | 1,589 |
| **Total** | **37** | **3,135** |

Everything upstream of the optimizer passes:

- `forward.logits`: 5/5 comparisons pass, max abs `1.19e-6`
- `held_out.logits`: 5/5 pass, max abs `1.07e-6`
- all **37 gradient tensors**: pass, max abs `5.30e-6`
- `initial` weights: **bit-identical** (max abs `0`)
- optimizer moments after the step: 148/148 pass, max abs `5.30e-7`
- token IDs, valid-target tokens, optimizer `time` counters, parameter ranks
  and all metadata: **exactly equal**

The failure is fully reproduced from the stored data: applying the same Adam
formula to each backend's **own stored gradient** predicts exactly **890**
out-of-tolerance updates — the observed count — and the failure chain
`update → updated → post_update` accounts for every one of the 3,135
elements. Replaying the real Burn 0.22.1 Adam on **identical gradients**
gives **bitwise-identical** CPU and CUDA updates. The cause is therefore the
input gradient difference interacting with the first-step Adam conditioning,
not an optimizer or CUDA-kernel divergence.

---

## 2. Evidence preservation and integrity

The original run directory was never modified. Before any analysis it was
copied in full:

| Item | Value |
| --- | --- |
| Evidence root | `/content/part12c2-evidence` |
| Verified backup | `/content/part12c2-evidence-backup-20261212-072333` |
| Files covered by manifest | 51 |
| Original manifest | `original-sha256-20261212-072333.txt` |
| Backup manifest | `backup-sha256-20261212-072333.txt` |
| Manifest comparison | identical |
| `sha256sum -c` on originals | 51/51 OK |

Authoritative inputs and their checksums:

| File | SHA-256 |
| --- | --- |
| `cuda-parity-an0wmdcp/parity.json` | `1032a9065901c1d541552751b6b6e60a3b93636d75055725aa0e7dbd60143edc` |
| `cpu-reference-l_br42qr/reference.json` | `3a8e9620c20627ec1b0f80f6fa46b1219b0542f4f8b011fd2c8eb1ade3ce31cb` |
| `cuda-parity-an0wmdcp/candidate.json` | `b2dd23feb0bd1c881246ffa9c75dd2208cdb5333d9295e8bca4c6a227ee88946` |

All diagnostics were written to `/content/part12c2-diagnostics/`; see its
`README.md` for the artifact index and reproduction commands, and
`SHA256SUMS` for checksums of the diagnostic bundle.

---

## 3. Complete parity result

### 3.1 Totals and tolerance

- Comparison rule: `|candidate - reference| > atol + rtol·|reference|`
- `atol = 1e-5`, `rtol = 1e-4`
- Exact-equality rule (`atol = rtol = 0`) for names ending in `greedy_ids`,
  `valid_target_tokens`, `.time`, `.__rank`
- Total comparisons **312**; passed **275**; failed **37**
- Total scalar elements **2,309,930**
- Out-of-tolerance elements **3,135**
- NaN: reference `0`, candidate `0`
- Infinity: reference `0`, candidate `0`

### 3.2 Category summary

| Category | Comparisons | Passed | Failed | Elements | Outside | Max abs | Max RMS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `forward_logits` | 5 | 5 | 0 | 14,180 | 0 | 1.19209e-06 | 1.64321e-07 |
| `gradients` | 37 | 37 | 0 | 379,067 | 0 | 5.30481e-06 | 6.68008e-07 |
| `held_out_logits` | 5 | 5 | 0 | 7,092 | 0 | 1.07288e-06 | 1.62701e-07 |
| `initial_weights` | 37 | 37 | 0 | 379,067 | 0 | 0 | 0 |
| `parameter_updates` | 37 | 16 | 21 | 379,067 | 890 | 4.37953e-04 | 1.04225e-05 |
| `post_update_logits` | 6 | 5 | 1 | 14,182 | 1,589 | 1.14441e-04 | 1.14441e-04 |
| `updated_optimizer_moments` | 148 | 148 | 0 | 758,208 | 0 | 5.30446e-07 | 6.68013e-08 |
| `updated_weights` | 37 | 22 | 15 | 379,067 | 656 | 4.37953e-04 | 1.04225e-05 |

Every failure is in the optimizer outputs (`update`, `updated`) or in logits
computed from the updated parameters (`post_update`). No forward pass,
gradient or initial-weight comparison fails.

### 3.3 Failed tensor inventory

`updated.*` tensors are the same parameters as `update.*`; their outside
counts are smaller because `updated = initial + update` adds the (large,
bit-identical) initial value to the tolerance base.

| Operation | Tensor | Outside | Max abs | RMS |
| --- | --- | ---: | ---: | ---: |
| `post_update` | `post_update.logits` | 1,589 | 1.03444e-04 | 2.11737e-05 |
| `update` | `blocks.1.feed_forward.feed_forward.linear_inner.weight` | 330 | 4.37953e-04 | 6.54650e-06 |
| `update` | `blocks.0.feed_forward.feed_forward.linear_inner.weight` | 304 | 2.73481e-04 | 5.56677e-06 |
| `update` | `blocks.0.feed_forward.feed_forward.linear_outer.weight` | 53 | 7.65100e-05 | 1.08889e-06 |
| `update` | `blocks.0.attention.attention.value.weight` | 47 | 1.04666e-04 | 2.04011e-06 |
| `update` | `blocks.0.attention.attention.output.weight` | 40 | 1.35044e-04 | 1.79962e-06 |
| `update` | `blocks.1.attention.attention.value.weight` | 28 | 1.00709e-04 | 1.42293e-06 |
| `update` | `blocks.1.attention.attention.output.weight` | 22 | 1.19265e-04 | 1.48463e-06 |
| `update` | `blocks.0.attention.attention.key.weight` | 20 | 2.29105e-05 | 7.36971e-07 |
| `update` | `blocks.0.attention.attention.query.weight` | 19 | 1.89925e-05 | 7.30627e-07 |
| `update` | `embedding.embedding.weight` | 7 | 3.96967e-05 | 2.62382e-07 |
| `update` | `blocks.1.attention.attention.key.weight` | 5 | 1.23829e-05 | 4.28519e-07 |
| `update` | `blocks.1.attention.attention.query.weight` | 4 | 2.23331e-05 | 4.69144e-07 |
| `update` | `blocks.1.feed_forward.feed_forward.linear_inner.bias` | 2 | 2.47434e-05 | 1.74207e-06 |
| `update` | `blocks.0.norm_2.norm.beta` | 2 | 1.14206e-04 | 1.04225e-05 |
| `update` | `blocks.0.feed_forward.feed_forward.linear_inner.bias` | 1 | 5.18113e-05 | 3.26122e-06 |
| `update` | `blocks.0.feed_forward.feed_forward.linear_outer.bias` | 1 | 1.22655e-05 | 1.08420e-06 |
| `update` | `blocks.0.norm_1.norm.gamma` | 1 | 1.90735e-05 | 1.68830e-06 |
| `update` | `blocks.0.norm_2.norm.gamma` | 1 | 2.25306e-05 | 2.20879e-06 |
| `update` | `blocks.1.norm_1.norm.beta` | 1 | 3.02977e-05 | 2.67814e-06 |
| `update` | `blocks.1.norm_2.norm.beta` | 1 | 2.95317e-05 | 2.91049e-06 |
| `update` | `blocks.1.norm_2.norm.gamma` | 1 | 6.03199e-05 | 5.34523e-06 |
| `updated` | `blocks.1.feed_forward.feed_forward.linear_inner.weight` | 263 | 4.37953e-04 | 6.54650e-06 |
| `updated` | `blocks.0.feed_forward.feed_forward.linear_inner.weight` | 243 | 2.73481e-04 | 5.56677e-06 |
| `updated` | `blocks.0.attention.attention.value.weight` | 33 | 1.04666e-04 | 2.04011e-06 |
| `updated` | `blocks.0.feed_forward.feed_forward.linear_outer.weight` | 31 | 7.65100e-05 | 1.08889e-06 |
| `updated` | `blocks.0.attention.attention.output.weight` | 25 | 1.35044e-04 | 1.79962e-06 |
| `updated` | `blocks.1.attention.attention.value.weight` | 22 | 1.00709e-04 | 1.42293e-06 |
| `updated` | `blocks.1.attention.attention.output.weight` | 14 | 1.19265e-04 | 1.48463e-06 |
| `updated` | `blocks.0.attention.attention.key.weight` | 10 | 2.29105e-05 | 7.36971e-07 |
| `updated` | `blocks.0.attention.attention.query.weight` | 8 | 1.89925e-05 | 7.30627e-07 |
| `updated` | `blocks.0.norm_2.norm.beta` | 2 | 1.14206e-04 | 1.04225e-05 |
| `updated` | `blocks.1.feed_forward.feed_forward.linear_inner.bias` | 1 | 2.47434e-05 | 1.74207e-06 |
| `updated` | `blocks.0.feed_forward.feed_forward.linear_inner.bias` | 1 | 5.18113e-05 | 3.26122e-06 |
| `updated` | `blocks.1.norm_1.norm.beta` | 1 | 3.02977e-05 | 2.67814e-06 |
| `updated` | `blocks.1.norm_2.norm.beta` | 1 | 2.95317e-05 | 2.91049e-06 |
| `updated` | `blocks.1.attention.attention.query.weight` | 1 | 2.23331e-05 | 4.69144e-07 |

---

## 4. Root cause

### 4.1 The upstream gradients differ only at the FP32 reduction level

All 37 gradient tensors pass at `atol=1e-5`:

- max absolute gradient difference: `5.304813385009766e-06`
- max RMS: `6.680084906623838e-07`
- no gradient comparison fails; no NaN/inf

These are ordinary FP32 differences between the CPU (Flex) and CUDA (Cube)
backends: different reduction order, FMA contraction and transcendental
lowering. They are not a logic error.

The distribution matters. On the 379,067 gradient elements:

- 56,937 elements have `|g| < epsilon`
- 54,873 have `|g| < 0.1·epsilon`
- 54,672 have `|g| < 0.01·epsilon`
- 128 elements change sign between backends

All 128 sign flips have `|g| ≤ 1.3900641e-06`, i.e. below `epsilon = 1e-5`.
The gradient difference is concentrated exactly where first-step Adam is
most sensitive.

### 4.2 First-step Adam amplifies near-zero gradient differences

With `checkpoint_step = 0` and `global_step = 1`, bias correction makes the
first-moment and second-moment estimates equal to the gradient and its
square, so for each element:

```
u = -lr · m̂ / (√v̂ + eps)
  = -lr · g / (|g| + eps)
```

The local sensitivity is:

```
du/dg = -lr · eps / (|g| + eps)²
```

At `g = 0` this is `lr/eps = 0.003 / 1e-5 = 300`. A gradient difference of
`5e-7` can therefore produce an update difference of up to `1.5e-4`; a
`1e-6` difference can produce `3e-4`. Away from zero the sensitivity falls
rapidly (`75` at `|g|=eps`, `0.029` at `|g|=1e-3`, `3e-4` at `|g|=1e-2`).

This is mathematically correct Adam behaviour, not a bug. The parity harness
applies a *fixed* `atol=1e-5`/`rtol=1e-4` to `update` and `updated`, which
does not account for this intrinsic conditioning.

### 4.3 Worst-case witness

The largest failure is in
`blocks.1.feed_forward.feed_forward.linear_inner.weight`, index `18507`
(32,768 elements in the tensor):

| Quantity | CPU | CUDA |
| --- | ---: | ---: |
| initial parameter | `0.07114085` | `0.07114085` |
| gradient | `+1.3900641e-06` | `-2.4528134e-07` |
| Adam first moment | `+1.3900645e-07` | `-2.452814e-08` |
| Adam second moment | `1.9322533e-15` | `6.016216e-17` |
| update (`updated - initial`) | `-3.6612898e-04` | `+7.18236e-05` |
| updated parameter | `0.07077472` | `0.07121267` |
| gradient norm (FP64, raw) | `0.407065938` | `0.407016983` |
| clip coefficient (FP64) | `1.0` (inactive) | `1.0` (inactive) |

The gradient sign flips because both values are near zero. The update
difference is `4.3795257806777954e-04`, while the tolerance at this element
is `atol + rtol·|u_cpu| ≈ 1.00366e-05` — about 43.6× outside. The FP64
reference for the same gradients reproduces the CPU and CUDA updates to
`3.54e-9` and `8.72e-10` respectively, so both devices compute Adam
correctly; they simply receive different gradients.

### 4.4 Causal reconstruction from the stored gradients

`gradient_sensitivity.py` reconstructs every update from each backend's own
stored gradient using the exact first-step formula and per-tensor clipping,
in FP64, and compares against the stored `update` tensors:

- elements compared: **379,067**
- observed out-of-tolerance updates: **890**
- predicted out-of-tolerance updates: **890**
- maximum prediction residual (stored diff minus predicted diff):
  **`1.403107284000775e-07`** (consistent with f32 storage quantization)

This is the decisive result: the optimizer output difference is exactly what
the gradient difference implies. There is no additional backend-specific
contribution.

### 4.5 Failing-element geometry

Using `max(|g_CPU|, |g_CUDA|)` per failing element (conservative):

| Property | Value |
| --- | ---: |
| failing update elements | 890 |
| below `epsilon` | 469 |
| below `2·epsilon` | 699 |
| below `4·epsilon` | 865 |
| below `8·epsilon` | 889 |
| at or below `8.7·epsilon` | 890 (max `8.70465e-05`) |
| median gradient magnitude | `9.18e-06` (`≈0.92·epsilon`) |
| p99 gradient magnitude | `5.2760384e-05` |
| gradient/update sign flips | 7 |

No failing element has a gradient magnitude above `8.7·epsilon`. The failure
set is precisely the near-zero-gradient regime where `du/dg` is largest.
The seven sign-flip elements are the extreme case: their gradient difference
changes the *direction* of the update while both values are tiny.

### 4.6 Burn 0.22.1 Adam and MiniJarvis integration audit

The production optimizer was audited against the actual Burn source, not
assumed defaults. `crates/mj-burn/src/lm_training.rs` builds
`AdamConfig::new()` and, when `grad_clip_norm` is set (`1.0`), applies
`GradientClippingConfig::Norm(1.0)` per tensor via
`ModuleOptimizer::step`. Burn `burn-optim-0.22.1` implements:

```
m_t = β1·m_{t-1} + (1-β1)·g
v_t = β2·v_{t-1} + (1-β2)·g²
m̂ = m_t / (1-β1^t)
v̂ = v_t / (1-β2^t)
θ_t = θ_{t-1} - lr · m̂ / (√v̂ + eps)
```

The audit recomputed the stored moments and updates in FP64:

| Check | CPU | CUDA |
| --- | ---: | ---: |
| max update residual vs formula | `1.1830671240928292e-07` | `1.1843753860507969e-07` |
| max first-moment residual | `3.23505246074135e-07` | `3.427667868288742e-09` |
| max second-moment residual | `5.614207215762131e-10` | `1.97472011039966e-10` |
| `time` values | exact | exact |
| `rank` values | exact | exact |

Norm clipping is active for exactly one tensor, `lm_head.linear.weight`
(raw norm `2.4740`, coefficient `≈0.404`); every other tensor has
coefficient `1.0`. The worst failing tensor has coefficient `1.0` on both
backends. Clipping therefore does not drive any failure.

The stored update difference matches the prediction from the gradient
difference to `1.40e-7`, again confirming the optimizer formula itself is
not the source of divergence.

### 4.7 Controlled Adam isolation (identical gradients)

A standalone Burn 0.22.1 experiment (outside the production crate) ran the
real `AdamConfig::new()` + `GradientClippingConfig::Norm(1.0)` with
`lr=0.003` on both devices:

| Scenario | Same gradient | CPU=CUDA updates | CPU vs FP64 | CUDA vs FP64 | Clip |
| --- | --- | ---: | ---: | ---: | ---: |
| `no_clip_identical` | yes | 26/26 bitwise | `2.29e-08` | `2.29e-08` | 1.0 |
| `clip_active_identical` | yes | 10/10 bitwise | `1.08e-08` | `1.08e-08` | `0.0706665` |
| `production_witness_sign_flip` | no | 0/1 | `3.54e-09` | `8.72e-10` | 1.0 |

With identical gradients, CPU and CUDA produce **bitwise-identical**
updates, including when clipping is active. Only when the injected gradients
differ does the production witness difference appear
(`4.3795257806777954e-04`), and both backends still agree with FP64 to
`~1e-9`. The experiment was rerun and produced byte-identical JSON.

### 4.8 Production-tensor Adam replay

Every production parameter tensor (379,067 elements) was replayed through
the real Burn Adam on both devices:

| Replay | Tensors bitwise equal | Differing elements | Max abs diff |
| --- | ---: | ---: | ---: |
| CPU Adam on CPU gradient vs stored CPU | 37/37 | 0 | 0 |
| CUDA Adam on CUDA gradient vs stored CUDA | 37/37 | 0 | 0 |
| CUDA Adam on CPU gradient vs stored CPU | — | 38,382 | `2.23517e-08` |
| CPU Adam on CUDA gradient vs stored CUDA | — | 38,412 | `2.23517e-08` |

The own-gradient replays are **bitwise identical** to the production
snapshots, proving the standalone harness uses the exact production
optimizer, clipping, learning rate and subtraction convention. The
cross-gradient replays differ only in `lm_head.linear.weight` and only at
`2.235e-08` — the reduction order of the per-tensor L2 norm, not the Adam
elementwise math. The other 36 tensors reproduce bitwise exactly with the
same gradient.

For the worst element, CPU Adam on the CUDA gradient returns
`7.182272458708293e-05` versus the stored CUDA update `7.18236e-05`
(difference `8.75e-10`), while the own-gradient update difference is
`4.3795e-04`. The failure is driven by the gradient input.

### 4.9 Downstream failure chain

The three failing operations are causally ordered and fully accounted for:

| Stage | Out-of-tolerance elements |
| --- | ---: |
| `update` | 890 |
| `updated` (`initial + update`) | 656 |
| `post_update.logits` | 1,589 |
| **Sum** | **3,135** |

Every `updated` count is reproduced from the corresponding `update`
difference (`all_consistent = true` for all 21 tensors): a parameter is
outside `updated` tolerance exactly when its update difference exceeds the
`updated` tolerance. The `post_update.logits` failures are the forward
consequence of feeding the slightly different updated parameters through the
model; the held-out logits (unchanged parameters) pass at `1.07e-6`.

---

## 5. Alternative causes investigated and ruled out

| Hypothesis | Finding | Verdict |
| --- | --- | --- |
| Burn Adam implementation differs between backends | Identical-gradient isolation and own-gradient replay are bitwise identical; formula residual `~1.2e-7` | Ruled out |
| Optimizer config/default mismatch | `AdamConfig::new()` + `Norm(1.0)` + `lr=0.003`, `β1=0.9`, `β2=0.999`, `eps=1e-5` confirmed in Burn source and metadata; moments/`time`/`rank` exact | Ruled out |
| TF32 matmul on CUDA | TF32 is registered only for `arch_version >= 80` (`cubecl-cuda-0.11.4/src/runtime.rs`); the T4 is `sm_75` (`7.5`), so TF32 is not enabled | Ruled out |
| Mixed precision / fp16 / bf16 | Declared and recorded precision is `f32`; no mixed-precision path in the trainer | Ruled out |
| `fast_math` compilation | `fast_math: true` is set as a CUDA backend feature flag, but the observed errors are ordinary f32 reduction/FMA-order scale; forward and all gradients pass, and there is no anomalous error signature | Not the cause |
| Softmax / LayerNorm precision | Forward and held-out logits pass at `~1.2e-6`; no NaN/inf; failures appear only after the optimizer step | Ruled out |
| Gradient clipping | Active only for `lm_head.linear.weight`; worst failing tensor has coefficient `1.0`; cross-replay clipping difference is `2.235e-8` | Ruled out |
| Subnormal / flush-to-zero | No subnormal nonzeros; minimum nonzero scalar `9.094947e-13`; gradient differences are not subnormal | Ruled out |
| Gradient explosion / instability | Max gradient difference `5.30e-6`; no NaN/inf; all gradient comparisons pass | Ruled out |
| Tolerance/rule implementation bug | Independent reproduction of all 312 comparisons matches `parity.json` with 0 mismatches; 78 exact-equality comparisons all pass | Ruled out |
| Step-counter or moment drift | Moments pass tolerance; all `time` and `rank` tensors exactly equal (`time=1`, ranks `1,2`) | Ruled out |
| Initial checkpoint differences | All 37 initial tensors bit-identical (max abs `0`); full metadata exactly equal | Ruled out |

The only remaining variable that explains the failure is the **stored
gradient input difference**, acting through the well-conditioned-to-
ill-conditioned transition of first-step Adam at `g ≈ 0`.

---

## 6. Comparison-methodology validation

### 6.1 Independent reproduction

`methodology_analysis.py` re-implemented the exact harness rule from the raw
snapshots, independently of `parity.json`:

- comparisons reconstructed: **312**
- mismatches against `parity.json`: **0**
- total out-of-tolerance elements: **3,135**
- exact-equality comparisons: **78**, all passed

So the FAIL is not an artifact of a misread report or a broken comparison
implementation. The current tolerance rule is being applied as intended.

### 6.2 Exact-equality set is preserved

The harness keeps `atol=rtol=0` for discrete/structural tensors, and those
still pass exactly:

- `post_update.greedy_ids`, `forward.valid_target_tokens`,
  `held_out.valid_target_tokens`
- every `updated_adam.*.momentum.time`
- every `updated_adam.*.__rank`
- all metadata (`input_ids`, `target_ids`, `held_out_*`, `padding_mask`,
  `checkpoint_step`, `global_step`, `precision`, fingerprints, seed,
  `source_revision`)

Any repair must keep these exact comparisons exact.

### 6.3 Tolerance sweep

| `atol` | `rtol` | Failed comparisons | Outside elements |
| ---: | ---: | ---: | ---: |
| `1e-5` | `1e-4` (current) | 37 | 3,135 |
| `1e-5` | `1e-3` | 33 | 1,186 |
| `1e-4` | `1e-4` | 13 | 105 |
| `1e-4` | `1e-3` | 10 | 80 |
| `2.5e-4` | `1e-3` | 3 | 7 |
| `5e-4` | `1e-3` | 0 | 0 |
| `1e-3` | `1e-3` | 0 | 0 |

A blanket widening to `(5e-4, 1e-3)` would pass everything, but it is not
principled: it would also mask genuine future divergences and would weaken
the gradient/forward checks. It is therefore not recommended as the primary
repair.

### 6.4 Conditioning-aware criterion

A tolerance that accounts for the known first-step Adam sensitivity:

```
|Δu| ≤ atol + rtol·|u_cpu|
       + lr·eps / (min(|g_cpu|, |g_cuda|) + eps)² · |g_cuda - g_cpu|
```

With the stored gradients, this yields **0 out-of-tolerance elements and 0
tensors outside**. In other words, every observed update difference is
within what the input gradient difference can explain. This is the
principled repair direction.

---

## 7. Repair options for VPS review (none implemented)

These are comparison-methodology options. **None has been implemented.** The
production training math, `epsilon`, learning rate, assertions, tensor
lists, tokenizer/checkpoint formats and the CPU-default policy are
unchanged.

1. **Conditioning-aware `update`/`updated` tolerance (recommended).**
   Add the Adam sensitivity term above to the tolerance for optimizer
   outputs, using each backend's stored gradient. Keep `atol=rtol=0` for
   token IDs, ranks, step counters and metadata. This is statistically
   justified, keeps the gradient/forward checks strict, and makes the
   current run pass without hiding a real divergence.

2. **Multi-step parity past the first-step singular regime.**
   Compare optimizer outputs after several steps (e.g. after a short
   warm-up), where `|g| ≫ eps` and `du/dg` is small, while keeping the
   step-1 snapshot as a separate diagnostic. This avoids the `g ≈ 0`
   amplification without changing math.

3. **Near-zero FP64 reference.**
   Evaluate the reference update for near-zero-gradient elements in FP64
   (or compare both backends against a high-precision reference). Heavier
   and slower, but removes the dependence on a heuristic tolerance.

**Not recommended:** changing `epsilon`, learning rate, training math, or
globally widening `atol`/`rtol`. These would either change training
behaviour or mask real regressions.

The exact choice is deliberately left to VPS review. This diagnostic does
not declare Part 12C.2 complete.

---

## 8. Reproduction and artifact map

All analysis code lives in `/content/part12c2-diagnostics/` and reads only
the immutable evidence. See `README.md` there for the full index and
commands. Summary of producers:

| Artifact | Producer |
| --- | --- |
| `parity-summary.{json,md}`, `parity-rows.json` | `analyze_parity.py` |
| `failed-update-elements.{json,csv}`, `failed-update-tensors.json`, `element-analysis.{md,json}` | `analyze_elements.py` |
| `adam-audit.json` | `audit_adam.py` |
| `adam-isolation-results.json`, `adam-isolation-analysis.{md,json}` | `adam-isolation/`, `analyze_isolation.py` |
| `adam-replay-results.json`, `adam-replay-analysis.md` | `adam-isolation/src/bin/replay.rs`, `analyze_replay.py` |
| `precision-analysis.{json,md}` | `precision_analysis.py` |
| `methodology-analysis.{json,md}` | `methodology_analysis.py` |
| `gradient-sensitivity.{json,md,csv}` | `gradient_sensitivity.py` |

The standalone Burn experiment is a separate crate pinned to
`burn = "=0.22.1"` with `flex`, `optim` and `cuda` features, built with
`CARGO_TARGET_DIR=/content/ai/target/validation-cuda` so no production
build artifacts or source files are touched.

---

## 9. Limitations

- The analysis uses the single stored CPU/CUDA pair at
  `checkpoint_step = 0` / `global_step = 1`. The first-step conditioning is
  the worst case; later steps are expected to be far less sensitive, but
  that is not measured here (no full training was run).
- The conditioning-aware criterion is an analytic local bound, not a
  statistical confidence interval. It uses the stored gradient difference
  and is therefore evidence-driven rather than predictive across unrelated
  runs.
- The T4 (`sm_75`) result says nothing about TF32 behaviour on `sm_80+`
  hardware; TF32 was excluded on this device, not generally.
- No permanent comparison change, training run or VPS re-validation was
  performed.

---

## 10. Final status

- The parity FAIL is **diagnosed and explained**, not repaired.
- Root cause: **FP32 backend gradient differences amplified by first-step
  Adam near zero**, interacting with a fixed, conditioning-unaware
  `update`/`updated` tolerance.
- The optimizer and Burn integration are **correct**; on identical
  gradients the two backends are **bitwise identical**.
- **Part 12C.2 is not complete.** The CPU backend remains the default.
- No production training math, config, tolerance, assertion, tensor list,
  tokenizer or checkpoint format was changed.
- Evidence and diagnostics are preserved with matching checksums for VPS
  review.
