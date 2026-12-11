# Part 12B historical Colab validation

Reconstructed from the supplied session summary. The original Part 12A report is retained at commit `208d2febe78e94dfab799213aa67393d77c964b9`. No Part 12B raw log or transferred evidence bundle was identified during the VPS audit. The following observations belong to the earlier Colab session.

- Isolated CPU and CUDA build trees. CPU regression reported 39 suites and 249 passing tests. CUDA CLI compilation succeeded.
- Read-only CUDA evaluation preserved checkpoint hashes on the tested fixture. The CLI rejected an invalid tokenizer checksum.
- Tamil, English and mixed tokenizer round trips passed. Generated output bytes matched across CPU and CUDA for the tested prompts.
- Both cross-backend checkpoint loads and both one-step resume directions completed. The reported aggregate loss difference was approximately 1.79e-7.

| Preliminary workload | Wall seconds | Maximum RSS (KiB) |
| --- | ---: | ---: |
| CPU evaluation | 0.75 | 15360 |
| CUDA evaluation | 21.01 | 251852 |
| CPU training, five steps | 2.33 | 24460 |
| CUDA training, five steps | 19.13 | 259016 |

Reported five-step training rates were 76.62 CPU and 8.64 CUDA tokens/s. Whole-device samples peaked at 227 MiB VRAM, 19% utilization, 43 °C and 28.62 W. Warm-up, kernel compilation and the short workload limit performance interpretation. These observations provide no steady-state speedup or production memory estimate.
