# Leaderboard, cgm-geo1 (Quadro P6000)

**Provisional: the accuracy gate is not computed yet** (benchmark phase 2); entries are ranked by time only.

Steady: median of the calls after the first; first: first call in a fresh process (CUDA context, compilation); memory: peak GPU memory of the process (SeisCL keeps its gradient checkpoint in host RAM, deepwave on the GPU; host memory is not counted); throughput: cells x steps / steady time (total grid, absorbing layers included).

## acoustic-2d, forward (1000^2 cells x 2000 steps)

| rank | entry | steady (s) | first (s) | memory (GiB) | Gcell-steps/s | date |
|---|---|---|---|---|---|---|
| — | SeisCL-FP16_0-a6e8e94 | known fault: SeisCL 2-D acoustic (ND = 22) forward faults on CUDA (update_v out of bounds, a6e8e94) | | | | 2026-11-25 |
| — | SeisCL-FP16_1-a6e8e94 | error: Error: Only FP16=0 is supported for ND=22 | | | | 2026-11-25 |
| — | SeisCL-FP16_2-a6e8e94 | error: Error: Only FP16=0 is supported for ND=22 | | | | 2026-11-25 |

## acoustic-2d, gradient (1000^2 cells x 2000 steps)

| rank | entry | steady (s) | first (s) | memory (GiB) | Gcell-steps/s | date |
|---|---|---|---|---|---|---|
| — | SeisCL-FP16_0-a6e8e94 | error: Error: gradient computation is not implemented for ND=22 (acoustic): no adjoint or savebnd kernel is assigned | | | | 2026-11-25 |
| — | SeisCL-FP16_1-a6e8e94 | error: Error: Only FP16=0 is supported for ND=22 | | | | 2026-11-25 |
| — | SeisCL-FP16_2-a6e8e94 | error: Error: Only FP16=0 is supported for ND=22 | | | | 2026-11-25 |

## acoustic-3d, forward (192^3 cells x 1000 steps)

| rank | entry | steady (s) | first (s) | memory (GiB) | Gcell-steps/s | date |
|---|---|---|---|---|---|---|
| — | SeisCL-FP16_0-a6e8e94 | not supported: SeisCL acoustic modelling is 2-D only (ND = 22) | | | | 2026-11-25 |
| — | SeisCL-FP16_1-a6e8e94 | not supported: SeisCL acoustic modelling is 2-D only (ND = 22) | | | | 2026-11-25 |
| — | SeisCL-FP16_2-a6e8e94 | not supported: SeisCL acoustic modelling is 2-D only (ND = 22) | | | | 2026-11-25 |

## acoustic-3d, gradient (192^3 cells x 1000 steps)

| rank | entry | steady (s) | first (s) | memory (GiB) | Gcell-steps/s | date |
|---|---|---|---|---|---|---|
| — | SeisCL-FP16_0-a6e8e94 | not supported: SeisCL acoustic modelling is 2-D only (ND = 22) | | | | 2026-11-25 |
| — | SeisCL-FP16_1-a6e8e94 | not supported: SeisCL acoustic modelling is 2-D only (ND = 22) | | | | 2026-11-25 |
| — | SeisCL-FP16_2-a6e8e94 | not supported: SeisCL acoustic modelling is 2-D only (ND = 22) | | | | 2026-11-25 |

## elastic-2d, forward (1000^2 cells x 2000 steps)

| rank | entry | steady (s) | first (s) | memory (GiB) | Gcell-steps/s | date |
|---|---|---|---|---|---|---|
| 1 | SeisCL-FP16_0-a6e8e94 | 0.549 | 3.34 | 0.06 | 3.64 | 2026-11-25 |
| 2 | SeisCL-FP16_2-a6e8e94 | 0.740 | 3.73 | 0.04 | 2.70 | 2026-11-25 |
| 3 | SeisCL-FP16_1-a6e8e94 | 0.869 | 3.80 | 0.06 | 2.30 | 2026-11-25 |

## elastic-2d, gradient (1000^2 cells x 2000 steps)

| rank | entry | steady (s) | first (s) | memory (GiB) | Gcell-steps/s | date |
|---|---|---|---|---|---|---|
| 1 | SeisCL-FP16_0-a6e8e94 | 2.163 | 2.43 | 0.16 | 0.92 | 2026-11-25 |
| 2 | SeisCL-FP16_2-a6e8e94 | 2.624 | 9.27 | 0.11 | 0.76 | 2026-11-25 |
| 3 | SeisCL-FP16_1-a6e8e94 | 3.044 | 9.81 | 0.16 | 0.66 | 2026-11-25 |

## elastic-3d, forward (192^3 cells x 1000 steps)

| rank | entry | steady (s) | first (s) | memory (GiB) | Gcell-steps/s | date |
|---|---|---|---|---|---|---|
| 1 | SeisCL-FP16_0-a6e8e94 | 4.973 | 9.04 | 0.70 | 1.42 | 2026-11-25 |
| 2 | SeisCL-FP16_2-a6e8e94 | 6.472 | 10.84 | 0.45 | 1.09 | 2026-11-25 |
| 3 | SeisCL-FP16_1-a6e8e94 | 7.327 | 11.67 | 0.70 | 0.97 | 2026-11-25 |

## elastic-3d, gradient (192^3 cells x 1000 steps)

| rank | entry | steady (s) | first (s) | memory (GiB) | Gcell-steps/s | date |
|---|---|---|---|---|---|---|
| 1 | SeisCL-FP16_0-a6e8e94 | 19.230 | 26.57 | 2.17 | 0.37 | 2026-11-25 |
| 2 | SeisCL-FP16_2-a6e8e94 | 23.813 | 36.11 | 1.42 | 0.30 | 2026-11-25 |
| 3 | SeisCL-FP16_1-a6e8e94 | 30.756 | 47.35 | 2.07 | 0.23 | 2026-11-25 |

## viscoelastic-2d, forward (1000^2 cells x 2000 steps)

| rank | entry | steady (s) | first (s) | memory (GiB) | Gcell-steps/s | date |
|---|---|---|---|---|---|---|
| 1 | SeisCL-FP16_2-a6e8e94 | 1.051 | 4.11 | 0.07 | 1.90 | 2026-11-25 |
| 2 | SeisCL-FP16_0-a6e8e94 | 1.082 | 3.91 | 0.11 | 1.85 | 2026-11-25 |
| 3 | SeisCL-FP16_1-a6e8e94 | 1.401 | 4.40 | 0.11 | 1.43 | 2026-11-25 |

## viscoelastic-2d, gradient (1000^2 cells x 2000 steps)

| rank | entry | steady (s) | first (s) | memory (GiB) | Gcell-steps/s | date |
|---|---|---|---|---|---|---|
| 1 | SeisCL-FP16_2-bpt2-a6e8e94 | 27.558 | 34.30 | 2.29 | 0.07 | 2026-11-25 |
| 2 | SeisCL-FP16_0-bpt2-a6e8e94 | 28.133 | 34.43 | 2.36 | 0.07 | 2026-11-25 |
| 3 | SeisCL-FP16_1-bpt2-a6e8e94 | 28.911 | 35.53 | 2.36 | 0.07 | 2026-11-25 |

## viscoelastic-3d, forward (192^3 cells x 1000 steps)

| rank | entry | steady (s) | first (s) | memory (GiB) | Gcell-steps/s | date |
|---|---|---|---|---|---|---|
| 1 | SeisCL-FP16_0-a6e8e94 | 9.076 | 13.24 | 1.41 | 0.78 | 2026-11-25 |
| 2 | SeisCL-FP16_2-a6e8e94 | 10.964 | 15.39 | 0.83 | 0.65 | 2026-11-25 |
| 3 | SeisCL-FP16_1-a6e8e94 | 15.388 | 19.77 | 1.41 | 0.46 | 2026-11-25 |

## viscoelastic-3d, gradient (192^3 cells x 1000 steps)

| rank | entry | steady (s) | first (s) | memory (GiB) | Gcell-steps/s | date |
|---|---|---|---|---|---|---|
| — | SeisCL-FP16_0-bpt2-a6e8e94 | error: Error: clbuf_create: CUDA_ERROR_OUT_OF_MEMORY | | | | 2026-11-25 |
| — | SeisCL-FP16_1-bpt2-a6e8e94 | error: Error: clbuf_create: CUDA_ERROR_OUT_OF_MEMORY | | | | 2026-11-25 |
| — | SeisCL-FP16_2-bpt2-a6e8e94 | error: Error: clbuf_create: CUDA_ERROR_OUT_OF_MEMORY | | | | 2026-11-25 |

