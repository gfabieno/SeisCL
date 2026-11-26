# Leaderboard, cgm-geo2 (NVIDIA RTX A6000)

**Provisional: the accuracy gate is not computed yet** (benchmark phase 2); entries are ranked by time only.

Steady: median of the calls after the first; first: first call in a fresh process (CUDA context, compilation); memory: peak GPU memory of the process (SeisCL keeps its gradient checkpoint in host RAM, deepwave on the GPU; host memory is not counted); throughput: cells x steps / steady time (total grid, absorbing layers included).

## acoustic-2d, forward (1000^2 cells x 2000 steps)

| rank | entry | steady (s) | first (s) | memory (GiB) | Gcell-steps/s | date |
|---|---|---|---|---|---|---|
| 1 | deepwave-0.1.0 | 0.180 | 3.85 | 0.06 | 11.11 | 2026-11-25 |
| — | SeisCL-FP16_0-a6e8e94 | known fault: SeisCL 2-D acoustic (ND = 22) forward faults on CUDA (update_v out of bounds, a6e8e94) | | | | 2026-11-25 |
| — | SeisCL-FP16_1-a6e8e94 | error: Error: Only FP16=0 is supported for ND=22 | | | | 2026-11-25 |
| — | SeisCL-FP16_2-a6e8e94 | error: Error: Only FP16=0 is supported for ND=22 | | | | 2026-11-25 |
| — | SeisCL-FP16_0-bc25cfc | known fault: SeisCL 2-D acoustic (ND = 22) forward faults on CUDA (update_v out of bounds, a6e8e94) | | | | 2026-11-25 |
| — | SeisCL-FP16_1-bc25cfc | error: Error: Only FP16=0 is supported for ND=22 | | | | 2026-11-25 |
| — | SeisCL-FP16_2-bc25cfc | error: Error: Only FP16=0 is supported for ND=22 | | | | 2026-11-25 |

## acoustic-2d, gradient (1000^2 cells x 2000 steps)

| rank | entry | steady (s) | first (s) | memory (GiB) | Gcell-steps/s | date |
|---|---|---|---|---|---|---|
| 1 | deepwave-0.1.0 | 0.634 | 1.53 | 45.15 | 3.16 | 2026-11-25 |
| 2 | deepwave-ckpt16-0.1.0 | 1.179 | 1.95 | 4.69 | 1.70 | 2026-11-25 |
| — | SeisCL-FP16_0-a6e8e94 | error: Error: gradient computation is not implemented for ND=22 (acoustic): no adjoint or savebnd kernel is assigned | | | | 2026-11-25 |
| — | SeisCL-FP16_1-a6e8e94 | error: Error: Only FP16=0 is supported for ND=22 | | | | 2026-11-25 |
| — | SeisCL-FP16_2-a6e8e94 | error: Error: Only FP16=0 is supported for ND=22 | | | | 2026-11-25 |
| — | SeisCL-FP16_0-bc25cfc | error: Error: gradient computation is not implemented for ND=22 (acoustic): no adjoint or savebnd kernel is assigned | | | | 2026-11-25 |
| — | SeisCL-FP16_1-bc25cfc | error: Error: Only FP16=0 is supported for ND=22 | | | | 2026-11-25 |
| — | SeisCL-FP16_2-bc25cfc | error: Error: Only FP16=0 is supported for ND=22 | | | | 2026-11-25 |

## acoustic-3d, forward (192^3 cells x 1000 steps)

| rank | entry | steady (s) | first (s) | memory (GiB) | Gcell-steps/s | date |
|---|---|---|---|---|---|---|
| 1 | deepwave-0.1.0 | 0.915 | 1.78 | 0.53 | 7.73 | 2026-11-25 |
| — | SeisCL-FP16_0-a6e8e94 | not supported: SeisCL acoustic modelling is 2-D only (ND = 22) | | | | 2026-11-25 |
| — | SeisCL-FP16_1-a6e8e94 | not supported: SeisCL acoustic modelling is 2-D only (ND = 22) | | | | 2026-11-25 |
| — | SeisCL-FP16_2-a6e8e94 | not supported: SeisCL acoustic modelling is 2-D only (ND = 22) | | | | 2026-11-25 |
| — | SeisCL-FP16_0-bc25cfc | not supported: SeisCL acoustic modelling is 2-D only (ND = 22) | | | | 2026-11-25 |
| — | SeisCL-FP16_1-bc25cfc | not supported: SeisCL acoustic modelling is 2-D only (ND = 22) | | | | 2026-11-25 |
| — | SeisCL-FP16_2-bc25cfc | not supported: SeisCL acoustic modelling is 2-D only (ND = 22) | | | | 2026-11-25 |

## acoustic-3d, gradient (192^3 cells x 1000 steps)

| rank | entry | steady (s) | first (s) | memory (GiB) | Gcell-steps/s | date |
|---|---|---|---|---|---|---|
| 1 | deepwave-ckpt16-0.1.0 | 4.816 | 5.74 | 25.83 | 1.47 | 2026-11-25 |
| — | SeisCL-FP16_0-a6e8e94 | not supported: SeisCL acoustic modelling is 2-D only (ND = 22) | | | | 2026-11-25 |
| — | SeisCL-FP16_1-a6e8e94 | not supported: SeisCL acoustic modelling is 2-D only (ND = 22) | | | | 2026-11-25 |
| — | SeisCL-FP16_2-a6e8e94 | not supported: SeisCL acoustic modelling is 2-D only (ND = 22) | | | | 2026-11-25 |
| — | deepwave-0.1.0 | error: OutOfMemoryError: acoustic propagation ran out of GPU memory for this configuration: padded model shape (195,  | | | | 2026-11-25 |
| — | SeisCL-FP16_0-bc25cfc | not supported: SeisCL acoustic modelling is 2-D only (ND = 22) | | | | 2026-11-25 |
| — | SeisCL-FP16_1-bc25cfc | not supported: SeisCL acoustic modelling is 2-D only (ND = 22) | | | | 2026-11-25 |
| — | SeisCL-FP16_2-bc25cfc | not supported: SeisCL acoustic modelling is 2-D only (ND = 22) | | | | 2026-11-25 |

## elastic-2d, forward (1000^2 cells x 2000 steps)

| rank | entry | steady (s) | first (s) | memory (GiB) | Gcell-steps/s | date |
|---|---|---|---|---|---|---|
| 1 | SeisCL-FP16_2-bc25cfc | 0.212 | 0.25 | 0.04 | 9.43 | 2026-11-25 |
| 2 | SeisCL-FP16_0-a6e8e94 | 0.291 | 0.34 | 0.06 | 6.87 | 2026-11-25 |
| 3 | SeisCL-FP16_0-bc25cfc | 0.293 | 0.32 | 0.06 | 6.81 | 2026-11-25 |
| 4 | SeisCL-FP16_1-bc25cfc | 0.297 | 1.09 | 0.06 | 6.72 | 2026-11-25 |
| 5 | deepwave-0.1.0 | 0.298 | 1.46 | 0.12 | 6.72 | 2026-11-25 |
| 6 | SeisCL-FP16_2-a6e8e94 | 0.453 | 2.69 | 0.04 | 4.42 | 2026-11-25 |
| 7 | SeisCL-FP16_1-a6e8e94 | 0.535 | 2.64 | 0.06 | 3.74 | 2026-11-25 |

## elastic-2d, gradient (1000^2 cells x 2000 steps)

| rank | entry | steady (s) | first (s) | memory (GiB) | Gcell-steps/s | date |
|---|---|---|---|---|---|---|
| 1 | SeisCL-FP16_2-bc25cfc | 0.828 | 3.89 | 0.11 | 2.42 | 2026-11-25 |
| 2 | SeisCL-FP16_0-bc25cfc | 1.063 | 3.91 | 0.16 | 1.88 | 2026-11-25 |
| 3 | SeisCL-FP16_1-bc25cfc | 1.116 | 4.32 | 0.16 | 1.79 | 2026-11-25 |
| 4 | SeisCL-FP16_0-a6e8e94 | 1.141 | 1.53 | 0.16 | 1.75 | 2026-11-25 |
| 5 | SeisCL-FP16_2-a6e8e94 | 1.576 | 6.53 | 0.11 | 1.27 | 2026-11-25 |
| 6 | deepwave-ckpt16-0.1.0 | 1.751 | 2.71 | 7.88 | 1.14 | 2026-11-25 |
| 7 | SeisCL-FP16_1-a6e8e94 | 1.859 | 6.80 | 0.16 | 1.08 | 2026-11-25 |
| — | deepwave-0.1.0 | error: OutOfMemoryError: elastic propagation ran out of GPU memory for this configuration: padded model shape (1003,  | | | | 2026-11-25 |

## elastic-3d, forward (192^3 cells x 1000 steps)

| rank | entry | steady (s) | first (s) | memory (GiB) | Gcell-steps/s | date |
|---|---|---|---|---|---|---|
| 1 | SeisCL-FP16_2-bc25cfc | 1.872 | 2.88 | 0.45 | 3.78 | 2026-11-25 |
| 2 | SeisCL-FP16_0-bc25cfc | 2.353 | 3.18 | 0.70 | 3.01 | 2026-11-25 |
| 3 | SeisCL-FP16_0-a6e8e94 | 2.436 | 5.43 | 0.70 | 2.91 | 2026-11-25 |
| 4 | deepwave-0.1.0 | 2.681 | 3.53 | 1.27 | 2.64 | 2026-11-25 |
| 5 | SeisCL-FP16_1-bc25cfc | 2.748 | 3.73 | 0.70 | 2.58 | 2026-11-25 |
| 6 | SeisCL-FP16_2-a6e8e94 | 3.596 | 6.88 | 0.45 | 1.97 | 2026-11-25 |
| 7 | SeisCL-FP16_1-a6e8e94 | 4.368 | 7.52 | 0.70 | 1.62 | 2026-11-25 |

## elastic-3d, gradient (192^3 cells x 1000 steps)

| rank | entry | steady (s) | first (s) | memory (GiB) | Gcell-steps/s | date |
|---|---|---|---|---|---|---|
| 1 | SeisCL-FP16_2-bc25cfc | 7.971 | 14.78 | 1.42 | 0.89 | 2026-11-25 |
| 2 | SeisCL-FP16_0-bc25cfc | 9.125 | 19.78 | 2.17 | 0.78 | 2026-11-25 |
| 3 | SeisCL-FP16_0-a6e8e94 | 10.351 | 16.76 | 2.17 | 0.68 | 2026-11-25 |
| 4 | SeisCL-FP16_1-bc25cfc | 11.807 | 22.00 | 2.07 | 0.60 | 2026-11-25 |
| 5 | SeisCL-FP16_2-a6e8e94 | 14.298 | 23.86 | 1.42 | 0.50 | 2026-11-25 |
| 6 | SeisCL-FP16_1-a6e8e94 | 18.096 | 30.65 | 2.07 | 0.39 | 2026-11-25 |
| — | deepwave-0.1.0 | error: OutOfMemoryError: elastic propagation ran out of GPU memory for this configuration: padded model shape (195, 1 | | | | 2026-11-25 |
| — | deepwave-ckpt16-0.1.0 | error: OutOfMemoryError: elastic propagation ran out of GPU memory for this configuration: padded model shape (195, 1 | | | | 2026-11-25 |

## viscoelastic-2d, forward (1000^2 cells x 2000 steps)

| rank | entry | steady (s) | first (s) | memory (GiB) | Gcell-steps/s | date |
|---|---|---|---|---|---|---|
| 1 | SeisCL-FP16_2-bc25cfc | 0.397 | 1.21 | 0.07 | 5.03 | 2026-11-25 |
| 2 | SeisCL-FP16_0-bc25cfc | 0.582 | 1.29 | 0.11 | 3.43 | 2026-11-25 |
| 3 | SeisCL-FP16_0-a6e8e94 | 0.586 | 2.55 | 0.11 | 3.42 | 2026-11-25 |
| 4 | SeisCL-FP16_1-bc25cfc | 0.595 | 1.40 | 0.11 | 3.36 | 2026-11-25 |
| 5 | SeisCL-FP16_2-a6e8e94 | 0.654 | 2.84 | 0.07 | 3.06 | 2026-11-25 |
| 6 | SeisCL-FP16_1-a6e8e94 | 0.850 | 3.05 | 0.11 | 2.35 | 2026-11-25 |
| — | deepwave-0.1.0 | not supported: deepwave has no viscoelastic propagator (viscoacoustic only) | | | | 2026-11-25 |

## viscoelastic-2d, gradient (1000^2 cells x 2000 steps)

| rank | entry | steady (s) | first (s) | memory (GiB) | Gcell-steps/s | date |
|---|---|---|---|---|---|---|
| 1 | SeisCL-FP16_2-bpt2-bc25cfc | 14.757 | 18.14 | 2.29 | 0.14 | 2026-11-25 |
| 2 | SeisCL-FP16_1-bpt2-bc25cfc | 15.548 | 19.24 | 2.36 | 0.13 | 2026-11-25 |
| 3 | SeisCL-FP16_0-bpt2-bc25cfc | 15.568 | 18.31 | 2.36 | 0.13 | 2026-11-25 |
| 4 | SeisCL-FP16_2-bpt2-a6e8e94 | 15.629 | 21.29 | 2.29 | 0.13 | 2026-11-25 |
| 5 | SeisCL-FP16_0-bpt2-a6e8e94 | 15.658 | 20.48 | 2.36 | 0.13 | 2026-11-25 |
| 6 | SeisCL-FP16_1-bpt2-a6e8e94 | 16.308 | 21.91 | 2.36 | 0.12 | 2026-11-25 |
| — | deepwave-0.1.0 | not supported: deepwave has no viscoelastic propagator (viscoacoustic only) | | | | 2026-11-25 |
| — | deepwave-ckpt16-0.1.0 | not supported: deepwave has no viscoelastic propagator (viscoacoustic only) | | | | 2026-11-25 |

## viscoelastic-3d, forward (192^3 cells x 1000 steps)

| rank | entry | steady (s) | first (s) | memory (GiB) | Gcell-steps/s | date |
|---|---|---|---|---|---|---|
| 1 | SeisCL-FP16_0-bc25cfc | 4.778 | 5.71 | 1.41 | 1.48 | 2026-11-25 |
| 2 | SeisCL-FP16_0-a6e8e94 | 4.849 | 7.94 | 1.41 | 1.46 | 2026-11-25 |
| 3 | SeisCL-FP16_2-bc25cfc | 4.857 | 5.82 | 0.83 | 1.46 | 2026-11-25 |
| 4 | SeisCL-FP16_2-a6e8e94 | 6.494 | 9.83 | 0.83 | 1.09 | 2026-11-25 |
| 5 | SeisCL-FP16_1-bc25cfc | 7.711 | 8.57 | 1.41 | 0.92 | 2026-11-25 |
| 6 | SeisCL-FP16_1-a6e8e94 | 9.166 | 12.55 | 1.41 | 0.77 | 2026-11-25 |
| — | deepwave-0.1.0 | not supported: deepwave has no viscoelastic propagator (viscoacoustic only) | | | | 2026-11-25 |

## viscoelastic-3d, gradient (192^3 cells x 1000 steps)

| rank | entry | steady (s) | first (s) | memory (GiB) | Gcell-steps/s | date |
|---|---|---|---|---|---|---|
| 1 | SeisCL-FP16_2-bpt2-bc25cfc | 112.891 | 130.20 | 32.22 | 0.06 | 2026-11-25 |
| 2 | SeisCL-FP16_0-bpt2-bc25cfc | 115.988 | 133.51 | 33.17 | 0.06 | 2026-11-25 |
| 3 | SeisCL-FP16_0-bpt2-a6e8e94 | 118.059 | 139.58 | 33.17 | 0.06 | 2026-11-25 |
| 4 | SeisCL-FP16_2-bpt2-a6e8e94 | 119.964 | 140.43 | 32.22 | 0.06 | 2026-11-25 |
| 5 | SeisCL-FP16_1-bpt2-bc25cfc | 122.749 | 140.24 | 33.17 | 0.06 | 2026-11-25 |
| 6 | SeisCL-FP16_1-bpt2-a6e8e94 | 129.042 | 151.41 | 33.17 | 0.05 | 2026-11-25 |
| — | deepwave-0.1.0 | not supported: deepwave has no viscoelastic propagator (viscoacoustic only) | | | | 2026-11-25 |
| — | deepwave-ckpt16-0.1.0 | not supported: deepwave has no viscoelastic propagator (viscoacoustic only) | | | | 2026-11-25 |

