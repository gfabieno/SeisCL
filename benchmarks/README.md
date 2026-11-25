# SeisCL benchmark

Compares SeisCL with other GPU seismic modelling codes on the same problems, and keeps the results of every
version. It answers two questions:

1. **Is it right?** Forward seismograms and gradients against analytical solutions and between codes.
2. **How fast, how much memory?** Forward and gradient time and GPU memory, on each machine, and a
   **leaderboard** per standard problem.

The benchmark runs **on demand** (for example after a new build, or while working on performance), not in the
test suite. Only software that runs on a GPU is benchmarked. Other software is never part of this repository:
`codes/<software>.py` only calls an install that the machine file points to.

## Leaderboard

One board per standard problem and task (forward, gradient), per GPU model:

| Board | Problem (total cells, PML included; steps) |
|---|---|
| acoustic-2d, elastic-2d, viscoelastic-2d | 1000² × 2000 |
| acoustic-3d, elastic-3d, viscoelastic-3d | 192³ × 1000 |

Homogeneous medium, 10 Hz Ricker at the centre (pressure source in acoustic, vertical force otherwise), 64
receivers on a line 10 cells above it, 20-cell PML on every side, FD order 4, dh = 10 m, dt = 1 ms. Every number is
in `parameters.py`.

Entries are named `Software-Version`; SeisCL has one entry per precision mode (`SeisCL-FP16_0-<hash>`,
`SeisCL-FP16_1-<hash>`, `SeisCL-FP16_2-<hash>`). An entry is ranked only if it passes the accuracy check of its
board; one that fails is listed below the ranking with its error.

## Files

| File | What it does |
|---|---|
| `parameters.py` | every number: problems, sizes, media, thresholds |
| `cases.py` | the list of cases of each part (capabilities, pilot, boards) |
| `codes/seiscl.py`, `codes/deepwave.py` | one adapter per software: `version()`, `entry()`, `build(case) -> call` |
| `run_case.py` | runs one case in a fresh process, prints one `RESULT {json}` line |
| `run_benchmark.py` | runs one part on this machine, each case with its software's environment |
| `capability_matrix.py` | the capability matrix (what each software can run) from the latest capabilities run |
| `machines/example.toml` | template of the machine file (paths of each software); `machines/<host>.toml` is local |
| `results/<machine>/` | raw results (`<part>-<date>.jsonl`), their logs, `capabilities.md` |

## Running it

```
cp machines/example.toml machines/$(hostname -s).toml     # then fill in the paths
python run_benchmark.py capabilities --list                # the cases, without running them
python run_benchmark.py capabilities                       # on a GPU node
python capability_matrix.py
python run_benchmark.py boards                             # the leaderboard
```

Each case runs in a fresh process, so "first call" is a cold start (CUDA context, kernel compilation). The
steady time is the median of 3 more calls. A case that fails is recorded with its status (`error`, `crash`,
`timeout`, `not finite`, `not supported`) and its message; nothing is dropped.

## Adding a software

Write `codes/<name>.py` with `version()`, `entry(case, version)` and `build(case, device)`, where `call = build(...)`
runs the case once (forward, and the backward pass for a gradient) and returns the recorded data. Raise
`common.NotSupported` for a feature the software does not have. Use the conventions in the `parameters.py`
docstring (total grid, cell indices, loss). Add the software to `cases.SOFTWARE` and to the machine file.
