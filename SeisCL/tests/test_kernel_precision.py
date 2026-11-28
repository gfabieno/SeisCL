"""The update kernels (update_v, update_s, update_adjv, update_adjs) must not compute in double precision.

A literal written `1.0` instead of `1.0f` makes C promote the whole expression to double. On the GPUs of the
group, double runs at 1/32 (Pascal) or 1/64 (Ampere) of the float rate, so one such literal in a per-cell
formula of an update kernel costs every time step. The 3-D update_s (memory variables) and update_adjs
(gradient coefficients) had 120-190 double instructions each until 2026-11-28.

The check compiles each case with its own kernel cache (SEISCL_CACHE_DIR), disassembles the cached update
kernels with cuobjdump and counts the double-precision instructions (DADD, DMUL, DFMA, conversions, ...).
Threshold: 0. CUDA only (OpenCL compiles the same source, so it gets the same literals).

Usage: PYTHONPATH=<repo root> python SeisCL/tests/test_kernel_precision.py
"""
import glob
import os
import re
import shutil
import subprocess
import sys

import numpy as np
import torch

FP64 = re.compile(r"\b(DADD|DMUL|DFMA|DSETP|DMNMX|MUFU\.RCP64H|MUFU\.RSQ64H|F2F\.F64\.F32|F2F\.F32\.F64"
                  r"|I2F\.F64[A-Z0-9.]*|F2I\.[A-Z0-9.]*F64)\b")


def cuobjdump():
    for c in (shutil.which("cuobjdump"), os.path.join(os.environ.get("CUDA_HOME", "/usr/local/cuda"), "bin", "cuobjdump")):
        if c and os.path.exists(c):
            return c
    return None


def run_case(workdir, nd, fp16, L, bpt):
    """One gradient call of a small model, compiled into its own kernel cache; returns the cache folder."""
    from SeisCL.torch import Config, seiscl_forward, clear_engine_cache
    cache = os.path.join(workdir, f"cache_{nd}d_fp{fp16}_L{L}_bpt{bpt}")
    shutil.rmtree(cache, ignore_errors=True)
    os.makedirs(cache)
    os.environ["SEISCL_CACHE_DIR"] = cache
    n, nt = (64, 40) if nd == 2 else (32, 30)
    cfg = Config()
    cfg.N, cfg.ND, cfg.dh, cfg.dt, cfg.NT = [n] * nd, nd, 10.0, 1e-3, nt
    cfg.FDORDER, cfg.NAB, cfg.ABS_TYPE, cfg.FREESURF = 4, 8, 1, 0
    cfg.par_type, cfg.f0, cfg.FP16, cfg.BACK_PROP_TYPE = 0, 10.0, fp16, bpt
    if L:
        cfg.L, cfg.FL = L, [5.0, 20.0][:L]
    if bpt == 2:
        cfg.gradfreqs = [10.0, 20.0]
    vals = {"M": 2500.0, "mu": 1400.0, "rho": 2000.0, "taup": 0.05, "taus": 0.05}
    names = ["M", "mu", "rho"] + (["taup", "taus"] if L else [])
    par = {k: torch.full((n ** nd,), vals[k], device="cuda", requires_grad=True) for k in names}
    c = n // 2
    src_pos = torch.tensor([[c * 10.0, c * 10.0 if nd == 3 else 0.0, c * 10.0, 0, 2]], dtype=torch.float32)
    rec = torch.zeros((1, 8))
    rec[0, 0], rec[0, 1], rec[0, 2] = (c + 4) * 10.0, (c * 10.0 if nd == 3 else 0.0), (c - 4) * 10.0
    t = np.arange(nt) * 1e-3 - 0.02
    src = torch.from_numpy(((1 - 2 * (np.pi * 10 * t) ** 2) * np.exp(-(np.pi * 10 * t) ** 2)).astype(np.float32)[None])
    clear_engine_cache()
    d = seiscl_forward(cfg, par, src, src_pos, rec, output_fields=["vz"])["vz"]
    (0.5 * (d.double() ** 2).sum()).backward()
    torch.cuda.synchronize()
    clear_engine_cache()
    return cache


def fp64_count(tool, binfile):
    sass = subprocess.run([tool, "-sass", binfile], stdout=subprocess.PIPE, universal_newlines=True).stdout
    return len(FP64.findall(sass))


def test_update_kernels_single_precision(workdir):
    tool = cuobjdump()
    if tool is None:
        print("SKIP  update kernels in single precision (cuobjdump not found)")
        return True
    ok = True
    for nd, fp16, L, bpt in [(2, 0, 0, 1), (2, 2, 0, 1), (2, 0, 2, 2), (2, 2, 2, 2),
                             (3, 0, 0, 1), (3, 2, 0, 1), (3, 0, 2, 2), (3, 2, 2, 2)]:
        cache = run_case(workdir, nd, fp16, L, bpt)
        bins = sorted(glob.glob(os.path.join(cache, "update_*.bin")))
        counts = {os.path.basename(b).split("-")[0]: fp64_count(tool, b) for b in bins}
        good = len(counts) >= 4 and all(v == 0 for v in counts.values())
        ok &= good
        print(f"{'PASS' if good else 'FAIL'}  {nd}-D FP16 {fp16} L {L} back_prop_type {bpt}: double instructions "
              f"{', '.join(f'{k} {v}' for k, v in counts.items()) or 'no update kernel found'} (threshold 0)")
    return ok


if __name__ == "__main__":
    torch.zeros(1, device="cuda")
    workdir = os.path.abspath(os.environ.get("SEISCL_TEST_WORKDIR", "kernel_precision_work"))
    os.makedirs(workdir, exist_ok=True)
    sys.exit(0 if test_update_kernels_single_precision(workdir) else 1)
