"""Run ONE benchmark case in this (fresh) process and print one line "RESULT {json}".

Usage: python run_case.py '<case as json>'   (run_benchmark.py calls it with the environment of the software)

Times are CUDA-synchronised wall times of each call. Call 1 includes everything (CUDA context of the software,
kernel compilation, allocations); calls 2..REPS+1 are the steady state, reported as their median.
Memory: peak device memory sampled every 2 ms, minus the value before the first call (GiB).
"""
import importlib
import json
import sys
import time

import numpy as np
import torch

import parameters as P
from common import KnownFault, MemSampler, NotSupported

case = json.loads(sys.argv[1])
res = dict(case)
dev = torch.device("cuda")
torch.zeros(1, device=dev)                       # torch's own CUDA context, outside the timings
res.update(gpu=torch.cuda.get_device_name(0), torch=torch.__version__)

status, err, times, d, setup = "ok", None, [], None, None
try:
    mod = importlib.import_module(f"codes.{case['software']}")
    res["version"] = mod.version()
    res["entry"] = mod.entry(case, res["version"])
    mem = MemSampler()
    try:
        t0 = time.perf_counter()
        call = mod.build(case, dev)
        setup = time.perf_counter() - t0
        for i in range(case.get("reps", P.REPS) + 1):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            d = call()
            torch.cuda.synchronize()
            times.append(time.perf_counter() - t0)
    finally:
        res["peak_gib"] = mem.done()
except NotSupported as e:
    status, err = "not supported", str(e)
except KnownFault as e:
    status, err = "known fault", str(e)
except Exception as e:                           # out of memory, refusal of the engine, ...: report, never hide
    status, err = "error", f"{type(e).__name__}: {str(e).strip().splitlines()[0][:300] if str(e).strip() else ''}"

if d is not None:
    dd = d.detach()
    res["out_shape"] = list(dd.shape)
    res["out_absmax"] = float(dd.abs().max())
    if status == "ok" and not bool(torch.isfinite(dd).all()):
        status = "not finite"
steady = float(np.median(times[1:])) if len(times) > 1 else None
res.update(status=status, error=err, setup_s=setup, first_s=times[0] if times else None, steady_s=steady,
           all_s=times, cell_steps_per_s=(case["n"] ** case["nd"] * case["nt"] / steady) if steady else None)
print("RESULT " + json.dumps(res), flush=True)
