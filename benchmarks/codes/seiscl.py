"""SeisCL through SeisCL.torch (CUDA). Entry names: SeisCL-FP16_<k>[-bpt2]-<version>."""
import os

import numpy as np
import torch

import parameters as P
from common import KnownFault, NotSupported, geometry, git_hash, ricker

SOURCE_TYPE = {"force_z": 2, "pressure": 3}            # column 4 of src_pos: 0 vx, 1 vy, 2 vz, 3 p, 100 explosive
FREESURF = {"none": 0, "image": 1, "vacuum": 2}
ABS_TYPE = {"cpml": 1, "cerjan": 2}


def version():
    """The machine file gives it (shared build hash); otherwise the git hash of the imported SeisCL."""
    if os.environ.get("BENCH_SOFTWARE_VERSION"):
        return os.environ["BENCH_SOFTWARE_VERSION"]
    import SeisCL
    return git_hash(os.path.dirname(os.path.dirname(SeisCL.__file__)))


def entry(case, ver):
    bpt = "-bpt2" if bpt_of(case) == 2 else ""
    return f"SeisCL-FP16_{case.get('fp16', 0)}{bpt}-{ver}"


def bpt_of(case):
    """back_prop_type of a gradient case. Viscoelastic gradients need the DFT gradient (type 1 is refused with
    L > 0). A forward case keeps the default 1: with 2, SeisCL.torch asks for gradfreqs even without a gradient."""
    if case["task"] != "gradient":
        return 1
    return case.get("bpt", 2 if case["physics"] == "viscoelastic" else 1)


def build(case, dev):
    from SeisCL.torch import Config, seiscl_forward
    phys, nd, n, nt = case["physics"], case["nd"], case["n"], case["nt"]
    if phys == "acoustic" and nd == 3:
        raise NotSupported("SeisCL acoustic modelling is 2-D only (ND = 22)")
    grad = case["task"] == "gradient"
    fs = case.get("freesurf", "none")
    order = case.get("order", P.ORDER)
    if (phys, nd) in P.SEISCL_KNOWN_FAULTS and not (phys == "acoustic" and (grad or case.get("fp16", 0))):
        raise KnownFault(P.SEISCL_KNOWN_FAULTS[(phys, nd)])   # (acoustic gradients and FP16 are refused first)

    cfg = Config()
    cfg.N = [n] * nd
    cfg.ND = 22 if phys == "acoustic" else nd
    cfg.dh, cfg.dt, cfg.NT = P.DH, P.DT, nt
    cfg.FDORDER = order
    cfg.NAB = P.NAB
    cfg.ABS_TYPE = ABS_TYPE[case.get("boundary", "cpml")]
    cfg.FPML = P.F0                       # CPML frequency: the same as deepwave's pml_freq
    cfg.FREESURF = FREESURF[fs]
    cfg.par_type = 0                      # "M", "mu" hold vp, vs (m/s)
    cfg.f0 = P.F0
    cfg.FP16 = case.get("fp16", 0)
    cfg.BACK_PROP_TYPE = bpt_of(case)
    if phys == "viscoelastic":
        cfg.L = len(P.FL)
        cfg.FL = [float(f) for f in P.FL]
    if grad and cfg.BACK_PROP_TYPE == 2:
        df = 1.0 / (nt * P.DT)            # DFT bins of the record, 1 .. GRADFREQ_MAX_F0 * F0
        cfg.gradfreqs = [k * df for k in range(1, int(P.GRADFREQ_MAX_F0 * P.F0 / df) + 1)]

    # medium: SeisCL arrays are x slowest, z fastest (shape (nx, [ny,] nz), flattened)
    names = {"vp": "M", "vs": "mu", "rho": "rho", "taup": "taup", "taus": "taus"}
    params = {}
    for k, v in P.MEDIA[phys].items():
        arr = np.full((n,) * nd, v, np.float32)
        if fs == "vacuum":
            arr[..., :order // 2] = 0.0   # vacuum rows on top
        params[names[k]] = torch.from_numpy(arr.ravel()).to(dev).requires_grad_(grad)

    g = geometry(case)
    s = g["src"]
    y_src = s["y"] * P.DH if nd == 3 else 0.0
    src_pos = torch.tensor([[s["x"] * P.DH, y_src, s["z"] * P.DH, 0, SOURCE_TYPE[P.SOURCE[phys]]]],
                           dtype=torch.float32)
    nrec = len(g["rec_x"])
    rec_pos = torch.zeros((nrec, 8), dtype=torch.float32)
    rec_pos[:, 0] = torch.from_numpy(g["rec_x"] * P.DH).float()
    rec_pos[:, 1] = g["rec_y"] * P.DH if nd == 3 else 0.0
    rec_pos[:, 2] = g["rec_z"] * P.DH
    rec_pos[:, 4] = torch.arange(nrec)
    src = torch.from_numpy(ricker(nt)[None])
    field = P.RECEIVER[phys]

    def call():
        d = seiscl_forward(cfg, params, src, src_pos, rec_pos, output_fields=[field])[field]
        if grad:
            (0.5 * (d.double() ** 2).sum()).backward()
        return d
    return call
