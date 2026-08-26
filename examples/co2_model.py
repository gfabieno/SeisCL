"""Crosswell viscoelastic model built from a real CO2 rock-physics field.

Reproduces the physical scenario behind Fig. 2 of:

    Fabien-Ouellet, G., Gloaguen, E., and Giroux, B., 2017, Time domain
    viscoelastic full waveform inversion: Geophysical Journal International,
    209, 1718-1734.

The paper's companion code (papers/repos/fabien-ouellet_2017_viscoelastic-fwi-
adjoint/) applies White's (1975) patchy-saturation model to a CO2-injection
reservoir simulation, producing a real Vp/Vs/rho/Qp/Qs field with a thin,
strongly-attenuating CO2-saturated layer. `model_inj.mat` is that field,
already computed -- this module crops a crosswell-sized window around the
layer, converts Qp/Qs to SeisCL's tau parameter (SeisCL/Q_tau.py), and builds
a *baseline vs. monitor* pair: same elastic properties (vp, vs, rho) in both,
attenuation (taup, taus) equal to the real field only in the monitor model,
smoothed (no plume) in the baseline -- the actual time-lapse CO2-monitoring
problem the paper targets, not an arbitrary synthetic anomaly.

    SEISCL_BIN=<build-ocl> python co2_model.py

WHY OpenCL AND NOT CUDA: see visco_crosswell.py's docstring -- a viscoelastic
(L>0) gradient only works on an OpenCL build today.
"""
import os

import numpy as np
import scipy.io as sio
from scipy.ndimage import gaussian_filter

from SeisCL import SeisCL
from SeisCL.Q_tau import QTAU

MODEL_MAT = os.path.join(
    os.path.dirname(__file__), "..", "..", "papers", "repos",
    "fabien-ouellet_2017_viscoelastic-fwi-adjoint", "figures",
    "Fig2_modeleCO2", "modele_inj", "model_inj.mat")

# Crop window in the padded model_inj.mat array (829x529, 64-cell smoothed
# CPML padding on every side, native spacing 0.5 m after the paper's own 2x
# interpolation) -- rows 257:286 (core-relative) bracket the CO2 layer's
# strongly-attenuating core (Qp < 20); this window keeps ~40 rows of margin
# above and below it. Decimated by 2 (dh -> 1.0 m) to keep the grid small.
PAD = 64
ROWS = slice(180, 380, 2)
COLS = slice(100, 300, 2)

NZ, NX = 100, 100
DH = 1.0
DT = 8e-5
NT = 800
NAB = 16
F0 = 100.0
L = 1
FL = np.array([F0])

# Pre-injection attenuation: near-elastic, matching visco_crosswell.py's
# convention for an unattenuating background.
TAUP0, TAUS0 = 0.002, 0.002


def _load_field(name):
    d = sio.loadmat(MODEL_MAT)
    full = np.asarray(d[name], dtype=np.float64)
    core = full[PAD:-PAD, PAD:-PAD]
    return core[ROWS, COLS]


def _tau_field(Q, qt):
    """Q -> tau, elementwise, via a QTAU fit calibrated once by the caller.

    QTAU.Q2tau interpolates against a finite tau grid (calibrate_Qm1) whose
    resulting Q range does not exactly reproduce [Qmin, Qmax] passed to the
    constructor (Qi(tau) is not linear) -- clip the query into the fitted
    table's actual domain rather than widening the constructor's margin
    further, which does not reliably fix it.
    """
    x = np.log(1.0 / Q.ravel())
    lo, hi = qt.interpQ.x.min(), qt.interpQ.x.max()
    x = np.clip(x, lo, hi)
    return np.exp(qt.interpQ(x)).reshape(Q.shape)


def models():
    """(true, start) parameter dicts, both (NZ, NX)."""
    vp = _load_field("Vp")
    vs = _load_field("Vs")
    rho = _load_field("rho")
    Qp = _load_field("Qp")
    Qs = _load_field("Qs")

    # One QTAU fit per parameter class, calibrated over the band the
    # inversion actually probes (matches gradfreqs's span, centred on F0).
    # A small margin keeps the field's exact min/max off the interpolation
    # table's boundary, where floating-point round-trip can land just
    # outside the fitted range.
    qtp = QTAU(Qp.min() * 0.95, Qp.max() * 1.05, 50.0, 200.0, FL)
    qts = QTAU(Qs.min() * 0.95, Qs.max() * 1.05, 50.0, 200.0, FL)

    taup_true = _tau_field(Qp, qtp)
    taus_true = _tau_field(Qs, qts)

    # Baseline (pre-injection): the CO2 layer's attenuation signature is a
    # compact anomaly standing out of a smoother regional trend -- a heavy
    # Gaussian blur (sigma larger than the layer's ~15-cell thickness)
    # recovers that regional trend and erases the injected plume, giving a
    # realistic "before" state without inventing one.
    taup_start = gaussian_filter(taup_true, sigma=20.0)
    taus_start = gaussian_filter(taus_true, sigma=20.0)

    true = {"vp": vp, "vs": vs, "rho": rho,
            "taup": taup_true, "taus": taus_true}
    start = {"vp": vp, "vs": vs, "rho": rho,
             "taup": taup_start, "taus": taus_start}
    return true, start


def make_seiscl(workdir, **overrides):
    cfg = dict(N=np.array([NZ, NX]), ND=2, dh=DH, dt=DT, NT=NT, FDORDER=8,
               freesurf=0, abs_type=2, nab=NAB, f0=F0, seisout=2,
               param_type=0, L=L, FL=FL)
    cfg.update(overrides)
    s = SeisCL(workdir=workdir, **cfg)

    zsrc = np.arange(NAB + 8, NZ - NAB - 8, 6) * DH
    xs = (NAB + 6) * DH
    ns = len(zsrc)
    s.src_pos_all = np.stack([np.full(ns, xs), np.zeros(ns), zsrc,
                              np.arange(ns, dtype=float),
                              np.full(ns, 100.0)])

    zrec = np.arange(NAB + 6, NZ - NAB - 6, 2) * DH
    xr = (NX - NAB - 6) * DH
    nr = len(zrec)
    gx = np.tile(np.full(nr, xr), ns)
    gz = np.tile(zrec, ns)
    sid = np.repeat(np.arange(ns, dtype=float), nr)
    rid = np.tile(np.arange(nr, dtype=float), ns)
    z0 = np.zeros(ns * nr)
    s.rec_pos_all = np.stack([gx, z0, gz, sid, rid, z0, z0, z0])

    s.src_all = None
    return s


if __name__ == "__main__":
    true, start = models()
    for k in true:
        print("%-5s true  min=%.4g max=%.4g   start min=%.4g max=%.4g"
              % (k, true[k].min(), true[k].max(), start[k].min(), start[k].max()))
