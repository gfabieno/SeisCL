#!/usr/bin/env python3
"""Standalone probe: does the new 3D DFT gradient (back_prop_type=2) compile/run/finite?"""
import argparse
import os
import sys
import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from SeisCL.SeisCL import SeisCL, SeisCLError

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "SeisCL", "tests"))
from test_consistency import define_rec_src


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--bin", required=True)
    p.add_argument("--workdir", required=True)
    p.add_argument("--hout", type=int, default=0)
    p.add_argument("--hetero", action="store_true")
    args = p.parse_args()

    seis = SeisCL(workdir=args.workdir)
    seis.progname = os.path.abspath(args.bin)
    seis.dh = 10
    seis.dt = 0.0008
    seis.NT = 875
    seis.FDORDER = 8
    seis.abs_type = 2
    seis.N = np.array([64, 64, 64])
    seis.L = 0
    seis.ND = 3
    seis.freesurf = 0
    seis.back_prop_type = 2
    seis.gradfreqs = np.arange(1, 30) * 2.0
    seis.Hout = args.hout

    seis = define_rec_src(seis)
    pars = {}
    pars['vp'] = np.zeros(seis.N) + 3500
    pars['vs'] = pars['vp'] * 0 + 2000
    pars['rho'] = pars['vp'] * 0 + 2000
    slices = [slice(d // 2 - 5, d // 2 + 5) for d in seis.N]

    seis.FP16 = 0
    seis.nmax_dev = 1
    seis.NP = 1
    seis.file_din = os.path.abspath(os.path.join(seis.workdir, 'SeisCL_din.mat'))

    pars['vp'][tuple(slices)] = 4000
    print("Running forward pass (no grad)...")
    seis.set_forward(seis.src_pos_all[3, :], pars, withgrad=False)
    out = seis.execute()
    data = seis.read_data()
    seis.write_data({"p": data[0]}, filename="SeisCL_din.mat")

    if args.hetero:
        # Heterogeneous background for the gradient pass: a homogeneous model
        # makes the grad_coef* coefficients spatially constant, so a scaling
        # bug is indistinguishable from a genuine per-cell one (see
        # dft-gradient-findings.md's T3 warning). Smooth, bounded variation,
        # no sharp contrasts.
        rng = np.random.default_rng(0)
        zz, yy, xx = np.meshgrid(np.arange(seis.N[0]), np.arange(seis.N[1]),
                                  np.arange(seis.N[2]), indexing='ij')
        pars['vp'] = 3500 + 300*np.sin(2*np.pi*zz/40) + 5*rng.standard_normal(seis.N)
        pars['vs'] = 2000 + 200*np.cos(2*np.pi*yy/35) + 5*rng.standard_normal(seis.N)
        pars['rho'] = 2000 + 100*np.sin(2*np.pi*xx/30) + 5*rng.standard_normal(seis.N)
    else:
        pars['vp'] = np.zeros(seis.N) + 3500

    print("Running gradient pass (back_prop_type=2, FP16=0)...")
    seis.set_forward(seis.src_pos_all[3, :], pars, withgrad=True)
    try:
        out = seis.execute()
        print("stdout tail:", out[-1500:] if out else "(empty)")
    except SeisCLError as e:
        print("EXECUTION FAILED:")
        print(e)
        sys.exit(1)

    grad = seis.read_grad()
    names = seis.params
    print("\n=== Gradient summary ===")
    any_bad = False
    for name, g in zip(names, grad):
        nan_frac = np.mean(np.isnan(g))
        inf_frac = np.mean(np.isinf(g))
        finite = g[np.isfinite(g)]
        nonzero_frac = np.mean(finite != 0) if finite.size else float('nan')
        gmin = finite.min() if finite.size else float('nan')
        gmax = finite.max() if finite.size else float('nan')
        print(f"{name}: shape={g.shape} nan_frac={nan_frac:.4f} "
              f"inf_frac={inf_frac:.4f} nonzero_frac={nonzero_frac:.4f} "
              f"min={gmin:.6g} max={gmax:.6g}")
        if nan_frac > 0 or inf_frac > 0:
            any_bad = True

    if any_bad:
        print("\nRESULT: gradient contains NaN/Inf")
        sys.exit(2)
    else:
        print("\nRESULT: gradient is all finite")


if __name__ == "__main__":
    main()
