"""Generate the two-inclusion viscoelastic crosstalk gradient data.

Run against `visco-work`'s OpenCL build (SEISCL_BIN=<build-ocl>). This is
consumed by ComputingGradient.ipynb's section 7c, which lives in a DIFFERENT
clone (SeisCL-dft, branch dft-gradient) whose own SeisCL.py/build does not
carry the viscoelastic tau-gradient fix from this branch (visco-inversion) --
see notes/viscoelastic-inversion-plan.md. Rather than mix two SeisCL package
versions inside one notebook kernel, the gradient is computed here for real
against the correct engine, saved to .npz, and the notebook cell only loads
and plots it -- disclosed explicitly in the notebook's prose.

    SEISCL_BIN=<build-ocl> python docs/builders/build_visco_crosstalk_data.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "examples"))
import visco_crosswell as vc

wd = os.environ.get("VISCO_WORKDIR",
                    "/userdata/u/gfabien/claude/visco-work/_wd_crosstalk")
os.makedirs(wd, exist_ok=True)
os.chdir(wd)

true_params, inA, inB = vc.two_circular_inclusions()
start_params, _, _ = vc.two_circular_inclusions(dvp=0.0, dvs=0.0,
                                                dtaup=0.0, dtaus=0.0)

din = vc.observed(wd, true_params)
print("observed data written to", os.path.basename(din))

# Gradient at the (homogeneous) starting model against the true model's data
# -- a gradient at the true model itself would be exactly zero (zero misfit).
s, g = vc.gradient(wd, start_params, din, gradfreqs=[40.0, 60.0, 80.0])
names = ["vp", "vs", "rho", "taup", "taus"]
grads = {n: np.asarray(a) for n, a in zip(names, g)}

for n in names:
    a = grads[n]
    print("  grad%-5s max|.| = %.4e" % (n, np.abs(a).max()))

out = os.path.join(os.path.dirname(__file__), "..", "notebooks", "Inversion",
                   "_visco_crosstalk_data.npz")
np.savez(out, inA=inA, inB=inB, **{"grad_" + n: grads[n] for n in names},
        NZ=vc.NZ, NX=vc.NX)
print("wrote", out)
