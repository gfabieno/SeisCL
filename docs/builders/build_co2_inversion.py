"""Builder for docs/notebooks/Inversion/ViscoelasticCO2Inversion.ipynb.

Same convention as build_visco_inversion.py: generate the notebook from a
script, then execute it. Needs a GPU and an OpenCL build on PATH (viscoelastic
gradients only work on OpenCL today):

    python docs/builders/build_co2_inversion.py
    SEISCL_BIN=<build-ocl> python -m nbclient \
        docs/notebooks/Inversion/ViscoelasticCO2Inversion.ipynb
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
c = []
md = lambda s: c.append(nbf.v4.new_markdown_cell(s))
code = lambda s: c.append(nbf.v4.new_code_cell(s))

md(r"""# Viscoelastic FWI on a real CO$_2$ rock-physics model

The other viscoelastic notebook ([ViscoelasticInversion](ViscoelasticInversion.ipynb))
uses an arbitrary circular anomaly. This one uses a real one: the Vp/Vs/rho/Qp/Qs
field behind Fig. 2 of

> Fabien-Ouellet, G., Gloaguen, E., and Giroux, B. (2017). Time domain
> viscoelastic full waveform inversion. *Geophysical Journal International*,
> 209, 1718-1734.

which applies White's (1975) patchy-saturation rock-physics model to a CO$_2$
injection reservoir simulation, producing a thin, strongly-attenuating layer
where the CO$_2$ has displaced brine. That field (`model_inj.mat`, from the
paper's companion code) is loaded directly here, cropped to a crosswell-sized
window around the layer, and converted from $Q_p$/$Q_s$ to SeisCL's `taup`/
`taus` relaxation-time parameter (`SeisCL/Q_tau.py`).

The problem posed is the real one the paper targets: **detecting the CO$_2$
plume from a time-lapse crosswell survey.** $v_p$, $v_s$ and $\rho$ are the
same in the "before" (baseline) and "after" (monitor) models -- only the
attenuation changes, so anything recovered has to come from the injected gas,
not from an unrelated velocity change.""")

code("""import os
import sys
import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.getcwd(), "..", "..", "..", "examples"))
import co2_model as cm
from co2_inversion import Inversion

workdir = os.environ.get("CO2_WORKDIR", os.path.abspath("_nb_co2"))
os.makedirs(workdir, exist_ok=True)
print("grid %dx%d, dh=%.1f m, dt=%.1e s, NT=%d, f0=%.0f Hz, L=%d mechanism(s) at %s Hz"
      % (cm.NZ, cm.NX, cm.DH, cm.DT, cm.NT, cm.F0, cm.L, cm.FL))""")

md(r"""## 1. Baseline and monitor models

$v_p$, $v_s$ and $\rho$ (real, heterogeneous host-rock properties) are
identical in both models. `taup`/`taus` differ: the monitor model uses the
real $Q_p$/$Q_s$ field including the CO$_2$ layer; the baseline uses a heavily
smoothed version of the same field, which recovers the regional host-rock
trend and erases the localized injected anomaly -- a "before injection" state
built from the same rock, not an invented one.""")

code("""true_model, start_model = cm.models()

s = cm.make_seiscl(workdir)
src = s.src_pos_all[[0, 2], :] / cm.DH
rec = s.rec_pos_all[[0, 2], :] / cm.DH

fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
vmin, vmax = true_model["taup"].min(), true_model["taup"].max()
for a, m, t in zip(ax, (true_model["taup"], start_model["taup"]),
                   ("monitor (with CO$_2$) $\\\\tau_p$", "baseline $\\\\tau_p$")):
    im = a.imshow(m, cmap="magma", vmin=vmin, vmax=vmax)
    a.plot(src[0], src[1], "c.", ms=4, label="sources")
    a.plot(rec[0], rec[1], "w.", ms=2, label="receivers")
    a.set_title(t); a.set_xlabel("x (cells)"); a.set_ylabel("z (cells)")
    plt.colorbar(im, ax=a, fraction=0.046)
ax[0].legend(loc="lower left", fontsize=8)
plt.tight_layout()""")

md(r"""## 2. The inversion

Both `taup` and `taus` differ between baseline and monitor, but inverting for
them **jointly** did not work well here: the optimizer keeps lowering the
misfit while the recovered model drifts *away* from the true one on `taus`
(and only marginally closer on `taup`) -- a parameter-crosstalk failure mode,
not a bug in the driver (the same `Inversion` class recovers a single
attenuation parameter cleanly in
[ViscoelasticInversion](ViscoelasticInversion.ipynb)). Restricting the
unknowns to `taup` alone, with a Gaussian-smoothed search direction
(`Inversion(smooth=3.0)`, the same preconditioning the other notebook uses),
gives a real, if modest, improvement -- reported below without rounding up.""")

code("""inv = Inversion(workdir, true_model, start_model,
                gradfreqs=[80., 100., 120.], invert=("taup",),
                smooth=3.0)

J0, g0 = inv.fun(inv.x0())
print("initial J = %.4e   max|grad| = %.3e" % (J0, np.abs(g0).max()))
inv.calibrate()

final, J0r, J1r = inv.run(niter=15)
Js = inv.history
print("misfit: %.4e -> %.4e   (%.1f%% reduction, %d evaluations)"
      % (Js[0], Js[-1], 100 * (1 - Js[-1] / Js[0]), len(Js)))

err0 = np.linalg.norm(start_model["taup"] - true_model["taup"])
err1 = np.linalg.norm(final["taup"] - true_model["taup"])
print("taup model error: %.4e -> %.4e   (%.1f%% reduction)"
      % (err0, err1, 100 * (1 - err1 / err0)))""")

md(r"""## 3. Recovered model""")

code("""fig, ax = plt.subplots(1, 3, figsize=(13, 4.4))
vmin, vmax = true_model["taup"].min(), true_model["taup"].max()
for a, m, t in zip(ax, (true_model["taup"], start_model["taup"], final["taup"]),
                   ("true (monitor)", "starting (baseline)", "recovered")):
    im = a.imshow(m, cmap="magma", vmin=vmin, vmax=vmax)
    a.set_title(t); a.set_xlabel("x (cells)"); a.set_ylabel("z (cells)")
    plt.colorbar(im, ax=a, fraction=0.046)
plt.tight_layout()

fig, ax = plt.subplots(figsize=(5, 3.5))
ax.semilogy(inv.history, marker="o")
ax.set_xlabel("evaluation"); ax.set_ylabel("misfit J")
ax.set_title("Misfit history")
plt.tight_layout()""")

md(r"""## Where to go next

A modest, real recovery of a physically-motivated attenuation anomaly from a
real (not invented) rock-physics field -- the misfit falls sharply, and the
model genuinely moves toward the truth, just not by much. The joint
`taup`+`taus` attempt's crosstalk failure is worth understanding before
pushing this further: whether it is the same parameter-crosstalk effect
documented for a two-inclusion (velocity + attenuation) synthetic elsewhere in
this project, or specific to `taup`/`taus` sharing the same GSLS relaxation
mechanism here, is an open question.""")

nb['cells'] = c
nb.metadata.kernelspec = {"display_name": "Python 3", "language": "python",
                          "name": "python3"}
out = "docs/notebooks/Inversion/ViscoelasticCO2Inversion.ipynb"
with open(out, "w") as f:
    nbf.write(nb, f)
print("wrote", out, "-", len(c), "cells")
