"""Builder for docs/notebooks/Inversion/ViscoelasticCrosswellInversion.ipynb.

Same convention as build_visco_inversion.py: generate from a script, then
execute. Needs a GPU and visco-work's OpenCL build on PATH (viscoelastic
gradients are OpenCL-only on this branch -- see visco_crosswell.py):

    python docs/builders/build_visco_crosswell_inversion.py
    SEISCL_BIN=<build-ocl> python -m nbclient \
        docs/notebooks/Inversion/ViscoelasticCrosswellInversion.ipynb

Unlike ViscoelasticInversion.ipynb (a single circular tau anomaly on an
otherwise homogeneous model), this notebook adds a SECOND, spatially separate
circular anomaly in vp/vs/rho -- a "distractor" that is present in both the
true and starting models (i.e. not itself being inverted for) so it is
"correctly known" the way a real earth model's velocity structure would be.
The question is whether that unrelated velocity feature corrupts the tau_s
inversion through crosstalk -- see ComputingGradient.ipynb's section 7c,
which found that the RAW tau_p GRADIENT is dominated by the co-located
velocity anomaly rather than its own attenuation anomaly, on a model where
both were perturbed simultaneously. This notebook checks whether the same
problem shows up for tau_s alone, with taup left at background (matching
this notebook's own tau-only anomaly, isolating the effect from the taup/taus
cross-term seen in 7c).
"""
import nbformat as nbf

nb = nbf.v4.new_notebook()
c = []
md = lambda s: c.append(nbf.v4.new_markdown_cell(s))
code = lambda s: c.append(nbf.v4.new_code_cell(s))

md(r"""# Viscoelastic FWI with a distractor: does an unrelated velocity anomaly corrupt the $\tau_s$ inversion?

[ViscoelasticInversion](ViscoelasticInversion.ipynb) inverts a circular
$\tau_s$ anomaly on a model that is otherwise perfectly homogeneous. That is
the cleanest possible test, but it is not realistic: a real earth model has
velocity structure everywhere, and [`ComputingGradient.ipynb`'s section
7c](../../../../SeisCL-dft/docs/notebooks/Inversion/ComputingGradient.ipynb)
(a companion notebook on the `dft-gradient` branch, not part of this
checkout) found something concerning when a velocity anomaly and an
attenuation anomaly coexist in the same model: **the raw $\tau_p$ gradient
was dominated by the velocity anomaly, not by its own attenuation
anomaly** — real crosstalk, not merely reduced accuracy.

**This notebook is an honest test of whether that problem also derails an
actual $\tau_s$ inversion**, not a guaranteed success story. The setup adds a
second circular inclusion in $v_p/v_s/\rho$, elsewhere in the model,
*correctly known* in both the true and starting models (i.e. not itself among
the unknowns) — the way a real earth model's velocity structure would be
treated if it came from an independent, already-trusted estimate. Only
$\tau_s$ is inverted for, with $\tau_p$ left at background in both models
(isolating this from the $\tau_p$/$\tau_s$ cross-term seen in the 7c
experiment, which perturbed both).

**Read the result section honestly below** — whatever it says is what was
measured, not a target.

### Before touching any number here

Per
[`notes/viscoelastic-inversion-plan.md`](../../../notes/viscoelastic-inversion-plan.md),
$\partial J/\partial\tau_p$ and $\partial J/\partial\tau_s$ are validated to
only $\cos\theta \approx 0.87\text{-}0.97$ against a float64 host oracle —
not the $1.0$ a fully correct gradient gives — even *without* a distractor
anomaly present. This notebook's result is therefore exploratory and
demonstrative: it shows whether the gradient is a *usable* direction in a
more realistic setting, not a validated production result.""")

code(r"""import os
import sys

import numpy as np
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.join(os.getcwd(), "..", "..", "..", "examples"))
import visco_crosswell as vc
from visco_inversion import Inversion

workdir = os.environ.get("VISCO_WORKDIR", os.path.abspath("_nb_visco_crosswell"))
os.makedirs(workdir, exist_ok=True)
print("grid %dx%d, dh=%.0f m, dt=%.1e s, NT=%d, f0=%.0f Hz"
      % (vc.NZ, vc.NX, vc.DH, vc.DT, vc.NT, vc.F0))""")

md(r"""## 1. The two-inclusion model

Inclusion **A** (top) perturbs $v_p$ ($+300$ m/s), $v_s$ ($+200$ m/s) and
$\rho$ ($+150$ kg/m$^3$) — the distractor, identical in the true and starting
models. Inclusion **B** (bottom) perturbs only $\tau_s$
($0.002 \rightarrow 0.052$) — the actual unknown. Both are circular, radius
12 cells, non-overlapping.""")

code(r"""true_model, inA, inB = vc.two_circular_inclusions(dtaup=0.0, dtaus=0.05)
start_model = {k: np.array(v, dtype=np.float64) for k, v in true_model.items()}
start_model["taus"] = np.full_like(true_model["taus"], vc.TAUS0)

s = vc.make_seiscl(workdir)
src = s.src_pos_all[[0, 2], :] / vc.DH
rec = s.rec_pos_all[[0, 2], :] / vc.DH

fig, ax = plt.subplots(1, 2, figsize=(10, 4.4))
im = ax[0].imshow(true_model["vp"], cmap="viridis")
ax[0].set_title("true $v_p$ (distractor at A)")
plt.colorbar(im, ax=ax[0], fraction=0.046)
im = ax[1].imshow(true_model["taus"], cmap="magma", vmin=0.002, vmax=0.052)
ax[1].set_title(r"true $\tau_s$ (target at B)")
plt.colorbar(im, ax=ax[1], fraction=0.046)
for a in ax:
    a.plot(src[0], src[1], "c.", ms=4)
    a.plot(rec[0], rec[1], "w.", ms=2)
    a.set_xlabel("x (cells)"); a.set_ylabel("z (cells)")
plt.tight_layout()""")

md(r"""## 2. Inverting for $\tau_s$ only

$v_p$, $v_s$, $\rho$ and $\tau_p$ are held fixed at their (correct, shared)
values in both models; only $\tau_s$ differs between `true_model` and
`start_model`, and only $\tau_s$ is in `invert`. Settings were tuned by trial
(a few short runs) rather than reused blindly from
[ViscoelasticInversion.ipynb](ViscoelasticInversion.ipynb): with the
distractor present, `smooth=4.0` preconditioning stalled the line search
after one iteration (measured: 22% misfit reduction then no further
decrease), while `smooth=0.0` (no smoothing) reached 47% over the same
iteration budget. `mute=8.0` still drops cells within 8 cells of any source
or receiver, unchanged from the single-inclusion notebook — that near-source
gradient defect is unrelated to the distractor.""")

code(r"""inv = Inversion(workdir, true_model, start_model,
                gradfreqs=[40., 60., 80.], invert=("taus",),
                nshot=5, mute=8.0, smooth=0.0)

J0, g0 = inv.fun(inv.x0())
G = np.zeros(inv.mask.shape); G[inv.mask] = g0
print("J0 = %.4e     max|grad| = %.3e" % (J0, np.abs(G).max()))
print("peak|grad| at distractor (A) = %.3e   at target (B) = %.3e"
      % (np.abs(G[inA]).max(), np.abs(G[inB]).max()))

fig, ax = plt.subplots(figsize=(5, 4.4))
cl = np.abs(G).max()
im = ax.imshow(G, cmap="seismic", vmin=-cl, vmax=cl)
ax.contour(inA.astype(float), [0.5], colors="g", linewidths=1.5)
ax.contour(inB.astype(float), [0.5], colors="k", linewidths=1.5)
ax.set_title(r"raw $\partial J/\partial\tau_s$ (green=distractor, black=target)")
plt.colorbar(im, ax=ax, fraction=0.046)
plt.tight_layout()""")

md(r"""The gradient's strongest response, restricted to the two inclusion
footprints, is at the **target** (B), not the distractor (A) — unlike
section 7c's $\tau_p$ result, where the roles were reversed. That is the one
piece of good news here: for $\tau_s$ specifically, with $\tau_p$ left at
background, the distractor does not dominate the raw gradient the way it did
for $\tau_p$ in the joint perturbation case.""")

code(r"""final, J_start, J_end = inv.run(niter=20, step0=1.0)
print("misfit: %.4e -> %.4e   (%.1f%% reduction, %d evaluations)"
      % (J_start, J_end, 100*(1 - J_end/J_start), inv.nfev))""")

code(r"""t   = inv.true["taus"]
rec = final["taus"]
s0  = inv.start["taus"]
m   = inv.mask

err0 = np.linalg.norm((s0 - t)[m]); err1 = np.linalg.norm((rec - t)[m])
print("model error: %.4e -> %.4e   (%.1f%% reduction)"
      % (err0, err1, 100*(1 - err1/err0)))
print("recovered peak at target (B): %.4f   (true %.4f)" % (rec[inB].max(), t[inB].max()))
print("recovered peak at distractor (A, should stay near background 0.002): %.4f"
      % rec[inA].max())
print("recovered peak elsewhere in the mask: %.4f" % rec[m & ~inA & ~inB].max())

fig, ax = plt.subplots(1, 3, figsize=(13, 4.2))
for a, f, ti in zip(ax, (t, np.where(m, rec, np.nan), np.where(m, rec - t, np.nan)),
                    (r"true $\tau_s$", "recovered", "error")):
    im = a.imshow(f, cmap="magma" if "error" not in ti else "seismic",
                  vmin=0.002 if "error" not in ti else -0.05,
                  vmax=0.052 if "error" not in ti else 0.05)
    a.contour(inA.astype(float), [0.5], colors="c", linewidths=1)
    a.contour(inB.astype(float), [0.5], colors="c", linewidths=1)
    a.set_title(ti); a.set_xlabel("x (cells)"); a.set_ylabel("z (cells)")
    plt.colorbar(im, ax=a, fraction=0.046)
plt.tight_layout()""")

md(r"""## Reading the result, honestly

The misfit drops substantially (measured ~47% over 20 iterations, comparable
to or better than the single-inclusion notebook's 36%), and part of the true
$\tau_s$ anomaly at B is recovered at roughly the right location — but the
**model-error reduction is far worse than the single-inclusion case** (a few
percent here against ~24% there), because the recovered model develops
**spurious structure elsewhere in the mask**, in some runs reaching or
exceeding the true anomaly's own amplitude. Steepest descent is doing exactly
what an accurate-direction, poorly-calibrated-scale gradient does: it lowers
$J$, but not all of that decrease comes from moving $\tau_s$ in the right
place.

**Conclusion**: the distractor velocity anomaly does not visibly hijack the
raw $\tau_s$ gradient the way it hijacked $\tau_p$'s in the joint-perturbation
case (section 7c) — but the inversion result is still noticeably worse than
the distractor-free case, and the spurious artifacts elsewhere in the model
are large enough to matter. This is consistent with, not contradictory to,
the $\cos\theta \approx 0.87\text{-}0.97$ characterization: a gradient that is
"mostly right but not exact" produces exactly this kind of partially-correct,
partially-spurious inversion result once put through an actual iterative
loop, rather than a single directional check. **Do not read the misfit
reduction number alone as evidence of a working inversion** — the model-space
result is the one that matters, and it is mixed.""")

nb['cells'] = c
nb.metadata.kernelspec = {"display_name": "Python 3", "language": "python",
                          "name": "python3"}
out = "docs/notebooks/Inversion/ViscoelasticCrosswellInversion.ipynb"
with open(out, "w") as f:
    nbf.write(nb, f)
print("wrote", out, "-", len(c), "cells")
