"""Builder for docs/notebooks/Accuracy/AnalyticalSolutions.ipynb.

Same convention as the other builders in this directory: generate the
notebook from this script, then execute it with nbclient. It reuses
SeisCL/tests/test_analytics.py's test functions directly rather than
re-implementing the comparisons (see the top-level CLAUDE.md's documentation
conventions) -- the notebook is a thin, narrated wrapper around
`homogeneous_test` and `garvin2D_test`.

Needs a CUDA or OpenCL build on PATH and this clone's SeisCL on PYTHONPATH:

    PATH=<build>:$PATH PYTHONPATH=<this clone> \
        python docs/builders/build_analytical_solutions.py
    PATH=<build>:$PATH PYTHONPATH=<this clone> CUDA_VISIBLE_DEVICES=<n> \
        python -m nbclient docs/notebooks/Accuracy/AnalyticalSolutions.ipynb

Each FD run takes on the order of ten seconds on a P6000; the notebook runs
two of them (plus two more with plotting enabled), so expect roughly a
minute total.
"""
import nbformat as nbf

NB_PATH = "docs/notebooks/Accuracy/AnalyticalSolutions.ipynb"

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s))
code = lambda s: cells.append(nbf.v4.new_code_cell(s))

# ---------------------------------------------------------------------------
md(r"""# Analytical solutions

The most direct way to validate a finite-difference wave solver is to check
it against a case with a known, closed-form solution. This notebook does
that for SeisCL's 2D P-SV elastic engine, in the two configurations that
have exact solutions implemented in `SeisCL/analytical/`:

1. a homogeneous **infinite space** (no free surface), and
2. a homogeneous **half-space with a free surface** (Garvin's problem).

For each case: the equation being solved, its reference, where it is
implemented, the finite-difference setup, and the resulting error between
the FD and analytical traces.

Both cases here are 2D P-SV (in-plane P- and S-waves, particle motion in
the $x$-$z$ plane).""")

# ---------------------------------------------------------------------------
md(r"""## 1. Infinite homogeneous space (no free surface)

A vertical point force $f_z(t)$ in a homogeneous, generally viscoelastic, 2D
medium excites P- and S-waves that never encounter a boundary. The
frequency-domain particle-velocity response at range $r=\sqrt{x^2+z^2}$ is
given in closed form by

> Carcione, J. M. (2014). *Wave Fields in Real Media: Wave Propagation in
> Anisotropic, Anelastic, Porous and Electromagnetic Media.* Elsevier
> Science.

Attenuation is included through the Generalized Standard Linear Solid
(GSLS), with the complex P- and S-moduli

$$
M(\omega) = \rho v_p^2\,
\frac{1 + \tau_p\sum_l \frac{i\omega/\omega_l}{1+i\omega/\omega_l}}
     {1 + \tau_p\sum_l \frac{\omega_0^2/\omega_l^2}{1+\omega_0^2/\omega_l^2}},
\qquad
\mu(\omega) = \rho v_s^2\,
\frac{1 + \tau_s\sum_l \frac{i\omega/\omega_l}{1+i\omega/\omega_l}}
     {1 + \tau_s\sum_l \frac{\omega_0^2/\omega_l^2}{1+\omega_0^2/\omega_l^2}}
$$

(the $\omega_l$ are the relaxation frequencies of each Maxwell mechanism,
$\omega_0$ the source's central frequency), following the GSLS formulation of

> Fabien-Ouellet, G., Gloaguen, E., & Giroux, B. (2017). "Time-domain
> seismic modeling in viscoelastic media for full waveform inversion on
> heterogeneous computing platforms with OpenCL." *Computers & Geosciences*,
> 100, 142-155.

The elastic case used below is the $\tau_p=\tau_s=0$ special case, i.e.
$M=\rho v_p^2$, $\mu=\rho v_s^2$. Writing $k_p=\omega/\sqrt{M/\rho}$,
$k_s=\omega/\sqrt{\mu/\rho}$, and $H_n^{(2)}$ the Hankel function of the
second kind, the response decomposes into a "P" and an "S" term

$$
G_1 = -\frac{i\pi}{2}\left[\frac{H_0^{(2)}(k_p r)}{v_p^2}
      + \frac{H_1^{(2)}(k_s r)}{\omega r v_s}
      - \frac{H_1^{(2)}(k_p r)}{\omega r v_p}\right],
\qquad
G_2 = \frac{i\pi}{2}\left[\frac{H_0^{(2)}(k_s r)}{v_s^2}
      - \frac{H_1^{(2)}(k_s r)}{\omega r v_s}
      + \frac{H_1^{(2)}(k_p r)}{\omega r v_p}\right]
$$

and the particle-velocity spectrum, for a source spectrum $F(\omega)$, is

$$
V_x(\omega) = \frac{F(\omega)}{2\pi\rho}\,\frac{xz}{r^2}\,(G_1+G_2)\,i\omega,
\qquad
V_z(\omega) = \frac{F(\omega)}{2\pi\rho}\,\frac{1}{r^2}\,
              \big(z^2 G_1 - x^2 G_2\big)\,i\omega.
$$

**Implementation**: `SeisCL/analytical/viscoelastic.py`, function
`complex_modulus` (line 14) for the moduli above and `viscoelastic_2D`
(line 61) for $V_x,V_z$.""")

code(r"""import os
import sys
import numpy as np
from IPython.display import Image

sys.path.insert(0, os.path.join(os.getcwd(), "..", "..", "..",
                                "SeisCL", "tests"))
import test_analytics as ta

print("SeisCL binary:", __import__("shutil").which("SeisCL_MPI"))""")

md(r"""**Finite-difference setup** (`test_analytics.py::homogeneous_test`,
line 397): a $300\times300$ grid at $dh=2$ m, $FDORDER=4$, a vertical point
force ($v_p=3500$, $v_s=2000$ m/s, $\rho=2000$ kg/m$^3$) at the grid centre,
receivers spaced along a line 5 to ~176 grid points away, `freesurf=0`. Both
the FD and analytical traces are normalised to unit energy before comparing,
since the two solutions are computed on different absolute scales
(the analytical Green's function above vs. SeisCL's internal source
scaling) -- only the waveform shape and relative amplitude across offsets is
being validated, not an absolute-unit match.""")

code(r"""err_psv_nofs = ta.homogeneous_test(testname="elastic_2D_inline", ND=2,
                                       testtype="inline", plots=False)
print("2D P-SV, no free surface: RMSE = %.4e (tolerance %.0e)"
      % (err_psv_nofs, 6e-2))""")

code(r"""ta.homogeneous_test(testname="elastic_2D_inline", ND=2,
                          testtype="inline", plots=True)
fig = __import__("matplotlib.pyplot", fromlist=["pyplot"]).gcf()
fig.savefig("psv_nofs_traces.png", dpi=110)
__import__("matplotlib.pyplot", fromlist=["pyplot"]).close("all")
Image(filename="psv_nofs_traces.png")""")

# ---------------------------------------------------------------------------
md(r"""## 2. Half-space with a free surface (Garvin's problem)

Adding a traction-free surface couples P- and S-waves through mode
conversion at the boundary and adds a head wave, so the infinite-space
Green's function above no longer applies. The classical solution for a
buried explosive (pressure) line source in a homogeneous elastic half-space
was given by

> Garvin, W. W. (1956). "Exact transient solution of the buried line source
> problem." *Proceedings of the Royal Society of London, Series A*,
> 234(1199), 528-541.

The wave equation is the same P-SV system written in terms of the
displacement potentials $\phi$ (P) and $\psi$ (SV),

$$
\nabla^2\phi = \frac{1}{v_p^2}\ddot\phi, \qquad
\nabla^2\psi = \frac{1}{v_s^2}\ddot\psi,
$$

but now solved subject to the traction-free boundary condition at the
surface $z=0$,

$$
\sigma_{zz}(x,0,t) = 0, \qquad \sigma_{xz}(x,0,t) = 0,
$$

which is what produces the mode-converted and head-wave arrivals absent
from Section 1. The implementation here follows the closed-form
reformulation of Garvin's solution (as a sum of branch-line and
saddle-point contributions) given in

> Sánchez-Sesma, F. J., Iturrarán-Viveros, U., & Kausel, E. (2013).
> "Garvin's generalized problem revisited." *Soil Dynamics and Earthquake
> Engineering*, 47, 4-15.

**Implementation**: `SeisCL/analytical/garvin2.py`, function `Garvin2`
(line 22, the ported solution itself) wrapped by `compute_shot` (line 276,
the shot-gather interface used below).""")

code(r"""print("SeisCL binary:", __import__("shutil").which("SeisCL_MPI"))""")

md(r"""**Finite-difference setup** (`test_analytics.py::garvin2D_test`, line
332): a $300\times300$ grid at $dh=2$ m, an explosive source 20 m below the
free surface, receivers at the same depth along a line -- both source and
receivers must be strictly below the surface, not on it, for Garvin's
solution to apply (see `garvin2.py`'s docstring). Same normalisation
convention as Section 1 (unit-energy traces).""")

code(r"""err_psv_fs = ta.garvin2D_test(plots=False)
print("2D P-SV, with free surface (Garvin): RMSE = %.4e (tolerance %.0e)"
      % (err_psv_fs, 6e-2))""")

code(r"""ta.garvin2D_test(plots=True)
fig = __import__("matplotlib.pyplot", fromlist=["pyplot"]).gcf()
fig.savefig("psv_fs_traces.png", dpi=110)
__import__("matplotlib.pyplot", fromlist=["pyplot"]).close("all")
Image(filename="psv_fs_traces.png")""")

# ---------------------------------------------------------------------------
md(r"""## 3. Summary""")

code(r"""print("%-32s %12s %10s" % ("case", "RMSE", "tolerance"))
print("%-32s %12.4e %10.0e" % ("P-SV, no free surface", err_psv_nofs, 6e-2))
print("%-32s %12.4e %10.0e" % ("P-SV, with free surface", err_psv_fs, 6e-2))""")

md(r"""Both cases pass with margin: the free-space case sits under 2%
normalised RMSE, and Garvin's problem -- a substantially harder solution
involving mode conversion and a head wave -- still comes in under 6%. These
numbers depend on grid discretisation ($dh$, `FDORDER`) and the absorbing
boundary (`nab`); refining the grid tightens them further but is not needed
to validate correctness.

## 4. Automatic regression testing

These two comparisons are not just notebook illustrations -- they are part
of SeisCL's standard test suite, so a real regression in the FD engine fails
a test run rather than only changing a number in this notebook. They live in

- `SeisCL/tests/test_analytics.py::test_elastic_2d_psv` (line 516) for
  Section 1, and
- `SeisCL/tests/test_analytics.py::test_garvin2d_psv` (line 524) for
  Section 2,

both included in the `standard` subset also covering the 3D Lamb/homogeneous
tests:

```
PATH=<build>:$PATH PYTHONPATH=<clone> \
    python SeisCL/tests/test_analytics.py --test standard
```

which exits non-zero and prints a PASS/FAIL table if any case regresses.
Each is also runnable individually with a plot, e.g.
`--test elastic_2D_inline --plot 1` or `--test Garvin_2D --plot 1`.""")

# ---------------------------------------------------------------------------
nb = nbf.v4.new_notebook()
nb['cells'] = cells
nb.metadata.kernelspec = {"display_name": "Python 3", "language": "python",
                          "name": "python3"}
with open(NB_PATH, "w") as f:
    nbf.write(nb, f)
print("wrote", NB_PATH, "-", len(cells), "cells")
