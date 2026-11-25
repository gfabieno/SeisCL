"""deepwave (PyTorch propagators, CUDA). Not part of SeisCL: imported from the install given by the machine file.
Entry names: deepwave-<version> (wavefield stored on the device), deepwave-ckpt<k>-<version>
(checkpoint_segments = k, bounded memory, gradients only).

deepwave adds its PML outside the model, so the model here is the interior (n - 2 NAB cells per axis) and the
total grid equals SeisCL's. Axes are (vertical, [y,] x), vertical first."""
import os

import torch

import parameters as P
from common import NotSupported, geometry, ricker

SURFACE = {"image": "pm", "vacuum": "ivm"}   # deepwave surface_method closest to SeisCL FREESURF 1 and 2


def version():
    import deepwave
    return os.environ.get("BENCH_SOFTWARE_VERSION") or deepwave.__version__


def entry(case, ver):
    ck = case.get("dw_ckpt", 0)
    return f"deepwave-ckpt{ck}-{ver}" if ck else f"deepwave-{ver}"


def build(case, dev):
    import deepwave
    phys, nd, n, nt = case["physics"], case["nd"], case["n"], case["nt"]
    if case.get("fp16", 0) != 0:
        raise NotSupported("deepwave has no half-precision mode")
    if phys == "viscoelastic":
        raise NotSupported("deepwave has no viscoelastic propagator (viscoacoustic only)")
    if case.get("boundary", "cpml") != "cpml":
        raise NotSupported("deepwave has PML boundaries only")
    if case.get("bpt", 1) != 1:
        raise NotSupported("SeisCL's back_prop_type is a SeisCL option")
    grad = case["task"] == "gradient"
    fs = case.get("freesurf", "none")
    if fs != "none" and phys != "elastic":
        raise NotSupported("deepwave free surface is an elastic option")
    if fs == "image" and nd == 3:
        raise NotSupported("3-D image (pm) free surface: deepwave's compiled CUDA backend has it in 2-D only "
                           "(eager Python backend only)")
    order = case.get("order", P.ORDER)
    nab, ni = P.NAB, n - 2 * P.NAB

    # free surface: no PML on top, the model starts at the surface (SeisCL's z = 0)
    shape = ((n - nab) if fs != "none" else ni,) + (ni,) * (nd - 1)
    z0 = 0 if fs != "none" else nab          # SeisCL vertical index of deepwave's row 0
    kw = dict(device=dev, dtype=torch.float32)
    med = {k: torch.full(shape, v, **kw).requires_grad_(grad) for k, v in P.MEDIA[phys].items()}
    mask = torch.ones(shape, **kw)
    if fs != "none":
        mask[:order // 2] = 0.0              # vacuum rows on top, as SeisCL's vacuum formulation

    g = geometry(case)
    s = g["src"]
    sloc = torch.tensor([[[s["z"] - z0] + ([s["y"] - nab] if nd == 3 else []) + [s["x"] - nab]]],
                        dtype=torch.long, device=dev)
    nrec = len(g["rec_x"])
    rloc = torch.zeros((1, nrec, nd), dtype=torch.long, device=dev)
    rloc[0, :, 0] = g["rec_z"] - z0
    if nd == 3:
        rloc[0, :, 1] = g["rec_y"] - nab
    rloc[0, :, -1] = torch.from_numpy(g["rec_x"] - nab)
    amp = torch.from_numpy(ricker(nt)).to(dev).reshape(1, 1, nt)
    pml = ([0, nab] + [nab, nab] * (nd - 1)) if fs != "none" else nab
    vert = "z" if nd == 3 else "y"           # deepwave's name of the vertical axis
    ckpt = {"checkpoint_segments": case["dw_ckpt"]} if case.get("dw_ckpt") else {}

    def call():
        if phys == "acoustic":
            out = deepwave.acoustic(med["vp"], med["rho"], P.DH, P.DT,
                                    source_amplitudes_p=amp, source_locations_p=sloc, receiver_locations_p=rloc,
                                    accuracy=order, pml_width=pml, pml_freq=P.F0, location_interpolation="none",
                                    **ckpt)
            d = out.receiver_amplitudes_p
        else:
            vp, vs, rho = med["vp"], med["vs"], med["rho"]
            lamb = mask * rho * (vp ** 2 - 2 * vs ** 2)
            mu = mask * rho * vs ** 2
            buoy = mask / rho
            out = deepwave.elastic(lamb, mu, buoy, P.DH, P.DT,
                                   **{f"source_amplitudes_{vert}": amp, f"source_locations_{vert}": sloc,
                                      f"receiver_locations_{vert}": rloc},
                                   accuracy=order, pml_width=pml, pml_freq=P.F0, location_interpolation="none",
                                   **({"surface_method": SURFACE[fs]} if fs != "none" else {}), **ckpt)
            d = getattr(out, f"receiver_amplitudes_{vert}")
        if grad:
            (0.5 * (d.double() ** 2).sum()).backward()
        return d
    return call
