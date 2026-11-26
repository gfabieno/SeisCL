"""Every number of the SeisCL benchmark. The scripts import this file; they hold no numbers of their own.

Conventions used by every case and every software:
* grid sizes `n` are the TOTAL number of cells per axis, absorbing layers included (NAB cells on each side), so
  every software computes on the same grid: SeisCL puts its layers inside `N`, deepwave adds them outside;
* indices of sources and receivers are cells of that total grid, vertical axis 0 at the top;
* the loss of a gradient is 0.5 * sum(d**2) over every recorded sample, for every parameter of the medium.
"""

# ---------------------------------------------------------------- discretisation, source
DH = 10.0            # grid spacing (m)
DT = 1.0e-3          # time step (s); vp*DT/DH = 0.25, stable for 2-D and 3-D at orders 4 and 8
F0 = 10.0            # Ricker peak frequency (Hz): 25 m shortest S wavelength at 2.5 F0 = 5.6 cells (order 4)
T0 = 1.5 / F0        # delay of the Ricker peak (s), as SeisCL's analytical tests
NAB = 20             # absorbing layer width (cells), every side; PML frequency = F0 in every software
ORDER = 4            # FD order of the standard problems
NREC = 64            # receivers on one line along x
REC_ABOVE = 10       # receiver line this many cells above the source (no free surface)

# ---------------------------------------------------------------- media (homogeneous for the timed cases)
MEDIA = {
    "acoustic":     dict(vp=2500.0, rho=2000.0),
    "elastic":      dict(vp=2500.0, vs=1400.0, rho=2000.0),
    # L = 3 standard linear solids at FL (Hz) around F0; taup = taus = TAU (SeisCL's tau method)
    "viscoelastic": dict(vp=2500.0, vs=1400.0, rho=2000.0, taup=0.067, taus=0.067),
}
FL = [F0 / 4, F0, 4 * F0]    # relaxation frequencies of the viscoelastic cases (Hz)

# What is injected and recorded in each physics (the same in every software)
SOURCE = {"acoustic": "pressure", "elastic": "force_z", "viscoelastic": "force_z"}
RECEIVER = {"acoustic": "p", "elastic": "vz", "viscoelastic": "vz"}

# ---------------------------------------------------------------- SeisCL gradient settings
# Viscoelastic gradients need back_prop_type 2 (DFT; type 1 is refused with L > 0). The DFT gradient is the
# gradient of the misfit restricted to these frequencies (skill pitfall A13), and its cost grows with their number:
# every bin up to 3 F0 (60 bins in 2-D) took 83 s per 2-D call and would need ~46 GB in 3-D. User decision
# 2026-11-25: 10 frequencies every 2 Hz from F0/2, a usual FWI band; DFT bins of both standard records (df 0.5, 1 Hz).
GRADFREQS = [5.0 + 2.0 * k for k in range(10)]      # 5, 7, ..., 23 Hz

# ---------------------------------------------------------------- deepwave gradient modes
# deepwave stores the forward wavefield on the device by default and runs out of 48 GB at 2-D 1000^2 x 2000 steps
# (elastic gradient, 2026-11-25). Its bounded-memory mode (checkpointing) is a second entry, deepwave-ckpt<k>-<version>.
DEEPWAVE_CKPT = 16       # checkpoint_segments of that entry (the earlier benchmark's choice, note section 8.4)

# ---------------------------------------------------------------- leaderboard: the standard problems
# (physics, nd, n total cells per axis, nt steps); user decision 2026-11-25 on the sizes
BOARDS = {
    "acoustic-2d":     ("acoustic", 2, 1000, 2000),
    "acoustic-3d":     ("acoustic", 3, 192, 1000),
    "elastic-2d":      ("elastic", 2, 1000, 2000),
    "elastic-3d":      ("elastic", 3, 192, 1000),
    "viscoelastic-2d": ("viscoelastic", 2, 1000, 2000),
    "viscoelastic-3d": ("viscoelastic", 3, 192, 1000),
}
TASKS = ["forward", "gradient"]
REPS = 3             # steady state = median of REPS calls after the first one

# ---------------------------------------------------------------- capability matrix (step 1): small and fast
CAP_SIZE = {2: (128, 400), 3: (64, 300)}     # nd: (n, nt)
CAP_FP16 = [0, 1, 2]                          # SeisCL precision modes
CAP_BOUNDARIES = ["cpml", "cerjan"]
CAP_FREESURF = ["none", "image", "vacuum"]   # SeisCL FREESURF 0/1/2; deepwave none/pm/ivm
FS_SRC_DEPTH = 10    # free-surface cases: source this many cells below the surface
FS_REC_DEPTH = 2     # receivers this many cells below the surface

# ---------------------------------------------------------------- known GPU faults: never run outside compute-sanitizer
# Configurations that crash the GPU (illegal address, Xid 13/43; on some machines Xid 31 wedges the driver).
# The adapter reports them as "known fault" without running them. Remove an entry once the fix is released.
SEISCL_KNOWN_FAULTS = {
    # (physics, nd): reason. Found 2026-11-25 on a6e8e94: ND = 22 still uses the tiled update_v2D_acc kernels
    # (assign_modeling_case.c, ND==22 branch); compute-sanitizer: out-of-bounds __shared__ write in update_v.
    ("acoustic", 2): "SeisCL 2-D acoustic (ND = 22) forward faults on CUDA (update_v out of bounds, a6e8e94)",
}

# ---------------------------------------------------------------- run control
CASE_TIMEOUT_S = 900     # a case still running after this is killed and reported as such
