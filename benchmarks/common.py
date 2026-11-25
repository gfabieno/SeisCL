"""Small helpers shared by the benchmark scripts: the log of a script, the machine file, the source wavelet,
the geometry of a case, and the GPU memory sampler. No dependency outside numpy (torch for the sampler)."""
import datetime
import os
import socket
import subprocess
import sys
import threading
import time
import tomllib

import numpy as np

import parameters as P

HERE = os.path.dirname(os.path.abspath(__file__))


class NotSupported(Exception):
    """Raised by an adapter for a case its software cannot run (not an error of the software)."""


class KnownFault(Exception):
    """Raised by an adapter for a configuration known to crash the GPU: reported, never run."""


def git_hash(path):
    try:
        return subprocess.run(["git", "-C", path, "rev-parse", "--short", "HEAD"], capture_output=True,
                              text=True, check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


class _Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, s):
        for st in self.streams:
            st.write(s)
            st.flush()

    def flush(self):
        for st in self.streams:
            st.flush()


def start_log(log_path):
    """Copy everything printed from here on to log_path, with the command, date, machine and git hash on top."""
    os.makedirs(os.path.dirname(log_path), exist_ok=True)
    f = open(log_path, "w")
    sys.stdout = _Tee(sys.__stdout__, f)
    sys.stderr = _Tee(sys.__stderr__, f)
    print(f"command: {' '.join(sys.argv)}")
    print(f"date: {datetime.datetime.now().isoformat(timespec='seconds')}  machine: {socket.gethostname()}  "
          f"benchmark git: {git_hash(HERE)}")
    print()


def check(ok, what, measured):
    """One QC line: PASS/FAIL, what is checked, the measured value against its threshold."""
    print(f"{'PASS' if ok else 'FAIL'}  {what}  ({measured})")
    return ok


def machine_name():
    return socket.gethostname().split(".")[0]


def load_machine(name=None):
    """machines/<name>.toml: paths of each software on this machine (local file, not committed)."""
    name = name or machine_name()
    path = os.path.join(HERE, "machines", f"{name}.toml")
    if not os.path.exists(path):
        sys.exit(f"no machine file {path}: copy machines/example.toml and fill it in")
    with open(path, "rb") as f:
        m = tomllib.load(f)
    m.setdefault("name", name)
    return m


def ricker(nt):
    t = np.arange(nt) * P.DT - P.T0
    a = (np.pi * P.F0 * t) ** 2
    return ((1 - 2 * a) * np.exp(-a)).astype(np.float32)


def geometry(case):
    """Source and receiver cells of a case, in the total grid, as dicts of indices.

    x: horizontal (receiver line), y: second horizontal (3-D), z: vertical, 0 at the top.
    Without a free surface the source is at the centre and the receivers REC_ABOVE cells above it; with one,
    the source is FS_SRC_DEPTH cells and the receivers FS_REC_DEPTH cells below the surface (z = 0)."""
    n, nab = case["n"], P.NAB
    c = n // 2
    if case.get("freesurf", "none") == "none":
        zs, zr = c, c - P.REC_ABOVE
    else:
        zs, zr = P.FS_SRC_DEPTH, P.FS_REC_DEPTH
    rx = np.unique(np.linspace(nab + 5, n - nab - 6, P.NREC).round().astype(int))
    return dict(src=dict(x=c, y=c, z=zs), rec_x=rx, rec_y=c, rec_z=zr)


class MemSampler:
    """Peak device memory used (all processes on the GPU), sampled every 2 ms, minus the value at start."""

    def __init__(self):
        import torch
        self.torch = torch
        free, total = torch.cuda.mem_get_info()
        self.base = self.peak = total - free
        self.stop = False
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self):
        while not self.stop:
            free, total = self.torch.cuda.mem_get_info()
            self.peak = max(self.peak, total - free)
            time.sleep(0.002)

    def done(self):
        self.stop = True
        self.th.join()
        return (self.peak - self.base) / 2 ** 30
