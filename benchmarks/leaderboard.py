"""Leaderboard tables from every boards run of each machine: results/<machine>/leaderboard.md.

For each board (standard problem) and task, the entries that ran are ranked by their steady time; for each entry
the most recent result is used, and every entry ever run stays on the board (new versions add lines). Entries
that did not run (error, out of memory, not supported, known fault) are listed below the ranking with the reason.
The accuracy gate (an entry is ranked only if it passes its board's accuracy check) is not computed yet: until it
is, the ranking is marked provisional.
Usage: python leaderboard.py [machine ...]
"""
import glob
import json
import os
import sys

import parameters as P
from common import HERE

machines = sys.argv[1:] or sorted(os.listdir(os.path.join(HERE, "results")))
for m in machines:
    files = sorted(glob.glob(os.path.join(HERE, "results", m, "boards-*.jsonl")))
    if not files:
        continue
    latest = {}                                   # (board, task, entry) -> most recent result
    for f in files:
        for ln in open(f):
            r = json.loads(ln)
            name = r.get("entry") or f"{r['software']} (not run)"
            latest[(r["board"], r["task"], name)] = r
    gpu = next((r["gpu"] for r in latest.values() if r.get("gpu")), "?")
    out = [f"# Leaderboard, {m} ({gpu})", "",
           "**Provisional: the accuracy gate is not computed yet** (benchmark phase 2); entries are ranked by "
           "time only.", "",
           "Steady: median of the calls after the first; first: first call in a fresh process (CUDA context, "
           "compilation); memory: peak GPU memory of the process (SeisCL keeps its gradient checkpoint in host RAM, "
           "deepwave on the GPU; host memory is not counted); throughput: cells x steps / steady time "
           "(total grid, absorbing layers included).", ""]
    for board, (phys, nd, n, nt) in P.BOARDS.items():
        for task in P.TASKS:
            rows = [r for (b, t, _), r in latest.items() if b == board and t == task]
            if not rows:
                continue
            ok = sorted([r for r in rows if r["status"] == "ok"], key=lambda r: r["steady_s"])
            bad = [r for r in rows if r["status"] != "ok"]
            size = f"{n}^{nd}" if nd == 3 else f"{n}^2"
            out += [f"## {board}, {task} ({size} cells x {nt} steps)", "",
                    "| rank | entry | steady (s) | first (s) | memory (GiB) | Gcell-steps/s | date |",
                    "|---|---|---|---|---|---|---|"]
            for i, r in enumerate(ok):
                out.append(f"| {i + 1} | {r['entry']} | {r['steady_s']:.3f} | {r['first_s']:.2f} | "
                           f"{r['peak_gib']:.2f} | {r['cell_steps_per_s'] / 1e9:.2f} | {r['date'][:10]} |")
            for r in bad:
                out.append(f"| — | {r.get('entry', r['software'])} | {r['status']}: "
                           f"{(r.get('error') or '').split(' [')[0][:110]} | | | | {r['date'][:10]} |")
            out.append("")
    path = os.path.join(HERE, "results", m, "leaderboard.md")
    open(path, "w").write("\n".join(out) + "\n")
    print("\n".join(out))
