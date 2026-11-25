"""Run one part of the benchmark on this machine: every case in a fresh process, with the environment of its
software from machines/<machine>.toml. Results: results/<machine>/<part>-<date>.jsonl, log next to it.

Usage (on a GPU node; on the PolyGeophy servers inside `gpu run -n 1 --hours H -- ...`):
    python run_benchmark.py capabilities|pilot|boards [--software seiscl,deepwave] [--machine NAME] [--list]
"""
import argparse
import datetime
import json
import os
import shlex
import subprocess

import parameters as P
from cases import PARTS
from common import HERE, load_machine, start_log

ap = argparse.ArgumentParser()
ap.add_argument("part", choices=list(PARTS))
ap.add_argument("--software", default="", help="comma-separated subset of software")
ap.add_argument("--machine", default=None, help="machine file name (default: short host name)")
ap.add_argument("--list", action="store_true", help="print the cases and stop")
a = ap.parse_args()

cases = PARTS[a.part]()
if a.software:
    keep = a.software.split(",")
    cases = [c for c in cases if c["software"] in keep]
if a.list:
    for c in cases:
        print(json.dumps(c))
    print(f"{len(cases)} cases")
    raise SystemExit

m = load_machine(a.machine)
stamp = datetime.datetime.now().strftime("%Y%m%d-%H%M")
outdir = os.path.join(HERE, "results", m["name"])
out = os.path.join(outdir, f"{a.part}-{stamp}.jsonl")
start_log(out.replace(".jsonl", ".log"))
print(f"{len(cases)} cases, machine {m['name']}, results {os.path.relpath(out, HERE)}\n")


def command(sw, case):
    """bash: the software's setup lines, its version and PYTHONPATH, then run_case.py with its python."""
    lines = [sw.get("setup", ""),
             f"export BENCH_SOFTWARE_VERSION={shlex.quote(sw.get('version', ''))}"]
    if sw.get("pythonpath"):
        lines.append(f"export PYTHONPATH={shlex.quote(sw['pythonpath'])}${{PYTHONPATH:+:$PYTHONPATH}}")
    lines.append(f"exec {shlex.quote(sw['python'])} run_case.py {shlex.quote(json.dumps(case))}")
    return ["bash", "-c", "\n".join(lines)]


for i, case in enumerate(cases):
    sw = m.get("software", {}).get(case["software"])
    res = dict(case)
    if sw is None:
        res.update(status="not installed", error=f"no [software.{case['software']}] in the machine file")
    else:
        try:
            p = subprocess.run(command(sw, case), cwd=HERE, capture_output=True, text=True,
                               timeout=P.CASE_TIMEOUT_S)
            line = [ln for ln in p.stdout.splitlines() if ln.startswith("RESULT ")]
            if line:
                res = json.loads(line[-1][7:])
                # the engine's own message (SeisCL prints "Error: ..." before raising a generic exception)
                said = [ln.strip() for ln in (p.stdout + p.stderr).splitlines() if ln.strip().startswith("Error")]
                if res["status"] == "error" and said:
                    res["error"] = f"{said[-1][:300]} [{res['error']}]"
            else:                                   # crashed before printing its result (segfault, abort, ...)
                tail = (p.stderr.strip().splitlines() or [""])[-1][:300]
                res.update(status="crash", error=f"exit {p.returncode}: {tail}")
        except subprocess.TimeoutExpired:
            res.update(status="timeout", error=f"killed after {P.CASE_TIMEOUT_S} s")
    res.update(machine=m["name"], date=datetime.datetime.now().isoformat(timespec="seconds"))
    with open(out, "a") as f:
        f.write(json.dumps(res) + "\n")
    t = f"steady {res['steady_s']:.3f} s, first {res['first_s']:.2f} s, {res['peak_gib']:.2f} GiB" \
        if res.get("steady_s") else ""
    print(f"[{i + 1}/{len(cases)}] {res.get('entry', case['software']):28s} {case['physics']:12s} {case['nd']}-D "
          f"{case['task']:8s} {case.get('feature', case.get('board', '')):18s} {res['status']:13s} {t} "
          f"{res.get('error') or ''}", flush=True)
