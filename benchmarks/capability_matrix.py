"""Capability matrix of every software from the latest capabilities run of each machine.

Reads results/<machine>/capabilities-*.jsonl (the latest file), writes results/<machine>/capabilities.md:
one row per feature (physics, dimension, task, option), one column per software. A cell is
  ok            ran, finite output
  no: <why>     the software does not have the feature (from its adapter or the engine's refusal)
  FAIL: <why>   should run but did not: error, crash, timeout, non-finite output, or a known GPU fault (not run)
Usage: python capability_matrix.py [machine ...]
"""
import glob
import json
import os
import sys

from common import HERE

REFUSALS = ("not implemented", "not supported", "refused", "only")   # engine says "no", not "broke" (any case)


def cell(r):
    st, err = r["status"], (r.get("error") or "")
    if st == "ok":
        return "ok"
    if st == "not supported" or (st == "error" and any(w in err.lower() for w in REFUSALS)):
        return "no: " + err.split(" [")[0].replace("Error: ", "")[:90]
    return f"FAIL ({st}): {err[:90]}"


machines = sys.argv[1:] or sorted(os.listdir(os.path.join(HERE, "results")))
for m in machines:
    files = sorted(glob.glob(os.path.join(HERE, "results", m, "capabilities-*.jsonl")))
    if not files:
        continue
    rows = [json.loads(ln) for ln in open(files[-1])]
    cols = []
    for r in rows:
        # one column per software and precision; the gradient method (-bpt2) is a note, not a column
        name = r["entry"].rsplit("-", 1)[0].replace("-bpt2", "") if "entry" in r else r["software"]
        r["col"] = name
        if name not in cols:
            cols.append(name)
    feats = []
    for r in rows:
        f = (r["physics"], r["nd"], r["task"], r["feature"] if not r["feature"].startswith("FP16") else "FP16")
        r["row"] = f
        if f not in feats:
            feats.append(f)
    # one FP16 row per physics/dimension/task: SeisCL's three modes are columns, deepwave's FP32 is "FP16 0"
    table = {}
    for r in rows:
        table[(r["row"], r["col"])] = cell(r)
    gpu = next((r["gpu"] for r in rows if r.get("gpu")), "?")
    lines = [f"# Capability matrix, {m} ({gpu})", "",
             f"From `{os.path.relpath(files[-1], HERE)}` (`capability_matrix.py`). Small cases "
             f"(2-D 128² × 400 steps, 3-D 64³ × 300 steps); \"ok\" means it ran and the output is finite, "
             f"not that it is right (verification: step 2). SeisCL viscoelastic gradients use back_prop_type 2 "
             f"(type 1 is refused with L > 0); the others type 1.", "",
             "| physics | dim | task | option | " + " | ".join(cols) + " |",
             "|---|---|---|---|" + "---|" * len(cols)]
    for f in feats:
        lines.append(f"| {f[0]} | {f[1]}-D | {f[2]} | {f[3]} | "
                     + " | ".join(table.get((f, c), "") for c in cols) + " |")
    nfail = sum(v.startswith("FAIL") for v in table.values())
    lines += ["", f"{len(rows)} cases: {sum(v == 'ok' for v in table.values())} ok, "
                  f"{sum(v.startswith('no') for v in table.values())} not available, {nfail} FAIL."]
    out = os.path.join(HERE, "results", m, "capabilities.md")
    open(out, "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
