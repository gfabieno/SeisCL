"""The lists of cases of each part of the benchmark, built from parameters.py.

A case is a dict: software, physics, nd, n (total cells per axis), nt, task (forward | gradient), and optional
fp16, bpt (SeisCL back_prop_type), boundary (cpml | cerjan), freesurf (none | image | vacuum), order, reps.
"""
import parameters as P

SOFTWARE = ["seiscl", "deepwave"]


def variants(software):
    """Precision variants of one software: SeisCL has three entries, the others one."""
    return [dict(fp16=k) for k in P.CAP_FP16] if software == "seiscl" else [dict(fp16=0)]


def capabilities():
    """Small cases: does each software run each feature (forward and gradient, 2-D and 3-D)?"""
    out = []
    for sw in SOFTWARE:
        for phys in P.MEDIA:
            for nd in (2, 3):
                n, nt = P.CAP_SIZE[nd]
                for task in P.TASKS:
                    base = dict(software=sw, physics=phys, nd=nd, n=n, nt=nt, task=task, reps=1)
                    for v in variants(sw):
                        out.append(dict(base, **v, feature=f"FP16 {v['fp16']}"))
                    if phys == "elastic":
                        out.append(dict(base, boundary="cerjan", feature="Cerjan layers"))
                        for fs in P.CAP_FREESURF[1:]:
                            out.append(dict(base, freesurf=fs, feature=f"free surface {fs}"))
    return out


def boards():
    """The leaderboard: every standard problem, both tasks, every entry."""
    out = []
    for board, (phys, nd, n, nt) in P.BOARDS.items():
        for task in P.TASKS:
            for sw in SOFTWARE:
                extra = [dict(fp16=0, dw_ckpt=P.DEEPWAVE_CKPT)] if sw == "deepwave" and task == "gradient" else []
                for v in variants(sw) + extra:
                    out.append(dict(software=sw, physics=phys, nd=nd, n=n, nt=nt, task=task, board=board, **v))
    return out


def pilot():
    """Five leaderboard cases, to measure the cost of a full leaderboard run before launching it."""
    pick = [("elastic-2d", "gradient", "seiscl", 0), ("elastic-2d", "gradient", "deepwave", 0),
            ("elastic-3d", "gradient", "seiscl", 0), ("viscoelastic-2d", "gradient", "seiscl", 0),
            ("acoustic-2d", "forward", "deepwave", 0)]
    return [c for c in boards() if (c["board"], c["task"], c["software"], c["fp16"]) in pick
            and not c.get("dw_ckpt")]


PARTS = {"capabilities": capabilities, "pilot": pilot, "boards": boards}
