"""实验 018 的评测：从站定起跑，先按走起步再转跑（方法见 experiments/018-walk-first.md）。
每个模型两种做法：直接跑（原来的）、先走再跑。有“先迈哪只脚”输入的模型左右脚轮流指定，指定右脚时从镜像的起始状态开始（同实验 016）。

用法（在 motion/ 下）: python model/eval018.py runs/e015_s0 runs/e002_s0 ...      # 每个写 runs/<x>/eval018.json
"""
from __future__ import annotations
import os, sys, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval001 as E, plan as PL, footlock
from eval010 import speeds
from eval011 import onsets, start_at, FPS, T_ON, AFTER
V_RUN, V_WALK, WIN = 3.5, 1.3, 120      # WIN：指令后 4 秒，量这一段的脚滑

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    med = lambda R, k: float(np.median([r[k] for r in R if r.get(k) is not None])) if any(r.get(k) is not None for r in R) else None
    for run in sys.argv[1:]:
        S = E.load(run); out = {}
        for mode, wf in (("直接跑", None), ("先走再跑", V_WALK)):
            R = []
            for k, ton in enumerate(T_ON):
                foot = 1.0 if k % 2 == 0 else -1.0; i0 = int(ton * FPS)
                A, cons, roots, dvec = E.rollout(S, float(ton) + AFTER, V_RUN, (0, 1), 1, 0, t_on=float(ton), lead=foot, start=("mirror" if S["lead"] and foot < 0 else None), plan=PL.NEW, walk_first=wf)
                pv, fv = speeds(A); es = [e for e in onsets(pv) if e >= i0 - 5]; r = start_at(A, pv, fv, es[0]) if es else None
                reach = np.nonzero(pv[i0:] >= 0.9 * V_RUN)[0]
                row = dict(started=bool(r), end_dev=float(abs(np.median(pv[-30:]) / V_RUN - 1)), skate=float(footlock.skate(A[i0:i0 + WIN], cons[i0:i0 + WIN])), t90=(float(reach[0] / FPS) if len(reach) else None),
                           dist4=float((roots[i0 + WIN, :2] - roots[i0, :2]) @ dvec))
                if r: row.update(lat=float(r["lat"]), swing=int(r["swing"]), lag=(r["tf"] - i0) / FPS, t_cmd=(r["t70"] - i0) / FPS, lean_peak=float(r["lean_peak"]), over=r["over"], obey=(bool((r["swing"] == 0) == (foot > 0)) if S["lead"] else None))
                R.append(row)
            ok = [r for r in R if r["started"]]
            out[mode] = dict(n=len(R), ok=len(ok), end_dev=float(max(r["end_dev"] for r in R)), obey=(sum(r["obey"] for r in ok) if S["lead"] else None), **{k: med(R, k) for k in ("lat", "skate", "t90", "t_cmd", "lag", "dist4", "lean_peak", "over")}, rows=R)
            print(run, mode, {k: (round(x, 2) if isinstance(x, float) else x) for k, x in out[mode].items() if k != "rows"}, flush=True)
        json.dump(out, open(os.path.join(run, "eval018.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
