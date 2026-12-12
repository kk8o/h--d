import sys, numpy as np
sys.path.insert(0, "model")
import eval001 as E
from eval010 import speeds
from eval011 import onsets, start_at, FPS, T_ON
for s in range(3):
    S = E.load(f"runs/e015_s{s}"); x0 = S["x0"].copy()
    for v, nm in ((1.3, "走"), (0.6, "慢走")):
        for flip in (0, 1):
            S["x0"] = x0.copy()
            if flip: S["x0"][:, -2:] *= -1          # 初始周期加半圈
            for foot in (1.0, -1.0):
                rs = []
                for ton in T_ON[:6]:
                    A, cons, roots, dvec = E.rollout(S, float(ton) + 3.0, v, (0, 1), 0, 0, t_on=float(ton), lead=foot)
                    pv, fv = speeds(A); i0 = int(ton * FPS); es = [e for e in onsets(pv) if e >= i0 - 5]
                    r = start_at(A, pv, fv, es[0]) if es else None
                    if r: rs.append((int(r["swing"]), float(r["lat"])))
                print(s, nm, "周期加半圈" if flip else "原周期", "指定", "左" if foot > 0 else "右", "实际迈左脚次数", sum(1 for a, _ in rs if a == 0), "/", len(rs), "侧移中位", round(float(np.median([b for _, b in rs])), 2), flush=True)
