"""实验 016 的评测：起步时让起始的站姿和步伐周期与指定的脚一致（方法见 experiments/016-start-matches-foot.md）。
只重做起步；其余项目不经过这处改动，沿用实验 015 的结果。

用法（在 motion/ 下）: python model/eval016.py runs/e015_s0 ...      # 每个写 runs/<x>/eval016.json
"""
from __future__ import annotations
import os, sys, json, functools
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval001 as E, eval011 as V, plan as PL
from eval013 import START

if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); orig = E.rollout
    med = lambda R, k: (float(np.median([r[k] for r in R if r.get(k) is not None])) if any(r.get(k) is not None for r in R) else None)
    for run in sys.argv[1:]:
        out = {}
        for match in (False, True):
            V.MATCH = match
            for name, rule in (("旧规则", None), ("新规则", PL.NEW)):
                E.rollout = functools.partial(orig, plan=rule); M = V.model(run); res = {}
                for sc, v, _ in V.SCEN:
                    R = [r for r in M if r["scen"] == sc]; ok = [r for r in R if r["started"]]
                    res[sc] = dict(n=len(R), ok=len(ok), end_dev=float(max(abs(r["end_speed"] / v - 1) for r in R)), obey=(float(np.mean([r["obey"] for r in ok])) if ok and ok[0].get("obey") is not None else None),
                                   **{k: med(ok, k) for k in START}, rows=[dict(foot=("左" if i % 2 == 0 else "右"), swing=int(r["swing"]) if r["started"] else None, lat=r.get("lat")) for i, r in enumerate(R)])
                out[("一致" if match else "不改") + "/" + name] = res
                print(run, "一致" if match else "不改", name, {sc: (d["obey"], round(d["lat"], 2), d["ok"]) for sc, d in res.items()}, flush=True)
        E.rollout = orig; V.MATCH = False
        json.dump(out, open(os.path.join(run, "eval016.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
