"""实验 012 的评测：运行时"未来路线"的生成规则，新旧对比（方法见 experiments/012-path-rule.md）。

规则只改指令怎么变成给模型的未来路线，模型不变。量法沿用实验 010（停步）和 011（起步），另加匀速走、跑的速度跟随和脚滑。
注意：实验 012 的结果是在提交 29fd235 的 eval001.py 上跑的。之后规则移到了 plan.py（过去的路线改用计划而不是实际走过的路，
并且总是带预见），这里的"只改快慢""只加预见"两种规则不再能重现。后续的对比见 eval013.py。
用法（在 motion/ 下）: python model/eval012.py runs/a runs/b ...      # 每个写 runs/<x>/eval012.json
"""
from __future__ import annotations
import os, sys, json, functools
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval001 as E, eval010 as S10, eval011 as V, footlock

NEW = dict(up_T=1.1, up_rate=1.5, dn_rate=0.85, dn_T=1.5, look=True)
RULES = {"旧规则": None, "新规则": NEW, "只改快慢": dict(NEW, look=False), "只加预见": dict(up_T=None, up_rate=1.5, dn_rate=4.0, dn_T=None, look=True)}
START = ["lat", "v_f", "dip", "lean_peak", "t_acc", "over", "lag", "t_cmd"]; STOP = ["t", "dist", "steps", "t_cmd", "dist_cmd"]
_orig = E.rollout


def evaluate(run):
    S = E.load(run); out = {}
    med = lambda R, k: (float(np.median([r[k] for r in R if r.get(k) is not None])) if any(r.get(k) is not None for r in R) else None)
    for name, rule in RULES.items():
        E.rollout = functools.partial(_orig, plan=rule); res = {"起步": {}, "停步": {}, "匀速": {}}
        M = V.model(run)
        for sc, v, _ in V.SCEN:
            R = [r for r in M if r["scen"] == sc]; ok = [r for r in R if r["started"]]
            res["起步"][sc] = dict(n=len(R), ok=len(ok), end_dev=float(max(abs(r["end_speed"] / v - 1) for r in R)), **{k: med(ok, k) for k in START})
        M = S10.model(run)
        for sc, v, _ in S10.SCEN:
            R = [r for r in M if r["scen"] == sc]; ok = [r for r in R if r["stopped"]]
            res["停步"][sc] = dict(n=len(R), ok=len(ok), end_speed=float(max(r["end_speed"] for r in R)), **{k: med(ok, k) for k in STOP})
        for sc, v, g in (("走", 1.3, 0), ("跑", 3.5, 1)):
            A, cons, roots, dvec = E.rollout(S, 20, v, (0, 1), g, 0, t_on=1.0); n = len(A); w = slice(n // 2, n)
            res["匀速"][sc] = dict(follow=float((roots[-1, :2] - roots[n // 2, :2]) @ dvec) / ((n - n // 2) / 30) / v, skate=float(footlock.skate(A[w], cons[w])))
        out[name] = res; print(run, name, json.dumps({k: {s: {kk: (round(vv, 2) if isinstance(vv, float) else vv) for kk, vv in d.items()} for s, d in r.items()} for k, r in res.items()}, ensure_ascii=False), flush=True)
    E.rollout = _orig
    json.dump(out, open(os.path.join(run, "eval012.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for run in sys.argv[1:]: evaluate(run)
