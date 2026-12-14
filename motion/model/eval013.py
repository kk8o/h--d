"""实验 013 的评测：修正后的路线规则（plan.py），在起步、停步、匀速、转弯、换方向上新旧对比（方法见 experiments/013-path-rule-all.md）。

用法（在 motion/ 下）: python model/eval013.py runs/a runs/b ...      # 每个写 runs/<x>/eval013.json
"""
from __future__ import annotations
import os, sys, json, functools, math
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval001 as E, eval010 as S10, eval011 as V, evalsuite as ES, generate as G, footlock, plan as PL, features as F

START = ["lat", "v_f", "dip", "lean_peak", "t_acc", "over", "lag", "t_cmd"]; STOP = ["t", "dist", "steps", "t_cmd", "dist_cmd"]
TURN = [s for s in G.SCENARIOS if s[0].startswith(("走，第 5 秒", "绕圈", "蛇形", "走 5 秒", "走 3 秒后跑"))]
# 换方向：身体朝向不变。(时刻, 速度, 移动方向(局部 x 左 z 前), 步态, 方向类)
SWITCH = {"前走→左侧走": [(1, 1.3, (0, 1), 0, 0), (7, 0.4, (1, 0), 0, 2)], "前走→后退": [(1, 1.3, (0, 1), 0, 0), (7, 0.6, (0, -1), 0, 1)],
          "左侧走→前走": [(1, 0.4, (1, 0), 0, 2), (7, 1.3, (0, 1), 0, 0)], "后退→前走": [(1, 0.6, (0, -1), 0, 1), (7, 1.3, (0, 1), 0, 0)],
          "前跑→前走": [(1, 3.5, (0, 1), 1, 0), (8, 1.3, (0, 1), 0, 0)], "前走→前跑": [(1, 1.3, (0, 1), 0, 0), (7, 3.5, (0, 1), 1, 0)]}
_orig = E.rollout


def evaluate(run, fname="eval013.json", rules=(("旧规则", None), ("新规则", PL.NEW))):
    S = E.load(run); out = {}
    med = lambda R, k: (float(np.median([r[k] for r in R if r.get(k) is not None])) if any(r.get(k) is not None for r in R) else None)
    for name, rule in rules:
        E.rollout = functools.partial(_orig, plan=rule); res = {"起步": {}, "停步": {}, "匀速": {}, "转弯": {}, "换方向": {}}
        M = V.model(run)
        for sc, v, _ in V.SCEN:
            R = [r for r in M if r["scen"] == sc]; ok = [r for r in R if r["started"]]
            res["起步"][sc] = dict(n=len(R), ok=len(ok), end_dev=float(max(abs(r["end_speed"] / v - 1) for r in R)), obey=(float(np.mean([r["obey"] for r in ok])) if ok and ok[0].get("obey") is not None else None), **{k: med(ok, k) for k in START})
        M = S10.model(run)
        for sc, v, _ in S10.SCEN:
            R = [r for r in M if r["scen"] == sc]; ok = [r for r in R if r["stopped"]]
            res["停步"][sc] = dict(n=len(R), ok=len(ok), end_speed=float(max(r["end_speed"] for r in R)), **{k: med(ok, k) for k in STOP})
        for sc, v, g in (("走", 1.3, 0), ("跑", 3.5, 1)):
            A, cons, roots, dvec = E.rollout(S, 20, v, (0, 1), g, 0, t_on=1.0); n = len(A); w = slice(n // 2, n)
            res["匀速"][sc] = dict(follow=float((roots[-1, :2] - roots[n // 2, :2]) @ dvec) / ((n - n // 2) / 30) / v, skate=float(footlock.skate(A[w], cons[w])))
        for sc, sched in SWITCH.items():
            A, cons, roots, _ = E.rollout(S, 14, sched=sched); n = len(A); ts, v, mv, g, dc = sched[-1]; i0 = int(ts * 30); w = slice(n - 90, n)
            d = F.to_world(np.array(mv, float)[None], float(roots[0, 2]))[0]; pv = np.linalg.norm(np.gradient(roots[:, :2], axis=0), axis=1) * 30
            along = float((roots[-1, :2] - roots[n - 90, :2]) @ d) / 3.0 / v
            ok_t = [t for t in range(i0, n - 15) if abs(float((roots[t + 15, :2] - roots[t, :2]) @ d) / 0.5 / v - 1) < 0.2]
            res["换方向"][sc] = dict(follow=along, yaw_dev=float(np.degrees(np.abs(roots[:, 2] - roots[0, 2]).max())), skate=float(footlock.skate(A[i0:], cons[i0:])),
                                  settle=(ok_t[0] - i0) / 30 if ok_t else None, pelvis=float(A[w, 0, 1].mean()), min_pelvis=float(A[i0:, 0, 1].min()))
        A, rep = ES.gen(run, list(TURN), ["--plan", "1"] if rule else [])
        for (label, *_), a, r in zip(TURN, A, rep):
            res["转弯"][label] = dict(dev=r["偏离指令路径_米"], skate=r["钉脚前脚滑"], v=r["实际速度"], want=r["期望速度"], pelvis=r["骨盆高度"], min_pelvis=float(a[:, 0, 1].min()))
        out[name] = res; print(run, name, json.dumps({k: {s: {kk: (round(vv, 2) if isinstance(vv, float) else vv) for kk, vv in d.items()} for s, d in r.items()} for k, r in res.items()}, ensure_ascii=False), flush=True)
    E.rollout = _orig
    json.dump(out, open(os.path.join(run, fname), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for run in sys.argv[1:]: evaluate(run)
