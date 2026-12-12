"""实验 017 的评测：走 → 停 → 站 4 秒 → 再走，量第二次起步（方法见 experiments/017-foot-from-phase.md）。
三种给法：规则（AutoLead，按站定时的周期给脚）、固定给左脚（实验 015 原来的做法）、对照模型没有这个输入。

用法（在 motion/ 下）: python model/eval017.py runs/e015_s0 runs/e002_s0 ...      # 每个写 runs/<x>/eval017.json
"""
from __future__ import annotations
import os, sys, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval001 as E, plan as PL
from lead import AutoLead
from eval010 import speeds
from eval011 import onsets, start_at, FPS
T1 = np.random.default_rng(17).uniform(5.0, 8.0, 10); STAND = 4.0
SCEN = [("慢走", 0.6), ("走", 1.3)]


def one(S, v, t1, lead):
    t2 = float(t1) + STAND; i2 = int(t2 * FPS)
    A, *_ = E.rollout(S, t2 + 6.0, sched=[(1, v, (0, 1), 0, 0), (float(t1), 0.0, (0, 1), 0, 0), (t2, v, (0, 1), 0, 0)], plan=PL.NEW, lead=lead)
    pv, fv = speeds(A); es = [e for e in onsets(pv) if e >= i2 - 5]; r = start_at(A, pv, fv, es[0]) if es else None
    row = dict(t1=float(t1), stood=bool(pv[i2 - 30:i2].max() < 0.15), started=bool(r), end_dev=float(abs(np.median(pv[-30:]) / v - 1)))
    if r: row.update(swing=int(r["swing"]), lat=float(r["lat"]), t_acc=float(r["t_acc"]), lean_peak=float(r["lean_peak"]))
    if isinstance(lead, AutoLead):
        g = np.array(lead.log[:i2]); st = g[i2 - int(STAND * FPS):]; row.update(given=float(g[-1]), flips=int((np.diff(st[st != 0]) != 0).sum()))
        if r: row["obey"] = bool((r["swing"] == 0) == (g[-1] > 0))
    return row


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for run in sys.argv[1:]:
        S = E.load(run); out = {}
        for mode in (("规则", "固定左脚") if S["lead"] else ("无此输入",)):
            for sc, v in SCEN:
                R = [one(S, v, t1, AutoLead() if mode == "规则" else 1.0) for t1 in T1]; ok = [r for r in R if r["started"]]
                out[f"{mode}/{sc}"] = dict(n=len(R), ok=len(ok), stood=sum(r["stood"] for r in R), lat=float(np.median([r["lat"] for r in ok])) if ok else None,
                                           obey=(sum(r["obey"] for r in ok) if mode == "规则" else None), right=(sum(r["given"] < 0 for r in R) if mode == "规则" else None), rows=R)
                d = out[f"{mode}/{sc}"]; print(run, mode, sc, {k: (round(x, 2) if isinstance(x, float) else x) for k, x in d.items() if k != "rows"}, flush=True)
        json.dump(out, open(os.path.join(run, "eval017.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
