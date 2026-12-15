"""实验 024：位置由程序定 + 站着起跳（方法见 experiments/024-program-position-jump.md）。

跳的部分沿用实验 020 的量法（eval020.measure、按键方式、条件），只跑模型的两种做法（engine 腾空时骨盆按抛物线、model 模型全包），另加两个量：
  pen_rel  脚的最低高度减去按键前 0.5 秒里站姿脚的最低高度（米）：实验 020 事后查到模型站着时脚本来就比地面低约 3 厘米，这里只看跳带来的那部分
  total2   从按键到落地后 1.5 秒，骨盆的水平位移（米）：位置由程序定时，这时程序位置正好走完指令的距离
位置由程序定的模型，计划一变时用“滑过去 5 帧”（实验 023）。

用法（在 motion/ 下）: python model/eval024.py runs/a ...      # 写 runs/<x>/eval024.json
走跑的部分用 model/eval023.py（同一套场景和对照）。
"""
from __future__ import annotations
import sys, os, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as F, eval020 as V

FPS = F.FPS
KEYS = V.KEYS + [("脚最低（相对站姿）米", "pen_rel"), ("落地后 1.5 秒总位移 米", "total2")]


def measure(A, o):
    m = V.measure(A, o)
    if not m["ok"]: return m
    air = (V.clearance(A) > 0.05).all(1); a, b = [r for r in V.runs(air, 3) if o <= r[0] < o + 60][0]; e = min(b + 30, len(A) - 1)
    stand = float(A[max(o - 15, 0):o + 1][:, F.FEET, 1].min())
    m["pen_rel"] = float(A[o:e + 1][:, F.FEET, 1].min()) - stand; m["stand_foot"] = stand
    m["total2"] = float(np.linalg.norm(A[min(b + 45, len(A) - 1), 0, [0, 2]] - A[o, 0, [0, 2]]))
    return m


def summary(rows):
    V.KEYS, k0 = KEYS, V.KEYS
    try: return V.summary(rows)
    finally: V.KEYS = k0


def evaluate(run):
    import eval001 as E, lead as LDM
    from plan import NEW
    LDM.RULES = True; E.PROG_MODE, E.GLIDE_N = "glide", 5
    S = E.load(run); assert S["jump"], "这个模型没有跳的输入"
    js = S["jstats"]; res = {"程序定位置": bool(S.get("prog")), "jstats": js, "做法": {}}; P = V.presses()
    for mode in ("engine", "model"):
        res["做法"][mode] = {}
        for name, d, tf, tp, judged in V.COND:
            rows = []
            for sec, sched, t in P:
                A, cons, roots, _ = E.rollout(S, sec, sched=sched, plan=NEW, jump=dict(t=t, tf=tf, tp=tp, d=d, air=mode))
                rows.append(measure(A, int(round(t * FPS))))
            s = summary(rows); s["指令"] = dict(位移=d, 腾空=tf or js["tf"], 预备=tp or js["tp"], 计入判定=judged); res["做法"][mode][name] = s
            print(run, mode, name, f"成功 {s['成功']}/{s['n']} 多跳 {s['多跳了一下']} 没站稳 {s['没站稳']} |", " | ".join(f"{nm.split(' ')[0]} {s[k][0]}" for nm, k in KEYS if s.get(k)), flush=True)
    idle = {}
    for nm, sched in (("站 20 秒", None), ("走 20 秒", [(1.0, 1.3, (0, 1), 0, 0)])):
        A, _, _, _ = E.rollout(S, 20, sched=sched, plan=NEW); idle[nm] = len(V.runs((V.clearance(A) > 0.05).all(1), 5))
    res["没按键时双脚同时离地的次数"] = idle; print(run, "没按键时双脚离地：", idle, flush=True)
    json.dump(res, open(os.path.join(run, "eval024.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for r in sys.argv[1:]: evaluate(r)
