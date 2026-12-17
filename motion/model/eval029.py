"""实验 029：跑着跳过障碍（可行性）。方法见 experiments/029-running-jump.md。

场景：从站姿起跑到 3.0 米/秒（步态 跑），跑稳后按键；10 次按键时刻错开半个多步伐周期（4.00、4.05 … 4.45 秒）。
按键后由代码按步伐周期安排离地（eval001.rollout 的 jump=dict(run=True)），腾空指令取训练数据的中位数。每次量：
  ok        按键后 1.5 秒内有一段双脚都离地 ≥ 8 帧（0.27 秒；平常跑步的腾空远短于这个）
  extra     按键前 2 秒到按键后 4 秒里，另外还有双脚离地 ≥ 8 帧的次数
  late      实际离地帧 − 代码安排的离地帧
  one_foot  1 = 单脚蹬地（两只脚最后一次着地相差 3 帧以上）
  fl        腾空秒          clear  脚越过的高度：腾空时较低那只脚的最高高度，减去离地前 1 秒里脚的最低高度（米）
  skate     预备开始到落地后 1 秒，贴地的脚（低于 FOOT_H）的水平速度均值（米/秒）
  acc       同一段里关节加速度峰值（米/秒²）
  hip       落地后 0.5–1.5 秒骨盆高度中位 − 离地前 1 秒骨盆高度中位（米；摔倒或蹲着跑会很低）
  speed     落地后 1–2 秒骨盆的水平速度（米/秒）
同一个模型不按键跑同样长，量同样的 skate、acc（按键时刻对应的那一段），作为“平常跑”的对照。

用法（在 motion/ 下）: python model/eval029.py runs/a ...      # 写 runs/<x>/eval029.json
      python model/eval029.py --data                          # 只量训练数据里那 10 次真人跑跳（定线用）
"""
from __future__ import annotations
import sys, os, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as F

FPS = F.FPS; SPEED = 3.0; PRESS = [4.0 + 0.05 * k for k in range(10)]; MIN_FL = 8
KEYS = ["late", "fl", "clear", "skate", "acc", "hip", "speed"]


def clearance(A):
    return np.minimum(A[:, [3, 7], 1] - 0.06, A[:, [4, 8], 1])      # 每只脚最低点（踝减 6 厘米、脚尖取低者）


def runs(m, n):
    out = []; t = 0
    while t < len(m):
        if m[t]:
            s = t
            while t < len(m) and m[t]: t += 1
            if t - s >= n: out.append((s, t))
        else: t += 1
    return out


def acc_of(A):
    acc = np.zeros(len(A)); acc[1:-1] = np.linalg.norm(A[2:] - 2 * A[1:-1] + A[:-2], axis=-1).mean(1) * FPS * FPS; return acc


def skate_of(A, s, e):
    V = np.zeros_like(A); V[1:] = (A[1:] - A[:-1]) * FPS
    feet = A[s:e][:, F.FEET]; hv = np.linalg.norm(V[s:e][:, F.FEET][:, :, [0, 2]], axis=-1); low = feet[:, :, 1] < F.FOOT_H
    return float(hv[low].mean()) if low.any() else None


def measure(A, press, ja=None, o=None):
    T = len(A); y = A[:, 0, 1]; xz = A[:, 0, [0, 2]]; c = clearance(A); air = (c > 0.05).all(1)
    fl = [r for r in runs(air, MIN_FL)]; cand = [r for r in fl if press <= r[0] < press + 45]
    if not cand: return dict(ok=False)
    a, b = cand[0]; o = (a - F.RUN_PREP) if o is None else o
    on = c <= 0.05; last = [max([u for u in range(a) if on[u, k]] or [-99]) for k in (0, 1)]
    ground = float(c[max(a - 30, 0):a].min()); y0 = float(np.median(y[max(a - 30, 0):a]))
    e1 = min(b + 30, T - 1)
    return dict(ok=True, extra=len([r for r in fl if (r[0], r[1]) != (a, b) and press - 60 <= r[0] < press + 120]),
                late=(a - ja) if ja is not None else None, one_foot=int(abs(last[0] - last[1]) > 2), fl=(b - a) / FPS,
                clear=float(c[a:b].min(1).max() - ground), skate=skate_of(A, o, e1), acc=float(acc_of(A)[o:e1 + 1].max()),
                hip=float(np.median(y[min(b + 15, T - 1):min(b + 45, T)]) - y0) if b + 45 <= T else None,
                speed=float(np.linalg.norm(xz[min(b + 60, T - 1)] - xz[min(b + 30, T - 1)]) * FPS / 30) if b + 60 <= T else None)


def summary(rows):
    ok = [r for r in rows if r.get("ok")]; out = dict(n=len(rows), 成功=len(ok), 多跳=sum(1 for r in ok if r["extra"]), 单脚蹬地=sum(r["one_foot"] for r in ok))
    for k in KEYS:
        v = [r[k] for r in ok if r.get(k) is not None]
        out[k] = [round(float(np.percentile(v, p)), 3) for p in (50, 10, 90)] if v else None
    return out


def evaluate(run):
    import eval001 as E, lead as LDM
    from plan import NEW
    LDM.RULES = True; E.PROG_MODE, E.GLIDE_N = "glide", 5
    S = E.load(run); assert S["jump"] and "run" in (S["jstats"] or {}), "这个模型没有跑动中起跳"
    sched = [(0.5, SPEED, (0, 1), 1, 0)]; rows = []; base = []
    for t in PRESS:
        sec = t + 4.0; p = int(round(t * FPS))
        A, _, _, _ = E.rollout(S, sec, sched=sched, plan=NEW, jump=dict(t=t, run=True))
        _, jo, ja, jb = E.rollout.rjinfo; r = measure(A, p, ja, jo); r["press"] = t; r["planned"] = [jo, ja, jb]; rows.append(r)
        B, _, _, _ = E.rollout(S, sec, sched=sched, plan=NEW)      # 不按键：同一段的平常跑
        e1 = min(jb + 30, len(B) - 1); base.append(dict(skate=skate_of(B, jo, e1), acc=float(acc_of(B)[jo:e1 + 1].max()),
                                                        long_air=len([r_ for r_ in runs((clearance(B) > 0.05).all(1), MIN_FL)])))
    s = summary(rows); s["平常跑"] = {k: round(float(np.median([b[k] for b in base])), 3) for k in ("skate", "acc")}; s["平常跑长腾空"] = int(sum(b["long_air"] for b in base))
    print(run, f"成功 {s['成功']}/{s['n']} 多跳 {s['多跳']} 单脚蹬地 {s['单脚蹬地']} |", " | ".join(f"{k} {s[k][0]}" for k in KEYS if s.get(k)), "| 平常跑", s["平常跑"], "长腾空", s["平常跑长腾空"], flush=True)
    idle = {}
    for nm, sc in (("站 20 秒", None), ("走 20 秒", [(1.0, 1.3, (0, 1), 0, 0)]), ("跑 20 秒", [(0.5, SPEED, (0, 1), 1, 0)])):
        A, _, _, _ = E.rollout(S, 20, sched=sc, plan=NEW); idle[nm] = len(runs((clearance(A) > 0.05).all(1), 5 if nm != "跑 20 秒" else MIN_FL))
    print(run, "没按键时的长腾空：", idle, flush=True)
    json.dump(dict(跑动中起跳=s, 每次=rows, 没按键时长腾空=idle, jstats=S["jstats"]), open(os.path.join(run, "eval029.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)


def data():
    d = np.load("dataset/locomotion8.npz"); st = d["starts"]; rows = []
    for i in np.where(d["kind"] == 5)[0]:
        A = d["pos"][st[i]:st[i + 1]].astype(np.float64); o, a, b = (int(v) for v in d["jump_ev"][i])
        r = measure(A, max(o - 2, 0)); r["name"] = str(d["names"][i]); rows.append(r)
        print(r["name"], {k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items() if k != "name"})
    print("真人 10 次：", summary(rows))


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    if sys.argv[1:] == ["--data"]: data()
    else:
        for r in sys.argv[1:]: evaluate(r)
