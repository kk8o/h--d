"""实验 023 的评测：位置由程序定的模型（实验 022 的 3 个种子），指令一变时“滑过去 5 帧”，在没看过的场景上和现在的做法比（方法见 experiments/023-glide-on-unseen.md）。

量法与 eval022.py 相同（skate、acc、pelvis、yaw、con、low、steps、foot_end），只换了场景和时刻；
off 对位置由程序定的模型量的是骨盆离程序位置（不是离正在滑的参照点），对现在的做法仍是离模型自己的根（只作对照，含义不同）。
每个场景把所有指令时刻整体推后 0.1、0.3、0.5、0.7、0.9 秒各跑一次，每项取 5 次的中位数。

用法（在 motion/ 下）: python model/eval023.py runs/a runs/b ...               # 写 runs/<x>/eval023.json；位置由程序定的模型用“滑过去 5 帧”
      python model/eval023.py --shift runs/a ...                            # 位置由程序定的模型改用“一次改完”，写 eval023_shift.json（只报告用）
"""
from __future__ import annotations
import os, sys, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval001 as E, eval010 as S10, lead as LDM, features as F, footlock, plan as PL

FW, RT, BK = (0, 1), (-1, 0), (0, -1)
# (类别, 名字, 总秒数, 指令 [(时刻, 速度, 移动方向, 步态, 方向类)], 量的窗口起、止秒)；速度、方向都和实验 022 的评测不同
SC = [("匀速", "走 0.9", 16, [(1, 0.9, FW, 0, 0)], 8, 16), ("匀速", "快走 1.7", 16, [(1, 1.7, FW, 0, 0)], 8, 16), ("匀速", "跑 2.8", 16, [(1, 2.8, FW, 1, 0)], 8, 16),
      ("起步", "走 0.9", 5, [(1, 0.9, FW, 0, 0)], 1, 4), ("起步", "快走 1.7", 5, [(1, 1.7, FW, 0, 0)], 1, 4), ("起步", "跑 2.8", 6, [(1, 2.8, FW, 1, 0)], 1, 5),
      ("停步", "走 0.9", 10, [(1, 0.9, FW, 0, 0), (6, 0.0, FW, 0, 0)], 6, 9), ("停步", "快走 1.7", 10, [(1, 1.7, FW, 0, 0), (6, 0.0, FW, 0, 0)], 6, 9), ("停步", "跑 2.8", 10, [(1, 2.8, FW, 1, 0), (6, 0.0, FW, 1, 0)], 6, 9),
      ("换方向", "前走→右侧走", 11, [(1, 1.1, FW, 0, 0), (7, 0.5, RT, 0, 2)], 7, 11), ("换方向", "前走→后退", 11, [(1, 1.1, FW, 0, 0), (7, 0.8, BK, 0, 1)], 7, 11),
      ("换方向", "右侧走→前走", 11, [(1, 0.5, RT, 0, 2), (7, 1.1, FW, 0, 0)], 7, 11), ("换方向", "后退→前走", 11, [(1, 0.8, BK, 0, 1), (7, 1.1, FW, 0, 0)], 7, 11),
      ("换方向", "前走→前跑", 11, [(1, 1.1, FW, 0, 0), (7, 2.8, FW, 1, 0)], 7, 11), ("换方向", "前跑→前走", 12, [(1, 2.8, FW, 1, 0), (8, 1.1, FW, 0, 0)], 8, 12)]
RUNNING = {(k, n) for k, n, *_ in SC if "跑" in n}
SHIFTS = (0.1, 0.3, 0.5, 0.7, 0.9)
FH = np.array(F.FOOT_H)
KEYS = ("skate", "acc", "pelvis", "off", "yaw", "con", "low", "steps", "foot_end")


def one(S, sec, sched, t0, t1, dt):
    A, cons, roots, _ = E.rollout(S, sec + dt, sched=[(ts + dt, *r) for ts, *r in sched], plan=PL.NEW); off = E.rollout.offp if S.get("prog") else E.rollout.offs
    a, b = int(round((t0 + dt) * 30)), int(round((t1 + dt) * 30)); w = slice(a, b)
    acc = np.linalg.norm(A[2:] - 2 * A[1:-1] + A[:-2], axis=-1).mean(1) * 900      # acc[k] 对应第 k+1 帧
    v = np.linalg.norm((A[1:, F.FEET] - A[:-1, F.FEET])[..., [0, 2]], axis=-1) * 30; low = A[1:, F.FEET, 1] < FH * 0.6
    _, fv = S10.speeds(A)
    return dict(skate=float(footlock.skate(A[w], cons[w])), acc=float(acc[a - 1:b - 1].max()), pelvis=float(A[w, 0, 1].min()), off=float(off[w].max()),
                yaw=float(np.degrees(np.abs(roots[w, 2] - roots[0, 2]).max())), con=float((cons[w] > 0.5).mean()),
                low=float(v[a:b - 1][low[a:b - 1]].mean()) if low[a:b - 1].any() else None, steps=float(S10.plants(fv, a, b)[0]), foot_end=float(fv[-30:].max()))


def evaluate(run, out):
    S = E.load(run); res = {"程序定位置": bool(S.get("prog")), "接法": (E.PROG_MODE + (str(E.GLIDE_N) if E.PROG_MODE == "glide" else "")) if S.get("prog") else None}
    for kind, name, sec, sched, t0, t1 in SC:
        R = [one(S, sec, sched, t0, t1, dt) for dt in SHIFTS]
        row = {k: (float(np.median([r[k] for r in R if r[k] is not None])) if any(r[k] is not None for r in R) else None) for k in KEYS}
        row["每次"] = {k: [r[k] for r in R] for k in ("skate", "acc", "off", "steps", "foot_end")}
        res.setdefault(kind, {})[name] = row
        print(run, kind, name, {k: (round(v, 3) if v is not None else None) for k, v in row.items() if k != "每次"}, flush=True)
    json.dump(res, open(os.path.join(run, out), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); LDM.RULES = True
    shift = "--shift" in sys.argv
    E.PROG_MODE, E.GLIDE_N = ("shift", 1) if shift else ("glide", 5)
    for run in [x for x in sys.argv[1:] if not x.startswith("--")]: evaluate(run, "eval023_shift.json" if shift else "eval023.json")
