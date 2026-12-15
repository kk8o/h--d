"""实验 022 的评测：水平位置由程序定的模型，和现在的做法（模型自己输出位移）用同一套指令比（方法见 experiments/022-program-owns-position.md）。

两条运行时规则都打开，新路线规则。15 个场景，每个把所有指令时刻整体推后 0、0.2、0.4、0.6、0.8 秒各跑一次，每项取 5 次的中位数。
每个场景只量“指令之后的一段”（匀速量后一半）：
  skate   模型判着地的脚关节的水平速度（米/秒，钉脚之前）
  acc     全身关节加速度（22 个关节的平均）在这一段里的峰值（米/秒²）
  pelvis  骨盆最低高度（米）
  off     骨盆离参照点的最大水平距离（米）。位置由程序定的模型：参照点是程序位置；现在的做法：模型自己的根（只作对照，含义不同）
  yaw     朝向偏离起始朝向的最大值（度；这些场景的朝向指令都不变）
  con     四个脚关节判为着地的帧所占的比例（防止靠“少报着地”把 skate 做小）
  low     不靠模型判断的贴地脚速度：脚关节低于着地高度线 0.6 倍时的水平速度（米/秒，噪声大，只报告）
  steps   这一段里迈了几步（eval010.plants）；foot_end 最后 1 秒脚踝水平速度的最大值（米/秒）

用法（在 motion/ 下）: python model/eval022.py runs/a runs/b ...      # 每个写 runs/<x>/eval022.json
      python model/eval022.py --full runs/a ...                      # 另外把实验 019 的项目按新规则跑一遍，写 runs/<x>/eval022_full.json（只报告用）
"""
from __future__ import annotations
import os, sys, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval001 as E, eval010 as S10, lead as LDM, features as F, footlock, plan as PL

FW, LF, BK = (0, 1), (1, 0), (0, -1)
# (类别, 名字, 总秒数, 指令 [(时刻, 速度, 移动方向, 步态, 方向类)], 量的窗口起、止秒)
SC = [("匀速", "慢走", 16, [(1, 0.6, FW, 0, 0)], 8, 16), ("匀速", "走", 16, [(1, 1.3, FW, 0, 0)], 8, 16), ("匀速", "跑", 16, [(1, 3.5, FW, 1, 0)], 8, 16),
      ("起步", "慢走", 5, [(1, 0.6, FW, 0, 0)], 1, 4), ("起步", "走", 5, [(1, 1.3, FW, 0, 0)], 1, 4), ("起步", "跑", 6, [(1, 3.5, FW, 1, 0)], 1, 5),
      ("停步", "慢走", 10, [(1, 0.6, FW, 0, 0), (6, 0.0, FW, 0, 0)], 6, 9), ("停步", "走", 10, [(1, 1.3, FW, 0, 0), (6, 0.0, FW, 0, 0)], 6, 9), ("停步", "跑", 10, [(1, 3.5, FW, 1, 0), (6, 0.0, FW, 1, 0)], 6, 9),
      ("换方向", "前走→左侧走", 11, [(1, 1.3, FW, 0, 0), (7, 0.4, LF, 0, 2)], 7, 11), ("换方向", "前走→后退", 11, [(1, 1.3, FW, 0, 0), (7, 0.6, BK, 0, 1)], 7, 11),
      ("换方向", "左侧走→前走", 11, [(1, 0.4, LF, 0, 2), (7, 1.3, FW, 0, 0)], 7, 11), ("换方向", "后退→前走", 11, [(1, 0.6, BK, 0, 1), (7, 1.3, FW, 0, 0)], 7, 11),
      ("换方向", "前走→前跑", 11, [(1, 1.3, FW, 0, 0), (7, 3.5, FW, 1, 0)], 7, 11), ("换方向", "前跑→前走", 12, [(1, 3.5, FW, 1, 0), (8, 1.3, FW, 0, 0)], 8, 12)]
SHIFTS = (0.0, 0.2, 0.4, 0.6, 0.8)
FH = np.array(F.FOOT_H)
OUT = "eval022.json"
KEYS = ("skate", "acc", "pelvis", "off", "yaw", "con", "low", "steps", "foot_end")


def one(S, sec, sched, t0, t1, dt):
    A, cons, roots, _ = E.rollout(S, sec + dt, sched=[(ts + dt, *r) for ts, *r in sched], plan=PL.NEW); off = E.rollout.offs
    a, b = int(round((t0 + dt) * 30)), int(round((t1 + dt) * 30)); w = slice(a, b)
    acc = np.linalg.norm(A[2:] - 2 * A[1:-1] + A[:-2], axis=-1).mean(1) * 900      # acc[k] 对应第 k+1 帧
    v = np.linalg.norm((A[1:, F.FEET] - A[:-1, F.FEET])[..., [0, 2]], axis=-1) * 30; low = A[1:, F.FEET, 1] < FH * 0.6
    _, fv = S10.speeds(A)
    return dict(skate=float(footlock.skate(A[w], cons[w])), acc=float(acc[a - 1:b - 1].max()), pelvis=float(A[w, 0, 1].min()), off=float(off[w].max()),
                yaw=float(np.degrees(np.abs(roots[w, 2] - roots[0, 2]).max())), con=float((cons[w] > 0.5).mean()),
                low=float(v[a:b - 1][low[a:b - 1]].mean()) if low[a:b - 1].any() else None, steps=float(S10.plants(fv, a, b)[0]), foot_end=float(fv[-30:].max()))


def evaluate(run):
    S = E.load(run); res = {"程序定位置": bool(S.get("prog"))}
    for kind, name, sec, sched, t0, t1 in SC:
        R = [one(S, sec, sched, t0, t1, dt) for dt in SHIFTS]
        row = {k: (float(np.median([r[k] for r in R if r[k] is not None])) if any(r[k] is not None for r in R) else None) for k in KEYS}
        row["每次"] = {k: [r[k] for r in R] for k in ("skate", "acc", "off", "steps", "foot_end")}
        res.setdefault(kind, {})[name] = row
        print(run, kind, name, {k: (round(v, 3) if v is not None else None) for k, v in row.items() if k != "每次"}, flush=True)
    json.dump(res, open(os.path.join(run, OUT), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); LDM.RULES = True
    for x in sys.argv[1:]:      # 快速检查：--mode=glide --n=10 / --mode=follow，结果写 eval022_<方式>.json
        if x.startswith("--mode="): E.PROG_MODE = x[7:]
        if x.startswith("--n="): E.GLIDE_N = int(x[4:])
    if E.PROG_MODE != "shift": OUT = f"eval022_{E.PROG_MODE}{E.GLIDE_N if E.PROG_MODE == 'glide' else ''}.json"
    args = [x for x in sys.argv[1:] if not x.startswith("--")]
    if "--full" in sys.argv:
        import eval013
        for run in args: eval013.evaluate(run, "eval022_full.json", rules=(("新规则", PL.NEW),))
    else:
        for run in args: evaluate(run)
