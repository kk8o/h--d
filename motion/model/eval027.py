"""实验 027 的附加评测：模型生成的动作里头的方向（头校正过的数据 vs 没校正的）。方法见 experiments/027-head-fixed-data.md。

量“脖子→头”相对竖直的前倾、侧倾（度，在身体朝向的局部系里；与 data/fix_heads.py 同一个量法）：
  站 10 秒（量 3–10 秒）、走 0.9、快走 1.7、跑 2.8（各 16 秒，量 8–16 秒）、向前跳一次（模型全包，按键到落地后 1 秒）。
每个场景记前倾中位数、侧倾中位数、前倾的帧间四分位距。位置由程序定的模型用“滑过去 5 帧”、两条运行时规则（与实验 024 相同）。
注意：起始姿态取 CMU 5_01（locomotion2，头没校正，前倾约 36°），所以前 3 秒不量。

用法（在 motion/ 下）: python model/eval027.py runs/a runs/b ...      # 写 runs/<x>/eval027.json
"""
from __future__ import annotations
import os, sys, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import eval001 as E, lead as LDM, features as F, plan as PL

FW = (0, 1); H, N = 13, 12
SC = [("站", 10, None, 3, 10), ("走 0.9", 16, [(1, 0.9, FW, 0, 0)], 8, 16), ("快走 1.7", 16, [(1, 1.7, FW, 0, 0)], 8, 16), ("跑 2.8", 16, [(1, 2.8, FW, 1, 0)], 8, 16)]


def head(A):
    fc = F.facing(A); yaw = np.arctan2(fc[:, 0], fc[:, 1]); v = A[:, H] - A[:, N]; l = F.to_local(v[:, [0, 2]], yaw)
    return np.degrees(np.arctan2(l[:, 1], v[:, 1])), np.degrees(np.arctan2(l[:, 0], v[:, 1]))


def stat(f, s): return dict(fwd=float(np.median(f)), side=float(np.median(s)), iqr=float(np.subtract(*np.percentile(f, [75, 25]))))


def evaluate(run):
    S = E.load(run); res = {}
    for name, sec, sched, t0, t1 in SC:
        A, *_ = E.rollout(S, sec, sched=sched, plan=PL.NEW); f, s = head(A); w = slice(int(t0 * 30), int(t1 * 30)); res[name] = stat(f[w], s[w])
    if S.get("jump"):
        A, *_ = E.rollout(S, 6, plan=PL.NEW, jump=dict(t=3.0, d=1.0, air="model")); f, s = head(A); w = slice(90, 90 + int((S["jstats"]["tp"] + S["jstats"]["tf"] + 1.0) * 30)); res["向前跳"] = stat(f[w], s[w])
    for k, v in res.items(): print(run, k, {a: round(b, 1) for a, b in v.items()}, flush=True)
    json.dump(res, open(os.path.join(run, "eval027.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8"); LDM.RULES = True; E.PROG_MODE, E.GLIDE_N = "glide", 5
    for r in sys.argv[1:]: evaluate(r)
