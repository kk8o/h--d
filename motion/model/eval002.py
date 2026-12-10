"""实验 002 的评测（方法见 experiments/002-smooth-control.md，写在看到任何结果之前）。

四个新动作场景与 eval001 相同（同样的路线、速度、时长），多量一项两脚左右间距；
合格线改为"不比同一个模型向前走/跑差 25% 以上"。需要先有 runs/<x>/eval.json（evalsuite 的输出）。

用法（在 motion/ 下）: python model/eval002.py runs/a runs/b ...      # 每个写 runs/<x>/eval002.json
"""
from __future__ import annotations
import os, sys, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as F, eval001 as E, footlock


def evaluate(run):
    S = E.load(run); suite = json.load(open(os.path.join(run, "eval.json"), encoding="utf-8"))
    fwd = {0: suite["走路脚滑_钉脚前"], 1: suite["跑步脚滑_钉脚前"]}; res = {}
    for name, speed, move, gait, dc in E.SKILLS:
        A, cons, roots, dvec = E.rollout(S, 20, speed, move, gait, dc, t_on=1.0)
        n = len(A); w = slice(n // 2, n)
        along = float((roots[-1, :2] - roots[n // 2, :2]) @ dvec) / ((n - n // 2) / F.FPS)
        loc = F.to_local(A[w][:, [3, 7]][:, :, [0, 2]] - A[w][:, :1, [0, 2]], roots[w, 2][:, None]); dx = loc[:, 0, 0] - loc[:, 1, 0]
        r = dict(速度跟随=round(along / speed, 2), 朝向最大偏转_度=round(float(np.degrees(np.abs(roots[:, 2] - roots[0, 2]).max())), 1),
                 脚滑=round(footlock.skate(A[w], cons[w]), 3), 同模型向前的脚滑=round(fwd[gait], 3), 骨盆高度=round(float(A[w, 0, 1].mean()), 3),
                 脚间距_95=round(float(np.percentile(dx, 95)), 3), 脚间距_5=round(float(np.percentile(dx, 5)), 3))
        r["合格"] = bool(0.8 <= r["速度跟随"] <= 1.2 and r["朝向最大偏转_度"] < 20 and r["脚滑"] <= 1.25 * fwd[gait] and 0.93 <= r["骨盆高度"] <= 1.03)
        res[name] = r
    res["四个场景全部合格"] = all(v["合格"] for v in res.values())
    json.dump(res, open(os.path.join(run, "eval002.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(run, "完成", flush=True)


if __name__ == "__main__":
    for run in sys.argv[1:]: evaluate(run)
