"""实验 030：快跑腾空。方法见 experiments/030-fast-run-finetune.md。

2.4、2.5 … 3.2 米/秒各从站姿起跑（步态 跑），量第 5–10 秒稳定跑时“双脚同时离地 > 2 厘米”的帧占比（脚的最低点：踝减 6 厘米、脚尖取低者，与 eval029 相同）。
用 Python 版 rollout（eval001），新路线规则、程序位置滑过去 5 帧、两条运行时规则开，不钉脚，不用速度避开。
另报告：每档实际平均速度、起跑 0.5–3 秒内速度的最高值（过冲）。

用法（在 motion/ 下）: python model/eval030.py runs/a runs/b ...      # 写 runs/<x>/eval030.json
"""
from __future__ import annotations
import sys, os, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as F
from eval029 import clearance

SPEEDS = [round(2.4 + 0.1 * k, 1) for k in range(9)]; FPS = F.FPS


def evaluate(run):
    import eval001 as E, lead as LDM
    from plan import NEW
    LDM.RULES = True; E.PROG_MODE, E.GLIDE_N = "glide", 5
    S = E.load(run); out = {}
    for v in SPEEDS:
        A, _, R, _ = E.rollout(S, 10.0, sched=[(0.5, v, (0, 1), 1, 0)], plan=NEW)
        air = (clearance(A) > 0.02).all(1)
        xz = A[:, 0, [0, 2]]; sp = np.linalg.norm(np.diff(xz, axis=0), axis=1) * FPS; sp = np.convolve(sp, np.ones(15) / 15, "same")
        out[str(v)] = dict(air=round(float(air[5 * FPS:10 * FPS].mean()), 3), speed=round(float(sp[5 * FPS:10 * FPS - 1].mean()), 3),
                           overshoot=round(float(sp[int(0.5 * FPS):3 * FPS].max()), 3))
    lo = min(out[str(v)]["air"] for v in SPEEDS if 2.5 <= v <= 3.1)
    print(run, "腾空占比", " ".join(f"{v}:{out[str(v)]['air']*100:.0f}%" for v in SPEEDS), f"| 2.5–3.1 最低 {lo*100:.0f}%",
          "| 过冲", " ".join(f"{v}:{out[str(v)]['overshoot']:.2f}" for v in (2.4, 2.8, 3.2)), flush=True)
    json.dump(dict(快跑=out, 最低_25_31=lo, 最低_24_32=min(o["air"] for o in out.values())), open(os.path.join(run, "eval030.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for r in sys.argv[1:]: evaluate(r)
