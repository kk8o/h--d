"""实验 028：走跑模型冻结 + 跳分支（方法见 experiments/028-jump-branch.md）。

两样新量（跳本身沿用 model/eval024.py，走跑不用再量）：
  I 底座不变：没按跳的 4 个场景（站 10 秒、走 1.3 后停、跑 2.8 再转右侧走、后退走），本实验的模型与它的底座（实验 022 同一种子）逐位相同
  T 衔接：分支在按键那一帧接上、在落地后 0.5 秒（指令的落地帧 + 15）那一帧撤下。量这两处前后 3 帧里关节加速度（关节平均，同 eval020）的峰值，
    每个条件 10 次按键取中位数。按键方式、条件与 eval024 相同。

用法（在 motion/ 下）: python model/eval028.py runs/a ...      # 写 runs/<x>/eval028.json；对照模型（没有分支）也能量 T，I 跳过
"""
from __future__ import annotations
import sys, os, json
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as F, eval020 as V

FPS = F.FPS
IDLE = [("站 10 秒", 10, None), ("走 1.3 后停", 12, [(1.0, 1.3, (0, 1), 0, 0), (7.0, 0.0, (0, 1), 0, 0)]),
        ("跑 2.8 再转右侧走", 12, [(1.0, 2.8, (0, 1), 1, 0), (6.0, 0.9, (1, 0), 0, 2)]), ("后退走", 8, [(1.0, 0.8, (0, -1), 0, 1)])]


def acc_curve(A):
    acc = np.zeros(len(A)); acc[1:-1] = np.linalg.norm(A[2:] - 2 * A[1:-1] + A[:-2], axis=-1).mean(1) * FPS * FPS; return acc


def evaluate(run):
    import eval001 as E, lead as LDM
    from plan import NEW
    LDM.RULES = True; E.PROG_MODE, E.GLIDE_N = "glide", 5
    ck = torch.load(os.path.join(run, "model.pt"), weights_only=False); res = {}
    if ck.get("branch_of"):
        Sb = E.load(ck["branch_of"]); base = [E.rollout(Sb, s, sched=sc, plan=NEW)[:3] for _, s, sc in IDLE]
        S = E.load(run); mine = [E.rollout(S, s, sched=sc, plan=NEW)[:3] for _, s, sc in IDLE]
        res["I"] = {nm: dict(逐位相同=bool(all(np.array_equal(x, y) for x, y in zip(a, b))), 最大相差=float(max(np.abs(x - y).max() for x, y in zip(a, b))))
                    for (nm, _, _), a, b in zip(IDLE, base, mine)}
        res["底座"] = ck["branch_of"]; print(run, "I:", {k: v["逐位相同"] for k, v in res["I"].items()}, flush=True)
    S = E.load(run); js = S["jstats"]; P = V.presses(); res["T"] = {}
    for mode in ("engine", "model"):
        res["T"][mode] = {}
        for name, d, tf, tp, judged in V.COND:
            if not judged: continue
            on_, off_ = [], []
            for sec, sched, t in P:
                A, cons, roots, _ = E.rollout(S, sec, sched=sched, plan=NEW, jump=dict(t=t, tf=tf, tp=tp, d=d, air=mode))
                jo = int(round(t * FPS)); ja = jo + int(round((tp or js["tp"]) * FPS)); jb = ja + int(round((tf or js["tf"]) * FPS)); ac = acc_curve(A)
                w = lambda k: float(ac[max(k - 3, 1):min(k + 4, len(A) - 1)].max())
                on_.append(w(jo)); off_.append(w(jb + F.JUMP_REC + 1))      # frames[i] 是第 i 步的输出：分支在第 jo 步接上，第 jb+16 步起撤下
            res["T"][mode][name] = dict(按键=round(float(np.median(on_)), 3), 撤下=round(float(np.median(off_)), 3), 按键各次=[round(v, 2) for v in on_], 撤下各次=[round(v, 2) for v in off_])
            print(run, mode, name, "T 按键", res["T"][mode][name]["按键"], "撤下", res["T"][mode][name]["撤下"], flush=True)
    json.dump(res, open(os.path.join(run, "eval028.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for r in sys.argv[1:]: evaluate(r)
