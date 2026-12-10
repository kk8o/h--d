"""实验 003 事后查看（不在登记里）：拖脚比例大于 1 是怎么回事——脚是在迈小步，还是在地上来回蹭。
对每次推，量推后 1 秒内：
  有支撑  身体被推走的距离里，有多少是在"至少一只脚踝基本不动（速度低于身体的 25%）"时走的。雕像是 0，正常迈步接近 1
  交替    左右脚踝水平速度的相关。雕像是 1，交替迈步为负
  踝最高  脚踝抬起的最大高度（厘米）
用法（在 motion/ 下）: python experiments/003-posthoc.py
"""
import sys, os, numpy as np
sys.path.insert(0, "model")
import features as F, eval003 as E
from eval001 import PUSH_DIRS, PUSH_T

def look(A, roots, ip):
    W = A[ip:ip + E.WIN + 1]; v = np.linalg.norm(np.diff(W[:, [3, 7]][:, :, [0, 2]], axis=0), axis=-1); rv = np.linalg.norm(np.diff(roots[ip:ip + E.WIN + 1, :2], axis=0), axis=-1)
    sup = float(rv[(v.min(1) < 0.25 * rv)].sum() / (rv.sum() + 1e-9))
    cc = float(np.corrcoef(v[:, 0], v[:, 1])[0, 1]) if v[:, 0].std() > 1e-6 and v[:, 1].std() > 1e-6 else 1.0
    return sup, cc, float(W[:, [3, 7], 1].max() * 100)

for grp in ("e001_old", "e002"):
    for inf in (False, True):
        out = {}
        for s in range(3):
            S = E.load(f"runs/{grp}_s{s}")
            for d, dl in PUSH_DIRS.items():
                for t in PUSH_T[:10]:
                    A, c, r, ip = E.rollout(S, float(t), dl, 1.0, inf); out.setdefault(d, []).append(look(A, r, ip))
        print(grp, "告知" if inf else "不告知", {d: [round(float(np.median([x[k] for x in v])), 2) for k in range(3)] for d, v in out.items()}, flush=True)
