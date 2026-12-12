"""实验 016 之后的检查（不训练）：跑的起步里“先动的脚与指定相反”是模型错还是量法错。
量法 A（原来的）：脚踝水平速度先超过 0.5 米/秒的那只脚算先迈。
量法 B：脚踝先离开起始位置 15 厘米的那只脚算先迈（真正迈出去的脚）。

用法（在 motion/ 下）: python model/diag016.py            # 真人数据 + runs/e015_s0..2
"""
from __future__ import annotations
import os, sys, functools
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval010 import speeds
from eval011 import start_at, onsets, T_ON, FPS, PRE
ANK = [3, 7]


def both(A, pv, fv, e):
    r = start_at(A, pv, fv, e)
    if r is None: return None
    a = max(e - PRE, 0); tf = r["tf"]; ref = A[a:min(a + 9, tf) + 1].mean(0)
    d = np.linalg.norm(A[:, ANK][:, :, [0, 2]] - ref[ANK][:, [0, 2]], axis=-1)      # (T,2) 两只脚踝离起始位置的水平距离
    far = [np.nonzero(d[a:, k] > 0.15)[0] for k in (0, 1)]
    if not len(far[0]) or not len(far[1]): return None
    tB = [a + int(f[0]) for f in far]; swB = int(np.argmin(tB)); tfB = min(tB)
    # 按量法 B 的支撑脚重算侧移（在量法 A 的抬脚时刻、以及骨盆横向位移最大的时刻）
    fwv = A[min(tf + 45, len(A) - 1), 0, [0, 2]] - A[tf, 0, [0, 2]]; fwv /= np.linalg.norm(fwv)
    st = ANK[1 - swB]; to = ref[st, [0, 2]] - ref[0, [0, 2]]; to -= fwv * (to @ fwv); to /= np.linalg.norm(to)
    lat = (A[:, 0, [0, 2]] - ref[0, [0, 2]]) @ to
    return dict(swA=r["swing"], swB=swB, latA=r["lat"], latB_at_tfA=100 * float(lat[tf]), latB_peak=100 * float(lat[a:max(tfB, a + 1) + 1].max()), gapAB=(tfB - tf) / FPS,
                peakA=100 * float(np.linalg.norm(A[min(tf, tfB):max(tf, tfB) + 1, ANK[r["swing"]]][:, [0, 2]] - ref[ANK[r["swing"]], [0, 2]], axis=-1).max()), cruise=r["cruise"])


def show(name, R):
    if not R: print(name, "无"); return
    m = lambda k: f"{np.median([r[k] for r in R]):.2f}"
    print(f"{name}: n={len(R)} 两种量法同一只脚 {sum(r['swA'] == r['swB'] for r in R)} | 原侧移 {m('latA')} | 按量法 B 的支撑脚、原抬脚时刻的侧移 {m('latB_at_tfA')}、迈出前的侧移峰 {m('latB_peak')} | B 比 A 晚 {m('gapAB')} 秒 | A 认定的脚在这期间最多离开 {m('peakA')} 厘米", flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    d = np.load("dataset/locomotion3.npz", allow_pickle=True); P, st, gaits, kind = d["pos"], d["starts"], d["gaits"], d["kind"]; R = []
    for c in range(len(st) - 1):
        A = P[st[c]:st[c + 1]]
        if len(A) < 90 or kind[c] != 0: continue
        pv, fv = speeds(A)
        for e in onsets(pv):
            r = both(A, pv, fv, e)
            if r: r["gait"] = int(gaits[c]); R.append(r)
    print("== 真人，向前的起步")
    for nm, sel in (("巡航 <0.9", lambda r: r["cruise"] < 0.9), ("巡航 0.9–1.8", lambda r: 0.9 <= r["cruise"] < 1.8), ("巡航 1.8–2.8", lambda r: 1.8 <= r["cruise"] < 2.8), ("巡航 >2.8", lambda r: r["cruise"] >= 2.8), ("标为跑的片段", lambda r: r["gait"] == 1)):
        show(nm, [r for r in R if sel(r)])
    import eval001 as E, plan as PL
    for s in range(3):
        S = E.load(f"runs/e015_s{s}"); print("== 模型 种子", s)
        for nm, v, g in (("慢走", 0.6, 0), ("走", 1.3, 0), ("跑", 3.5, 1)):
            R = []; obeyB = 0
            for k, ton in enumerate(T_ON):
                foot = 1.0 if k % 2 == 0 else -1.0
                A, *_ = E.rollout(S, float(ton) + 6.0, v, (0, 1), g, 0, t_on=float(ton), lead=foot, start=("mirror" if foot < 0 else None), plan=PL.NEW)
                pv, fv = speeds(A); es = [e for e in onsets(pv) if e >= int(ton * FPS) - 5]; r = both(A, pv, fv, es[0]) if es else None
                if r: R.append(r); obeyB += (r["swB"] == 0) == (foot > 0)
            show(nm, R); print("   按量法 B，迈的脚与指定一致", obeyB, "/", len(R))
