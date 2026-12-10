"""实验 010 的评测：从走/跑到停（方法见 experiments/010-stopping.md）。

同一套量法用在真实动捕和模型上，只看身体怎么动，不看指令：
  巡航速度 = 开始减速前 1 秒的骨盆水平速度中位数；
  开始停 = 速度最后一次高于巡航的 70%；停住 = 此后速度第一次连续 0.5 秒低于 0.15 米/秒。
用法（在 motion/ 下）: python model/eval010.py --real calib|test
                       python model/eval010.py runs/a runs/b ...      # 每个写 runs/<x>/eval010.json
"""
from __future__ import annotations
import os, sys, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
FPS = 30
V_STOP, HOLD, FRAC = 0.15, 15, 0.7          # 停住的速度线（米/秒）、要保持的帧数、"开始停"的比例
FOOT_GO, FOOT_STILL = 0.8, 0.25             # 脚在动 / 脚踩住 的速度线（脚踝水平速度，米/秒）
SCEN = [("慢走", 0.6, 0), ("走", 1.3, 0), ("跑", 3.5, 1)]
T_OFF = np.random.default_rng(10).uniform(5.0, 8.0, 10); AFTER = 5.0


def _sm(v, k=5): return np.convolve(np.pad(v, k // 2, mode="edge"), np.ones(k) / k, "valid")


def speeds(A):
    pv = np.linalg.norm(np.gradient(A[:, 0][:, [0, 2]], axis=0), axis=1) * FPS
    fv = np.stack([np.linalg.norm(np.gradient(A[:, j][:, [0, 2]], axis=0), axis=1) * FPS for j in (3, 7)], 1)
    return _sm(pv, 7), np.stack([_sm(fv[:, 0], 3), _sm(fv[:, 1], 3)], 1)


def plants(fv, lo, hi):
    """[lo, hi) 里迈了几步：数每只脚速度的峰（高于 FOOT_GO，是前后 5 帧里最高的，和同一只脚的上一个峰之间速度降到过一半以下）。
    不要求脚踩住不动，所以脚在滑的时候也数得出来。"""
    n = 0; t_last = None
    for f in range(2):
        v = fv[:, f]; prev = None
        for t in range(max(lo, 5), min(hi, len(v) - 5)):
            if v[t] > FOOT_GO and v[t] >= v[t - 5:t + 6].max():
                if prev is not None and v[prev:t].min() > 0.5 * min(v[prev], v[t]): continue
                n += 1; prev = t; t_last = t if t_last is None else max(t_last, t)
    return n, t_last


def stop_at(pv, fv, t_settle):
    """给定"停住"的帧，往回找这一次停步。返回 None 表示不算一次从走/跑到停。"""
    t = t_settle
    while t > 0 and pv[t - 1] < 0.5 * max(pv[max(t - 90, 0):t].max(), 1e-6) + 0.0: t -= 1          # 粗找：回到速度还高的地方
    seg = pv[max(t - 60, 0):t]
    if len(seg) < 30: return None
    cruise = float(np.median(seg[:30]))
    if cruise < 0.4: return None
    above = np.nonzero(pv[:t_settle] > FRAC * cruise)[0]
    if not len(above): return None
    t0 = int(above[-1]); n, tl = plants(fv, t0, t_settle + HOLD)
    after = slice(t_settle + HOLD, t_settle + HOLD + 30)
    return dict(cruise=cruise, t=(t_settle - t0) / FPS, dist=float(pv[t0:t_settle].sum() / FPS), steps=n,
                drift=float(pv[after].mean()) if len(pv[after]) == 30 else None,
                foot_after=float((fv[after].max(1) > FOOT_GO).mean()) if len(pv[after]) == 30 else None, t0=t0, t1=t_settle)


def settles(pv):
    low = pv < V_STOP; out = []; t = HOLD
    while t < len(pv) - HOLD:
        if low[t:t + HOLD].all() and not low[t - 1]: out.append(t); t += HOLD
        else: t += 1
    return out


def real(half):
    d = np.load("dataset/locomotion3.npz", allow_pickle=True); P, st, gaits, kind = d["pos"], d["starts"], d["gaits"], d["kind"]; out = []
    for c in range(len(st) - 1):
        if c % 2 != half: continue
        A = P[st[c]:st[c + 1]]
        if len(A) < 120: continue
        pv, fv = speeds(A)
        for ts in settles(pv):
            r = stop_at(pv, fv, ts)
            if r: r.update(clip=c, gait=int(gaits[c]), kind=int(kind[c])); out.append(r)
    return out


def model(run):
    import eval001 as E
    S = E.load(run); out = []
    for name, v, g in SCEN:
        for toff in T_OFF:
            A, cons, roots, dvec = E.rollout(S, float(toff) + AFTER, v, (0, 1), g, 0, t_on=1.0, t_off=float(toff)); pv, fv = speeds(A); i0 = int(toff * FPS)
            ss = [t for t in settles(pv) if t >= i0]; r = stop_at(pv, fv, ss[0]) if ss else None
            row = dict(scen=name, cmd=v, stopped=bool(r), cruise=float(np.median(pv[i0 - 30:i0])), end_speed=float(pv[-30:].mean()), end_foot=float((fv[-30:].max(1) > FOOT_GO).mean()))
            if r: row.update({k: r[k] for k in ("t", "dist", "steps", "drift", "foot_after")}, lag=(r["t0"] - i0) / FPS, t_cmd=(r["t1"] - i0) / FPS, steps_cmd=plants(fv, i0, r["t1"] + HOLD)[0], dist_cmd=float(pv[i0:r["t1"]].sum() / FPS))
            out.append(row)
    return out


def table(rows, key, groups):
    q = lambda x: "—" if not len(x) else f"{np.median(x):.2f}（{np.percentile(x, 25):.2f}–{np.percentile(x, 75):.2f}；{np.percentile(x, 10):.2f}–{np.percentile(x, 90):.2f}）"
    for name, sel in groups:
        R = [r for r in rows if sel(r)]; S = [r for r in R if r.get("stopped", True)]
        print(f"{name}: n={len(R)} 停住 {len(S)}", "| 用时", q([r["t"] for r in S]), "| 距离", q([r["dist"] for r in S]), "| 步数", q([r["steps"] for r in S]),
              "| 停后漂移", q([r["drift"] for r in S if r["drift"] is not None]), "| 停后脚还在动", q([r["foot_after"] for r in S if r["foot_after"] is not None]),
              *(("| 指令到停住", q([r["t_cmd"] for r in S]), "| 指令后步数", q([r["steps_cmd"] for r in S]), "| 指令后距离", q([r["dist_cmd"] for r in S]), "| 末尾速度", q([r["end_speed"] for r in R])) if key == "model" else ()), flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    BINS = [("巡航 0.4–0.9", lambda r: 0.4 <= r["cruise"] < 0.9), ("巡航 0.9–1.8", lambda r: 0.9 <= r["cruise"] < 1.8), ("巡航 >1.8", lambda r: r["cruise"] >= 1.8)]
    if sys.argv[1] == "--real":
        R = real(0 if sys.argv[2] == "calib" else 1); table(R, "real", [("全部", lambda r: True)] + BINS + [("向前的片段", lambda r: r["kind"] == 0)])
        json.dump(R, open(f"runs/e010_real_{sys.argv[2]}.json", "w"), indent=0)
    else:
        for run in sys.argv[1:]:
            R = model(run); print(run); table(R, "model", [(n, (lambda n: lambda r: r["scen"] == n)(n)) for n, _, _ in SCEN])
            json.dump(R, open(os.path.join(run, "eval010.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)
