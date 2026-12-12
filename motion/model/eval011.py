"""实验 011 的评测：从站到走/跑，起步之前的准备动作（方法见 experiments/011-start-windup.md）。

同一套量法用在真实动捕和模型上，只看身体怎么动，不看指令：
  站定 = 骨盆水平速度连续 0.5 秒低于 0.15 米/秒；起动 = 站定结束的那一帧；
  巡航速度 = 起动后 4 秒内，任意连续 1 秒的速度中位数里最高的一个；到速 = 速度第一次达到巡航的 70%；
  抬脚 = 起动前 1.5 秒之后，任一脚踝水平速度第一次超过 0.5 米/秒（先动的是摆动脚，另一只是支撑脚）；
  前进方向 = 抬脚后 1.5 秒内骨盆的位移方向；参照姿势 = 起动前 1.5–1.2 秒的平均。
用法（在 motion/ 下）: python model/eval011.py --real calib|test
                       python model/eval011.py runs/a runs/b ...      # 每个写 runs/<x>/eval011.json
"""
from __future__ import annotations
import os, sys, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval010 import speeds, plants, _sm, FPS, V_STOP, HOLD
FRAC, FOOT_OFF, PRE, WIN = 0.7, 0.5, 45, 120
SCEN = [("慢走", 0.6, 0), ("走", 1.3, 0), ("跑", 3.5, 1)]
T_ON = np.random.default_rng(11).uniform(3.0, 5.0, 10); AFTER = 6.0


def start_at(A, pv, fv, e):
    """e = 站定结束的帧。返回 None 表示不算一次从站到走/跑。"""
    T = len(A)
    if e < HOLD or T - e < 45: return None
    hi = min(T, e + WIN); med = [np.median(pv[t:t + 30]) for t in range(e, hi - 29)]
    if not med: return None
    cruise = float(max(med))
    if cruise < 0.4: return None
    reach = np.nonzero(pv[e:hi] >= FRAC * cruise)[0]
    if not len(reach): return None
    t70 = e + int(reach[0])
    if (pv[e + 3:t70] < V_STOP).any(): return None                           # 中途又停了
    a = max(e - PRE, 0); off = np.nonzero(fv[a:t70 + 1].max(1) > FOOT_OFF)[0]
    if not len(off): return None
    tf = a + int(off[0])
    if tf - a < 3: return None                                                # 参照期里脚已经在动
    swing = int(np.argmax(fv[tf])); stance = (7, 3)[swing]                    # fv 的列：0 左踝(3)，1 右踝(7)
    r0, r1 = a, min(a + 9, tf)
    ref = A[r0:r1 + 1].mean(0); p0 = ref[0, [0, 2]]
    d = A[min(tf + 45, T - 1), 0, [0, 2]] - A[tf, 0, [0, 2]]
    if np.linalg.norm(d) < 0.2: return None
    fw = d / np.linalg.norm(d)
    to_st = ref[stance, [0, 2]] - p0; to_st -= fw * (to_st @ fw); to_st /= np.linalg.norm(to_st) + 1e-9
    rel = A[:, 0, [0, 2]] - p0; along = rel @ fw; lat = rel @ to_st
    lean = lambda t: np.degrees(np.arctan2((A[t, 12, [0, 2]] - A[t, 0, [0, 2]]) @ fw, A[t, 12, 1] - A[t, 0, 1]))
    lean_all = _sm(np.array([lean(t) for t in range(T)]), 5); lean0 = float(lean_all[r0:r1 + 1].mean())
    c0 = min(t70 + 15, T - 1); c1 = min(c0 + 30, T)
    acc = np.gradient(_sm(pv, 9)) * FPS; t_acc = max(t70 - tf, 1) / FPS
    n, _ = plants(fv, tf, t70 + 1)
    over = float(pv[e:e + 60].max() / max(np.median(pv[e + 60:e + 90]), 1e-6)) if T >= e + 90 and np.median(pv[e + 60:e + 90]) > 0.3 else None      # 起动后 2 秒内的最高速度 ÷ 第 2–3 秒的速度
    return dict(cruise=cruise, lat=float(100 * lat[tf]), lat_peak=float(100 * lat[r0:t70 + 1].max()), back=float(-100 * along[r0:tf + 1].min()),
                v_f=float(pv[tf]), dip=float(100 * (ref[0, 1] - A[r0:t70 + 1, 0, 1].min())), dip_f=float(100 * (ref[0, 1] - A[tf, 0, 1])),
                lean_f=float(lean_all[tf] - lean0), lean_peak=float(lean_all[tf:c0 + 1].max() - np.median(lean_all[c0:c1])), lean_cruise=float(np.median(lean_all[c0:c1]) - lean0),
                t_acc=t_acc, steps=n, swing=swing, dist=float(pv[tf:t70].sum() / FPS), apk=float(acc[tf:t70 + 1].max() / (FRAC * cruise / t_acc)), pre=(tf - e) / FPS, over=over, e=e, tf=tf, t70=t70)


def onsets(pv):
    low = pv < V_STOP; out = []; t = HOLD
    while t < len(pv):
        if not low[t] and low[t - HOLD:t].all(): out.append(t)
        t += 1
    return out


def real(half):
    d = np.load("dataset/locomotion3.npz", allow_pickle=True); P, st, gaits, kind = d["pos"], d["starts"], d["gaits"], d["kind"]; out = []
    for c in range(len(st) - 1):
        if c % 2 != half: continue
        A = P[st[c]:st[c + 1]]
        if len(A) < 90: continue
        pv, fv = speeds(A)
        for e in onsets(pv):
            r = start_at(A, pv, fv, e)
            if r: r.update(clip=c, gait=int(gaits[c]), kind=int(kind[c])); out.append(r)
    return out


MATCH = False      # 实验 016：指定右脚时从左右镜像的站姿和周期开始（只对有“先迈哪只脚”输入的模型起作用）


def model(run):
    import eval001 as E
    S = E.load(run); out = []
    for name, v, g in SCEN:
        for k_, ton in enumerate(T_ON):
            foot = 1.0 if k_ % 2 == 0 else -1.0      # 有“先迈哪只脚”输入的模型：轮流指定左、右；没有这个输入的模型不受影响
            A, cons, roots, dvec = E.rollout(S, float(ton) + AFTER, v, (0, 1), g, 0, t_on=float(ton), lead=foot, start=("mirror" if MATCH and S.get("lead") and foot < 0 else None)); pv, fv = speeds(A); i0 = int(ton * FPS)
            es = [e for e in onsets(pv) if e >= i0 - 5]; r = start_at(A, pv, fv, es[0]) if es else None
            row = dict(scen=name, cmd=v, started=bool(r), before=float(pv[i0 - 30:i0].mean()), end_speed=float(np.median(pv[-30:])))
            if r: row.update(r, lag=(r["tf"] - i0) / FPS, t_cmd=(r["t70"] - i0) / FPS, obey=(bool((r["swing"] == 0) == (foot > 0)) if S.get("lead") else None))
            out.append(row)
    return out


KEYS = [("侧移", "lat"), ("侧移峰", "lat_peak"), ("后移", "back"), ("抬脚时速度", "v_f"), ("抬脚时下沉", "dip_f"), ("最大下沉", "dip"), ("抬脚时前倾", "lean_f"), ("前倾超出巡航", "lean_peak"),
        ("巡航前倾", "lean_cruise"), ("抬脚到到速", "t_acc"), ("步数", "steps"), ("距离", "dist"), ("加速度峰/均", "apk"), ("抬脚早于起动", "pre"), ("冲过头", "over")]


def table(rows, key, groups):
    q = lambda x: "—" if not len(x) else f"{np.median(x):.2f}（{np.percentile(x, 25):.2f}–{np.percentile(x, 75):.2f}；{np.percentile(x, 10):.2f}–{np.percentile(x, 90):.2f}）"
    for name, sel in groups:
        R = [r for r in rows if sel(r)]; S = [r for r in R if r.get("started", True)]
        print(f"{name}: n={len(R)} 起步 {len(S)} | 巡航 {q([r['cruise'] for r in S])}", *(f"| {k} {q([r[f] for r in S if r[f] is not None])}" for k, f in KEYS),
              *(("| 指令到抬脚", q([r["lag"] for r in S]), "| 指令到到速", q([r["t_cmd"] for r in S])) if key == "model" else ()), flush=True)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    BINS = [("巡航 0.4–0.9", lambda r: 0.4 <= r["cruise"] < 0.9), ("巡航 0.9–1.8", lambda r: 0.9 <= r["cruise"] < 1.8), ("巡航 >1.8", lambda r: r["cruise"] >= 1.8)]
    if sys.argv[1] == "--real":
        R = real(0 if sys.argv[2] == "calib" else 1); table(R, "real", [("全部", lambda r: True)] + BINS + [("向前的片段", lambda r: r["kind"] == 0)])
        json.dump(R, open(f"runs/e011_real_{sys.argv[2]}.json", "w"), indent=0)
    else:
        for run in sys.argv[1:]:
            R = model(run); print(run); table(R, "model", [(n, (lambda n: lambda r: r["scen"] == n)(n)) for n, _, _ in SCEN])
            json.dump(R, open(os.path.join(run, "eval011.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=0)
