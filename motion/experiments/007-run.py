"""实验 007：沿着时间量"失衡—找回"（方法见 007-balance-in-time.md）。只量真实数据。

用法（在 motion/ 下）:
  python experiments/007-run.py --calib     # 校准半边
  python experiments/007-run.py --test      # 留出半边，写 runs/e007_result.json
"""
import sys, json, math
import numpy as np
sys.path.insert(0, "model")
import physcheck as PC

FPS, G = 30.0, 9.81
PLANT_V, MIN_RUN, MARGIN = 0.6, 3, 0.08
EDGES = [0.3, 1.0, 2.2]; BIN = ("站（<0.3）", "慢（0.3–1.0）", "走（1.0–2.2）", "跑（>2.2）")


def clips():
    d = np.load("dataset/locomotion3.npz", allow_pickle=True); P, st = d["pos"].astype(np.float64), d["starts"]
    return [dict(i=i, P=P[st[i]:st[i + 1]], kind=int(d["kind"][i]), gait=int(d["gaits"][i])) for i in range(len(st) - 1)]


def signals(P):
    """逐帧：重心速度、失衡量 D（外推重心在踩住的脚之外多远，米；没有脚踩住记为无穷）、每只脚是否踩住、落脚帧。"""
    T = len(P); com = PC._smooth(PC.com(P), 1.0); v = np.zeros((T, 2)); v[1:-1] = (com[2:, [0, 2]] - com[:-2, [0, 2]]) * FPS / 2; v[0], v[-1] = v[1], v[-2]
    w0 = math.sqrt(G / float(com[:, 1].mean())); xi = com[:, [0, 2]] + v / w0; sp = np.linalg.norm(v, axis=1)
    planted = []
    for ank, toe in ((3, 4), (7, 8)):
        ctr = (P[:, ank, [0, 2]] + P[:, toe, [0, 2]]) / 2; fv = np.zeros(T); fv[1:] = np.linalg.norm(np.diff(ctr, axis=0), axis=1) * FPS
        planted.append(((P[:, ank, 1] < 0.13) | (P[:, toe, 1] < 0.08)) & (fv < PLANT_V))
    D = np.full(T, np.inf)
    for t in range(T):
        pts = [P[t, j, [0, 2]] for f, (a, b) in enumerate(((3, 4), (7, 8))) if planted[f][t] for j in (a, b)]
        if pts: D[t] = max(PC._outside(xi[t], np.array(pts)) - MARGIN, 0.0)
    strike = np.zeros(T, bool)
    for pl in planted:
        for t in range(MIN_RUN, T - MIN_RUN):
            if pl[t] and not pl[t - MIN_RUN:t].any() and pl[t:t + MIN_RUN].all(): strike[t] = True
    return sp, D, strike, com


def analyse(c):
    P = c["P"]; T = len(P)
    if T < 60: return None
    sp, D, strike, com = signals(P); unb = D > 0; b = np.digitize(sp, EDGES)
    eps = []; t = 0                                   # 失衡段：连续失衡的帧。碰到片段两头的不算
    while t < T:
        if unb[t]:
            e = t
            while e < T and unb[e]: e += 1
            if t > 0 and e < T:
                near = strike[max(e - 3, 0):e + 3].any()                       # 结束的那一刻前后 0.1 秒内有没有落脚
                eps.append(dict(dur=(e - t) / FPS, speed=float(sp[t:e].mean()), by_step=bool(near), kind=c["kind"], gait=c["gait"]))
            t = e
        else: t += 1
    stops = []                                        # 停下来的过程
    s = np.convolve(np.pad(sp, 4, mode="edge"), np.ones(9) / 9, "valid")
    t = 30
    while t < T - 20:
        if s[t] < 0.2 and s[t - 1] >= 0.2 and (s[t:t + 15] < 0.25).all():
            lo = max(t - 90, 0); vp = float(s[lo:t].max())
            if vp >= 0.5:
                t0 = lo + int(np.nonzero(s[lo:t] >= 0.9 * vp)[0][-1])
                if t0 > lo:                                                    # 峰值不在窗口最左端，说明看到了完整的减速
                    stops.append(dict(v0=vp, time=(t - t0) / FPS, steps=int(strike[t0:t + 10].sum()), dist=float(np.linalg.norm(com[t, [0, 2]] - com[t0, [0, 2]])),
                                      unb_frac=float(unb[t0:t].mean()), kind=c["kind"], gait=c["gait"]))
            t += 15
        else: t += 1
    return dict(bin_n=np.bincount(b, minlength=4), bin_unb=np.bincount(b, weights=unb, minlength=4), bin_air=np.bincount(b, weights=np.isinf(D), minlength=4), eps=eps, stops=stops)


def spearman(x, y):
    r = lambda a: np.argsort(np.argsort(a)).astype(float); return float(np.corrcoef(r(np.asarray(x)), r(np.asarray(y)))[0, 1])


def summarise(C):
    n = np.zeros(4); u = np.zeros(4); air = np.zeros(4); E = []; S = []
    for c in C:
        a = analyse(c)
        if a: n += a["bin_n"]; u += a["bin_unb"]; air += a["bin_air"]; E += a["eps"]; S += a["stops"]
    q = lambda a, qs=(50, 90, 95, 99): [round(float(x), 3) for x in np.percentile(a, qs)] if len(a) else None
    res = {"各速度档·失衡时间占比": {BIN[i]: dict(帧数=int(n[i]), 失衡=round(float(u[i] / max(n[i], 1)), 3), 其中两脚都没踩住=round(float(air[i] / max(n[i], 1)), 3)) for i in range(4)}}
    res["失衡段"] = dict(个数=len(E), 时长分位_50_90_95_99=q([e["dur"] for e in E]), 不超过0_5秒的比例=round(float(np.mean([e["dur"] <= 0.5 for e in E])), 4), 以落脚结束的比例=round(float(np.mean([e["by_step"] for e in E])), 4))
    for i in range(4):
        X = [e for e in E if np.digitize(e["speed"], EDGES) == i]
        if len(X) > 20: res["失衡段"][BIN[i]] = dict(个数=len(X), 时长分位_50_90_95_99=q([e["dur"] for e in X]), 以落脚结束的比例=round(float(np.mean([e["by_step"] for e in X])), 3))
    res["停下来"] = dict(次数=len(S))
    if len(S) > 10:
        v0 = [x["v0"] for x in S]
        res["停下来"].update(起始速度分位_10_50_90=q(v0, (10, 50, 90)), 用时分位_10_50_90=q([x["time"] for x in S], (10, 50, 90)), 步数分位_10_50_90=q([x["steps"] for x in S], (10, 50, 90)),
                           距离分位_10_50_90=q([x["dist"] for x in S], (10, 50, 90)), 速度与用时的等级相关=round(spearman(v0, [x["time"] for x in S]), 3), 速度与距离的等级相关=round(spearman(v0, [x["dist"] for x in S]), 3),
                           速度与步数的等级相关=round(spearman(v0, [x["steps"] for x in S]), 3), 减速度分位_10_50_90=q([x["v0"] / x["time"] for x in S], (10, 50, 90)))
        for lo, hi in ((0.5, 0.8), (0.8, 1.2), (1.2, 2.0), (2.0, 9)):
            X = [x for x in S if lo <= x["v0"] < hi]
            if len(X) >= 5: res["停下来"][f"起始速度 {lo}–{hi}"] = dict(次数=len(X), 用时中位=round(float(np.median([x["time"] for x in X])), 2), 步数中位=float(np.median([x["steps"] for x in X])), 距离中位=round(float(np.median([x["dist"] for x in X])), 2),
                                                               用时_10到90=q([x["time"] for x in X], (10, 90)), 距离_10到90=q([x["dist"] for x in X], (10, 90)))
    return res


if __name__ == "__main__":
    C = clips(); half = 0 if "--calib" in sys.argv else 1; res = summarise([c for c in C if c["i"] % 2 == half])
    sys.stdout.reconfigure(encoding="utf-8"); print(json.dumps(res, ensure_ascii=False, indent=None).replace('}, "', '},\n "'))
    json.dump(res, open("runs/e007_calib.json" if half == 0 else "runs/e007_result.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
