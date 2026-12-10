"""实验 006：真人的落脚点是不是跟着"外推重心"走（方法见 006-xcom.md）。

用法（在 motion/ 下）:
  python experiments/006-run.py --calib     # 校准半边（编号偶数的片段）
  python experiments/006-run.py --test      # 留出半边，写 runs/e006_result.json
"""
import sys, json, math
import numpy as np
sys.path.insert(0, "model")
import physcheck as PC

FPS, G = 30.0, 9.81
KIND = ("前", "后", "侧", "原地"); GAIT = ("走", "跑")
PLANT_V = 0.6      # 脚中心水平速度低于这个且贴地，算"踩住"
MIN_RUN = 3        # 踩住至少连续这么多帧才算一次落脚；之前至少这么多帧没踩住
MARGIN = 0.08


def clips():
    d = np.load("dataset/locomotion3.npz", allow_pickle=True); P, st = d["pos"].astype(np.float64), d["starts"]
    return [dict(i=i, P=P[st[i]:st[i + 1]], kind=int(d["kind"][i]), gait=int(d["gaits"][i])) for i in range(len(st) - 1)]


def analyse(c):
    """返回这一段的落脚事件列表，和"双脚踩住站着"的帧上外推重心出界的距离。"""
    P = c["P"]; T = len(P)
    if T < 40: return [], np.zeros(0)
    com = PC._smooth(PC.com(P), 1.0); v = np.zeros((T, 2)); v[1:-1] = (com[2:, [0, 2]] - com[:-2, [0, 2]]) * FPS / 2; v[0], v[-1] = v[1], v[-2]
    h = float(com[:, 1].mean()); w0 = math.sqrt(G / h); xi = com[:, [0, 2]] + v / w0; sp = np.linalg.norm(v, axis=1)
    planted = []; centre = []
    for ank, toe in ((3, 4), (7, 8)):
        ctr = (P[:, ank, [0, 2]] + P[:, toe, [0, 2]]) / 2; fv = np.zeros(T); fv[1:] = np.linalg.norm(np.diff(ctr, axis=0), axis=1) * FPS
        low = (P[:, ank, 1] < 0.13) | (P[:, toe, 1] < 0.08); planted.append(low & (fv < PLANT_V)); centre.append(ctr)
    ev = []
    for f in (0, 1):
        pl = planted[f]; t = MIN_RUN
        while t < T - MIN_RUN - 2:
            if pl[t] and not pl[t - MIN_RUN:t].any() and pl[t:t + MIN_RUN].all():
                foot = centre[f][t:t + MIN_RUN].mean(0); s = sp[t]
                if s > 0.3:
                    u = v[t] / s; n = np.array([u[1], -u[0]]) * (1 if f == 0 else -1); d = foot - com[t, [0, 2]]; x = xi[t] - com[t, [0, 2]]
                    later = sp[t + 20:t + 36]
                    ev.append(dict(kind=c["kind"], gait=c["gait"], speed=float(s), w0=w0, d_par=float(d @ u), d_perp=float(d @ n), x_par=float(x @ u),
                                   b=float((xi[t] - foot) @ u), b_perp=float((foot - xi[t]) @ n),
                                   ratio=float(later.mean() / s) if len(later) == 16 else None,
                                   stop=bool(len(later) == 16 and later.mean() < 0.2), cont=bool(len(later) == 16 and later.mean() > 0.7 * s)))
                t += MIN_RUN
            else: t += 1
    both = planted[0] & planted[1] & (sp < 0.3); out = []
    for t in np.nonzero(both)[0]:
        out.append(max(PC._outside(xi[t], P[t, PC.FEET][:, [0, 2]]) - MARGIN, 0.0))
    return ev, np.array(out)


def r2(x, y):
    x = np.asarray(x); y = np.asarray(y); A = np.stack([x, np.ones_like(x)], 1); k, c0 = np.linalg.lstsq(A, y, rcond=None)[0]
    return float(k), float(c0), float(1 - ((y - A @ [k, c0]) ** 2).sum() / ((y - y.mean()) ** 2).sum())


def summarise(C):
    E = []; S = []
    for c in C:
        ev, st = analyse(c); E += ev; S.append(st)
    S = np.concatenate(S); res = {"落脚次数": len(E), "站立帧数": int(len(S))}
    k, c0, R = r2([e["speed"] for e in E], [e["d_par"] for e in E]); res["全部·落脚前方距离对速度"] = dict(斜率_秒=round(k, 3), 截距_米=round(c0, 3), R2=round(R, 3), 理论斜率上限=round(float(np.mean([1 / e["w0"] for e in E])), 3))
    for key, sel in (("前走", lambda e: e["kind"] == 0 and e["gait"] == 0), ("前跑", lambda e: e["kind"] == 0 and e["gait"] == 1), ("后", lambda e: e["kind"] == 1), ("侧", lambda e: e["kind"] == 2)):
        X = [e for e in E if sel(e)]
        if len(X) > 20:
            k, c0, R = r2([e["speed"] for e in X], [e["d_par"] for e in X]); res[key] = dict(次数=len(X), 斜率_秒=round(k, 3), R2=round(R, 3), b中位=round(float(np.median([e["b"] for e in X])), 3))
    stop = np.array([e["b"] for e in E if e["stop"]]); cont = np.array([e["b"] for e in E if e["cont"]])
    q = lambda a: [round(float(x), 3) for x in np.percentile(a, [10, 25, 50, 75, 90])] if len(a) else None
    res["停步"] = dict(次数=len(stop), b分位_10_25_50_75_90=q(stop), b不超过0_1的比例=round(float((stop <= 0.10).mean()), 3) if len(stop) else None)
    res["继续走"] = dict(次数=len(cont), b分位_10_25_50_75_90=q(cont), b超过0_1的比例=round(float((cont > 0.10).mean()), 3) if len(cont) else None)
    if len(stop) and len(cont):
        thr = np.linspace(-0.3, 0.8, 221); acc = [((stop <= t).mean() + (cont > t).mean()) / 2 for t in thr]; res["按b区分停与走"] = dict(最佳分界_米=round(float(thr[int(np.argmax(acc))]), 3), 平衡正确率=round(float(max(acc)), 3), 分界0_1时=round(float(((stop <= 0.1).mean() + (cont > 0.1).mean()) / 2), 3))
    X = [e for e in E if e["ratio"] is not None]; res["b与之后速度比的相关"] = {"全部": [len(X), round(float(np.corrcoef([e["b"] for e in X], [e["ratio"] for e in X])[0, 1]), 3)]}
    for key, sel in (("前走", lambda e: e["kind"] == 0 and e["gait"] == 0), ("前跑", lambda e: e["kind"] == 0 and e["gait"] == 1), ("后", lambda e: e["kind"] == 1), ("侧", lambda e: e["kind"] == 2)):
        Y = [e for e in X if sel(e)]
        if len(Y) > 20: res["b与之后速度比的相关"][key] = [len(Y), round(float(np.corrcoef([e["b"] for e in Y], [e["ratio"] for e in Y])[0, 1]), 3)]
    lo = [e["ratio"] for e in X if e["b"] <= 0]; hi = [e["ratio"] for e in X if e["b"] > 0.2]; res["之后速度比的中位"] = {"b不超过0": [len(lo), round(float(np.median(lo)), 3)], "b超过0_2": [len(hi), round(float(np.median(hi)), 3)]}
    fw = [e for e in E if e["kind"] == 0 and e["gait"] == 0]; res["前走·侧向余量"] = dict(中位_米=round(float(np.median([e["b_perp"] for e in fw])), 3), 为正的比例=round(float(np.mean([e["b_perp"] > 0 for e in fw])), 3))
    res["站立·外推重心出界"] = dict(在界内的比例=round(float((S == 0).mean()), 4), 出界超过5厘米的比例=round(float((S > 0.05).mean()), 4)) if len(S) else None
    return res


if __name__ == "__main__":
    C = clips(); half = 0 if "--calib" in sys.argv else 1; res = summarise([c for c in C if c["i"] % 2 == half])
    sys.stdout.reconfigure(encoding="utf-8"); print(json.dumps(res, ensure_ascii=False, indent=1))
    json.dump(res, open("runs/e006_calib.json" if half == 0 else "runs/e006_result.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
