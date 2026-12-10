"""实验 008：真人站着被推之后怎么反应（DeCIMo 数据，方法见 008-pushed-humans.md）。

用法（在 motion/ 下，-I 是因为读的是下载来的数据）:
  python -I experiments/008-run.py --calib     # 编号为偶数的 11 人
  python -I experiments/008-run.py --test      # 编号为奇数的 10 人，写 runs/e008_result.json
"""
import sys, os, json, math, csv
import numpy as np
sys.path.insert(0, "data")
from c3d import read_c3d

ROOT = "data/raw/decimo/x/Push-Recovery-OpenSource"
HZ, G = 200.0, 9.81
MARK = ("HEE", "TOE", "TAR", "TARI")
F_ON = 5.0          # 推力超过这么多牛算开始
MOVE_V = 0.2        # 脚中心速度超过这个算在动（米/秒）
SWING_T, SWING_D = 0.08, 0.03   # 一次迈步：连续动至少这么久，且脚挪了至少这么远
REST_V = 0.10       # 重心速度低于这个算站住


def load(trial, name):
    p = os.path.join(ROOT, trial, "CSV_export", name + ".csv")
    return np.loadtxt(p, delimiter=",", ndmin=2) if os.path.exists(p) else None


def smooth(x, n):
    k = np.ones(n) / n; pad = n // 2
    return np.stack([np.convolve(np.pad(r, pad, mode="edge"), k, "valid")[:len(r)] for r in np.atleast_2d(x)])


def hull(pts):
    p = sorted(map(tuple, pts)); cr = lambda o, a, b: (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]); lo, up = [], []
    for v in p:
        while len(lo) >= 2 and cr(lo[-2], lo[-1], v) <= 0: lo.pop()
        lo.append(v)
    for v in reversed(p):
        while len(up) >= 2 and cr(up[-2], up[-1], v) <= 0: up.pop()
        up.append(v)
    return np.array(lo[:-1] + up[:-1])


def signed_out(p, h):
    """点到凸多边形 h（逆时针）的带符号距离：在外为正，在内为负。"""
    n = len(h); d = 1e9; inside = True
    for i in range(n):
        a, b = h[i], h[(i + 1) % n]; ab = b - a
        if ab[0] * (p[1] - a[1]) - ab[1] * (p[0] - a[0]) < 0: inside = False
        t = np.clip(np.dot(p - a, ab) / (np.dot(ab, ab) + 1e-12), 0, 1); d = min(d, float(np.linalg.norm(p - (a + t * ab))))
    return -d if inside else d


def markers(trial):
    """从原始 C3D 读脚的标记点，换到作者给的重心表格所用的坐标（X 向右，Y 向前，Z 向上，米；原点在起始重心的正下方）。
    换算的方向由少数带标记点表格的试验核对过（误差为 0）；原点没有给，用骨盆四个标记点的中心向后 2.3 厘米来估（同样由那几次试验得出，只有一个人）。"""
    lab, x, rate, units = read_c3d(os.path.join(ROOT, trial, trial.split("/")[1] + ".c3d"))
    if abs(rate - HZ) > 1 or units != "mm" or any(n not in lab for n in ("RFWT", "LFWT", "LBWT", "RBWT")): return None
    pel = np.nanmean([x[:40, lab.index(n)] for n in ("RFWT", "LFWT", "LBWT", "RBWT")], axis=(0, 1)); x0, y0 = pel[0] + 23.0, pel[1]
    out = {}
    for s in "LR":
        out[s] = []
        for m in MARK:
            if s + m in lab:
                a = x[:, lab.index(s + m)]; out[s].append(np.stack([(a[:, 1] - y0) / 1000, -(a[:, 0] - x0) / 1000, a[:, 2] / 1000]))
            else: out[s].append(None)
    return out


def analyse(trial, mass):
    com = load(trial, "COM"); F = load(trial, "ForceSensor"); feet = markers(trial)
    if com is None or F is None or feet is None or any(a is None for s in "LR" for a in feet[s][:2]): return None
    F = F[0]; T = min(com.shape[1], len(F), *[a.shape[1] for s in "LR" for a in feet[s] if a is not None])
    if T < 400 or not np.isfinite(com[:, :T]).all(): return None
    com = com[:, :T]; F = np.abs(F[:T] - np.median(F[:60])); t = np.arange(T) / HZ
    on = np.nonzero(F > F_ON)[0]
    if not len(on) or on[0] < 20: return None
    i0 = int(on[0]); i1 = int(on[-1]); J = float(np.trapezoid(F[i0:i1 + 1], dx=1 / HZ)) if hasattr(np, "trapezoid") else float(np.trapz(F[i0:i1 + 1], dx=1 / HZ))
    c = smooth(com[:2], 11); v = np.gradient(c, 1 / HZ, axis=1); sp = np.linalg.norm(v, axis=0); w0 = math.sqrt(G / float(com[2, :i0].mean())); xi = c + v / w0
    pts0 = np.array([a[:2, :i0].mean(1) for s in "LR" for a in feet[s] if a is not None and np.isfinite(a[:2, :i0]).all()]); h = hull(pts0)
    swings = []
    for s in "LR":
        ms = [a[:2, :T] for a in feet[s] if a is not None and np.isfinite(a[:2, :T]).all()]
        if not ms: return None
        ctr = smooth(np.mean(ms, 0), 7); fv = np.linalg.norm(np.gradient(ctr, 1 / HZ, axis=1), axis=0); mv = fv > MOVE_V; k = i0
        while k < T:
            if mv[k]:
                e = k
                while e < T and mv[e]: e += 1
                if (e - k) / HZ >= SWING_T and np.linalg.norm(ctr[:, min(e, T - 1)] - ctr[:, k]) >= SWING_D: swings.append((k, e, s))
                k = e
            else: k += 1
    swings.sort(); stepped = bool(swings); first = swings[0][0] if stepped else T
    out = np.array([signed_out(xi[:, k], h) for k in range(i0, min(first, T), 2)]) if first > i0 else np.array([-1.0])
    out_all = np.array([signed_out(xi[:, k], h) for k in range(i0, T, 4)])
    moving = np.nonzero(sp[i0:] > REST_V)[0]; settle = (i0 + int(moving[-1])) if len(moving) else i0; settled = settle < T - 40
    d = c[:, -1] - c[:, :i0].mean(1)
    return dict(trial=trial, level=trial.split("/")[1][1], angle=int(trial.split("/")[1][2:].split("_")[0]), cond=trial.split("/")[0].split("_")[1],
                peak=float(F.max()), impulse=J, dv=J / mass, push_dur=(i1 - i0) / HZ, stepped=stepped, n_steps=len(swings),
                delay=(first - i0) / HZ if stepped else None, delay_from_peak=(first - int(np.argmax(F))) / HZ if stepped else None,
                xcom_out_before_step=float(out.max()), xcom_out_any=float(out_all.max()), xcom_pred=J / mass / w0,
                peak_speed=float(sp[i0:].max()), disp=float(np.linalg.norm(d)), settle=(settle - i0) / HZ if settled else None,
                margin0=float(-signed_out(c[:, :i0].mean(1), h)))


def trials(half):
    mass = {r["Pseudo"]: float(r["Mass"]) for r in csv.DictReader(open(os.path.join(ROOT, "Anonymous_Anat_Info.csv"), encoding="utf-8-sig"))}
    out = []
    for s in sorted(os.listdir(ROOT)):
        if not s.startswith("S") or "_" not in s: continue
        sid = s.split("_")[0]
        if int(sid[1:]) % 2 != half: continue
        for tr in sorted(os.listdir(os.path.join(ROOT, s))):
            if os.path.isdir(os.path.join(ROOT, s, tr, "CSV_export")): out.append((s + "/" + tr, mass[sid]))
    return out


def q(a, qs=(10, 50, 90)): return [round(float(x), 3) for x in np.percentile(a, qs)] if len(a) else None
def spearman(x, y):
    r = lambda a: np.argsort(np.argsort(a)).astype(float); return round(float(np.corrcoef(r(np.asarray(x)), r(np.asarray(y)))[0, 1]), 3)


def summarise(R):
    res = {"试验数": len(R), "人数": len({r["trial"].split("_")[0] for r in R})}
    res["推"] = dict(峰值_牛=q([r["peak"] for r in R]), 冲量_牛秒=q([r["impulse"] for r in R]), 冲量除以体重_米每秒=q([r["dv"] for r in R]), 持续_秒=q([r["push_dur"] for r in R]))
    res["迈步的比例"] = {"全部": round(float(np.mean([r["stepped"] for r in R])), 3)}
    for lv in "LMH": X = [r for r in R if r["level"] == lv]; res["迈步的比例"]["力度 " + lv] = [len(X), round(float(np.mean([r["stepped"] for r in X])), 3)] if X else None
    for a in (0, 45, 90, 135, 180): X = [r for r in R if r["angle"] == a]; res["迈步的比例"][f"角度 {a}"] = [len(X), round(float(np.mean([r["stepped"] for r in X])), 3)] if X else None
    for cd in ("NI", "SI"): X = [r for r in R if r["cond"] == cd]; res["迈步的比例"][cd] = [len(X), round(float(np.mean([r["stepped"] for r in X])), 3)]
    S = [r for r in R if r["stepped"]]; N = [r for r in R if not r["stepped"]]
    res["迈步的试验"] = dict(次数=len(S), 推开始到脚动_秒=q([r["delay"] for r in S]), 推力峰值到脚动_秒=q([r["delay_from_peak"] for r in S]), 步数=q([r["n_steps"] for r in S]),
                        步数分布={str(k): int(sum(r["n_steps"] == k for r in S)) for k in sorted({r["n_steps"] for r in S})}, 重心最高速度=q([r["peak_speed"] for r in S]), 最终位移_米=q([r["disp"] for r in S]),
                        站住用时_秒=q([r["settle"] for r in S if r["settle"] is not None]), 记录结束前没站住的=int(sum(r["settle"] is None for r in S)))
    res["没迈步的试验"] = dict(次数=len(N), 重心最高速度=q([r["peak_speed"] for r in N]), 最终位移_米=q([r["disp"] for r in N]), 站住用时_秒=q([r["settle"] for r in N if r["settle"] is not None]),
                         外推重心最远出界_米=q([r["xcom_out_any"] for r in N]), 外推重心始终在脚内的比例=round(float(np.mean([r["xcom_out_any"] <= 0 for r in N])), 3) if N else None)
    res["迈步前外推重心出界_米"] = q([r["xcom_out_before_step"] for r in S]); res["迈步前外推重心已出界的比例"] = round(float(np.mean([r["xcom_out_before_step"] > 0 for r in S])), 3) if S else None
    # 用"外推重心最远出界多少"区分迈步与否
    x = np.array([r["xcom_out_any"] for r in R]); y = np.array([r["stepped"] for r in R])
    if y.any() and (~y).any():
        thr = np.linspace(-0.1, 0.3, 161); acc = [((x[y] > t).mean() + (x[~y] <= t).mean()) / 2 for t in thr]
        res["按外推重心是否出界判断迈步"] = dict(分界0时的平衡正确率=round(float(((x[y] > 0).mean() + (x[~y] <= 0).mean()) / 2), 3), 最佳分界_米=round(float(thr[int(np.argmax(acc))]), 3), 最佳平衡正确率=round(float(max(acc)), 3))
        for key, lab in (("dv", "冲量除以体重"), ("peak", "推力峰值"), ("peak_speed", "重心最高速度")):
            z = np.array([r[key] for r in R]); ths = np.quantile(z, np.linspace(0.02, 0.98, 97)); a2 = [((z[y] > t).mean() + (z[~y] <= t).mean()) / 2 for t in ths]
            res["按" + lab + "判断迈步"] = dict(最佳分界=round(float(ths[int(np.argmax(a2))]), 3), 最佳平衡正确率=round(float(max(a2)), 3))
    res["冲量除以体重与"] = dict(重心最高速度=spearman([r["dv"] for r in R], [r["peak_speed"] for r in R]), 最终位移=spearman([r["dv"] for r in R], [r["disp"] for r in R]), 步数=spearman([r["dv"] for r in R], [r["n_steps"] for r in R]))
    res["重心最高速度除以冲量除以体重"] = q([r["peak_speed"] / r["dv"] for r in R])
    res["重心最高速度与"] = dict(最终位移=spearman([r["peak_speed"] for r in R], [r["disp"] for r in R]), 步数=spearman([r["peak_speed"] for r in R], [r["n_steps"] for r in R]))
    for lo, hi in ((0, 0.2), (0.2, 0.35), (0.35, 0.5), (0.5, 0.7), (0.7, 9)):
        X = [r for r in R if lo <= r["peak_speed"] < hi]
        if len(X) >= 8: res[f"重心最高速度 {lo}–{hi}"] = dict(次数=len(X), 迈步比例=round(float(np.mean([r["stepped"] for r in X])), 2), 步数中位=float(np.median([r["n_steps"] for r in X])), 位移中位=round(float(np.median([r["disp"] for r in X])), 2),
                                                           站住用时中位=round(float(np.median([r["settle"] for r in X if r["settle"] is not None] or [np.nan])), 2), 脚动延迟中位=round(float(np.median([r["delay"] for r in X if r["stepped"]] or [np.nan])), 2))
    lo = [r for r in R if r["peak_speed"] < 0.2]; hi = [r for r in R if r["peak_speed"] > 0.35]
    res["判定用"] = dict(H3_低于0_2迈步=[len(lo), round(float(np.mean([r["stepped"] for r in lo])), 3)], H3_高于0_35迈步=[len(hi), round(float(np.mean([r["stepped"] for r in hi])), 3)],
                      H4_延迟超过0_3秒的比例=round(float(np.mean([r["delay"] > 0.3 for r in S])), 3), H5_一步或两步的比例=round(float(np.mean([r["n_steps"] <= 2 for r in S])), 3))
    return res


if __name__ == "__main__":
    half = 0 if "--calib" in sys.argv else 1; T = trials(half); R = []; bad = 0
    for tr, m in T:
        a = analyse(tr, m)
        if a: R.append(a)
        else: bad += 1
    res = summarise(R); res["读不了或不完整的试验"] = bad
    sys.stdout.reconfigure(encoding="utf-8"); print(json.dumps(res, ensure_ascii=False).replace('}, "', '},\n "').replace('], "', '],\n "'))
    json.dump(res, open("runs/e008_calib.json" if half == 0 else "runs/e008_result.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
