"""实验 004：校准"像不像"的尺子（方法见 004-physics-ruler.md，写在看到留出数据和假动作的结果之前）。

用法（在 motion/ 下）:
  python experiments/004-run.py --calib     # 只用校准半边定阈值，写 runs/e004_thresholds.json
  python experiments/004-run.py --test      # 用定好的阈值量留出的真实数据和假动作，写 runs/e004_result.json
"""
import sys, os, json, math
import numpy as np
sys.path.insert(0, "model")
import physcheck as PC

WIN = 60
FLOOR = {"拉力": 0.02, "过载": 0.02, "悬空力": 0.02, "摩擦": 0.02, "支撑": 0.01, "脚滑": 0.02, "穿地": 0.005}     # 阈值的下限，防止"真人全是 0"时任何微小的数都算违反
TH = "runs/e004_thresholds.json"


def clips():
    d = np.load("dataset/locomotion3.npz", allow_pickle=True); P, st = d["pos"].astype(np.float64), d["starts"]
    return [dict(i=i, P=P[st[i]:st[i + 1]], kind=int(d["kind"][i]), gait=int(d["gaits"][i])) for i in range(len(st) - 1)]


def windows(c, n=WIN):
    return [c["P"][s:s + n] for s in range(0, len(c["P"]) - n + 1, n)]


def flag(P, th):
    sc = PC.score(P); return [k for k in PC.CHECKS if sc[k] > th[k]], sc


# ---- 假动作：都从留出的真实片段造 ----
def fast2(c): return [w[::2] for w in windows(c, 2 * WIN)]                              # 快放两倍
def slow2(c):                                                                            # 慢放一半（线性插帧）
    out = []
    for w in windows(c, WIN // 2 + 1):
        t = np.arange(WIN) / 2; i = np.floor(t).astype(int); f = (t - i)[:, None, None]; out.append(w[i] * (1 - f) + w[np.minimum(i + 1, len(w) - 1)] * f)
    return out
def glide(c):                                                                            # 整个人额外以 0.5 米/秒横着平移
    out = []
    for w in windows(c):
        w = w.copy(); w[:, :, 0] += (np.arange(WIN) * 0.5 / PC.FPS)[:, None]; out.append(w)
    return out
def lifted(c): return [w + np.array([0, 0.15, 0]) for w in windows(c)]                   # 整个人抬高 15 厘米
def statue(c, dv):                                                                       # 定格成雕像，第 20 帧起被推走（实验 003 的推法）
    out = []
    for w in windows(c):
        t = np.maximum(np.arange(WIN) - 20, 0) / PC.FPS; sh = dv * 0.25 * (1 - np.exp(-t / 0.25)); sh[:20] = 0
        s = np.repeat(w[:1], WIN, 0); s[:, :, 0] += sh[:, None]; out.append(s)
    return out
def tilted(c, deg=15):                                                                   # 定格站姿，以脚踝为轴整个人向前倾，脚不动
    out = []
    for w in windows(c):
        p = w[0].copy(); piv = p[[3, 7]].mean(0); fwd = p[[4, 8]].mean(0) - piv; fwd[1] = 0; fwd /= np.linalg.norm(fwd) + 1e-9
        r = p - piv; a = math.radians(deg); along = r @ fwd; up = r[:, 1]
        q = p.copy(); body = [j for j in range(22) if j not in PC.FEET]
        q[body] = piv + (r - np.outer(along, fwd) - np.outer(up, [0, 1, 0]))[body] + np.outer(along * math.cos(a) + up * math.sin(a), fwd)[body] + np.outer(-along * math.sin(a) + up * math.cos(a), [0, 1, 0])[body]
        out.append(np.repeat(q[None], WIN, 0))
    return out


if __name__ == "__main__":
    C = clips(); calib = [c for c in C if c["i"] % 2 == 0]; held = [c for c in C if c["i"] % 2 == 1]
    if "--calib" in sys.argv:
        S = [PC.score(w) for c in calib for w in windows(c)]
        th = {k: max(float(np.percentile([s[k] for s in S], 99)), FLOOR[k]) for k in PC.CHECKS}
        json.dump(dict(阈值=th, 校准窗口数=len(S), 校准片段数=len(calib),
                       校准分布={k: [round(float(np.percentile([s[k] for s in S], q)), 4) for q in (50, 90, 99, 100)] for k in PC.CHECKS}), open(TH, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print(json.dumps(json.load(open(TH, encoding="utf-8")), ensure_ascii=False, indent=1))
    if "--test" in sys.argv:
        th = json.load(open(TH, encoding="utf-8"))["阈值"]; res = {}
        run_f = [c for c in held if c["kind"] == 0 and c["gait"] == 1]; walk_f = [c for c in held if c["kind"] == 0 and c["gait"] == 0]; idle = [c for c in held if c["kind"] == 3]
        sets = {"真实·留出": [w for c in held for w in windows(c)],
                "假·快放两倍（向前跑）": [w for c in run_f for w in fast2(c)], "假·慢放一半（向前跑）": [w for c in run_f for w in slow2(c)],
                "假·横着滑行（向前走）": [w for c in walk_f for w in glide(c)], "假·抬高 15 厘米（全部）": [w for c in held for w in lifted(c)],
                "假·雕像被推 0.6（原地）": [w for c in idle for w in statue(c, 0.6)], "假·雕像被推 1.0（原地）": [w for c in idle for w in statue(c, 1.0)],
                "假·斜站 15 度（原地）": [w for c in idle for w in tilted(c)]}
        for name, W in sets.items():
            F = [flag(w, th)[0] for w in W]
            res[name] = dict(窗口数=len(W), 判为不合格=round(float(np.mean([bool(f) for f in F])), 4), 各项触发={k: round(float(np.mean([k in f for f in F])), 4) for k in PC.CHECKS})
            print(name, res[name], flush=True)
        by = {}
        for c in held:
            for w in windows(c): by.setdefault((c["kind"], c["gait"]), []).append(bool(flag(w, th)[0]))
        res["真实·留出·分类"] = {f"{('前', '后', '侧', '原地')[k]}·{('走', '跑')[g]}": [len(v), round(float(np.mean(v)), 4)] for (k, g), v in sorted(by.items())}
        print(res["真实·留出·分类"])
        json.dump(res, open("runs/e004_result.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
