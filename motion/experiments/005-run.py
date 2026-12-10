"""实验 005：第二版尺子（方法见 005-physics-ruler-v2.md）。

用法（在 motion/ 下）:
  python experiments/005-run.py --calib     # 只用校准半边定线，写 runs/e005_thresholds.json，并在校准半边造的假动作上试
  python experiments/005-run.py --test      # 用定好的线量留出的真实数据和假动作，写 runs/e005_result.json
"""
import sys, json, math, importlib.util
import numpy as np
sys.path.insert(0, "model")
import physcheck as PC
spec = importlib.util.spec_from_file_location("e004", "experiments/004-run.py"); R = importlib.util.module_from_spec(spec); spec.loader.exec_module(R)
TH = "runs/e005_thresholds.json"; WIN = R.WIN
FLOOR = [R.FLOOR[k] for k in PC.CHECKS]


def treadmill(c):                                                    # 原地踏步机：去掉身体的水平移动，腿照常走
    out = []
    for w in R.windows(c):
        w = w.copy(); w[:, :, [0, 2]] -= (w[:, 0, [0, 2]] - w[0, 0, [0, 2]])[:, None]; out.append(w)
    return out


def fakes(clips):
    run_f = [c for c in clips if c["kind"] == 0 and c["gait"] == 1]; walk_f = [c for c in clips if c["kind"] == 0 and c["gait"] == 0]; idle = [c for c in clips if c["kind"] == 3]
    return {"假·抬高 15 厘米（全部）": [w for c in clips for w in R.lifted(c)],
            "假·快放两倍（向前跑）": [w for c in run_f for w in R.fast2(c)], "假·慢放一半（向前跑）": [w for c in run_f for w in R.slow2(c)],
            "假·横着滑行（向前走）": [w for c in walk_f for w in R.glide(c)],
            "假·雕像被推 0.6（原地）": [w for c in idle for w in R.statue(c, 0.6)], "假·雕像被推 1.0（原地）": [w for c in idle for w in R.statue(c, 1.0)],
            "假·斜站 15 度（原地）": [w for c in idle for w in R.tilted(c)],
            "新·雕像被推 0.3（原地）": [w for c in idle for w in R.statue(c, 0.3)], "新·斜站 25 度（原地）": [w for c in idle for w in R.tilted(c, 25)],
            "新·原地踏步机（向前走）": [w for c in walk_f for w in treadmill(c)]}


def report(sets, th):
    res = {}
    for name, W in sets.items():
        H = [PC.judge(w, th)[0] for w in W]; keys = sorted({h for hh in H for h in hh})
        res[name] = dict(窗口数=len(W), 判为不合格=round(float(np.mean([bool(h) for h in H])), 4) if W else None, 各项触发={k: round(float(np.mean([k in h for h in H])), 3) for k in keys})
        print(name, res[name], flush=True)
    return res


if __name__ == "__main__":
    C = R.clips(); calib = [c for c in C if c["i"] % 2 == 0]; held = [c for c in C if c["i"] % 2 == 1]
    if "--calib" in sys.argv:
        W = [w for c in calib for w in R.windows(c)]; M = []
        for w in W:
            m, x = PC.measure(w); M.append((np.stack([m[k] for k in PC.CHECKS], 1), np.digitize(x["speed"], PC.SPEED_EDGES)))
        V = np.concatenate([a[2:-2] for a, _ in M]); B = np.concatenate([b[2:-2] for _, b in M])
        bins = [[max(float(np.percentile(V[B == b, j], 99)), FLOOR[j]) for j in range(7)] for b in range(4)]
        mean_th = {k: max(float(np.percentile([a[2:-2, j].mean() for a, _ in M], 99)), FLOOR[j]) for j, k in enumerate(PC.CHECKS)}
        th = {"平均": mean_th, "分档": bins, "峰值线": {k: 1e9 for k in PC.CHECKS}}
        PK = np.array([[PC.judge(w, th)[1][k][1] for k in PC.CHECKS] for w in W])
        th["峰值线"] = {k: max(float(np.percentile(PK[:, j], 99)), 1.0) for j, k in enumerate(PC.CHECKS)}
        th["校准窗口数"] = len(W); th["各档帧数"] = np.bincount(B, minlength=4).tolist()
        json.dump(th, open(TH, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        print({k: round(v, 3) for k, v in th["平均"].items()}); print(np.round(bins, 3)); print({k: round(v, 2) for k, v in th["峰值线"].items()})
        sets = {"真实·校准半边": W}; sets.update(fakes(calib)); res = report(sets, th)
        by = {}
        for c in calib:
            for w in R.windows(c): by.setdefault((c["kind"], c["gait"]), []).append(bool(PC.judge(w, th)[0]))
        res["真实·校准·分类"] = {f"{('前', '后', '侧', '原地')[k]}·{('走', '跑')[g]}": [len(v), round(float(np.mean(v)), 4)] for (k, g), v in sorted(by.items())}; print(res["真实·校准·分类"])
        json.dump(res, open("runs/e005_calib.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    if "--test" in sys.argv:
        th = json.load(open(TH, encoding="utf-8")); sets = {"真实·留出": [w for c in held for w in R.windows(c)]}; sets.update(fakes(held)); res = report(sets, th)
        by = {}
        for c in held:
            for w in R.windows(c): by.setdefault((c["kind"], c["gait"]), []).append(bool(PC.judge(w, th)[0]))
        res["真实·留出·分类"] = {f"{('前', '后', '侧', '原地')[k]}·{('走', '跑')[g]}": [len(v), round(float(np.mean(v)), 4)] for (k, g), v in sorted(by.items())}; print(res["真实·留出·分类"])
        json.dump(res, open("runs/e005_result.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
