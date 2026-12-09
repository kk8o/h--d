"""对一个训练结果跑完整评测，写入 runs/<run>/eval.json；或把多个结果并排列成表。

用法: python model/evalsuite.py runs/z_h256            # 评测一个
      python model/evalsuite.py --table runs/a runs/b    # 并排列表（只读已有的 eval.json）
"""
from __future__ import annotations
import os, sys, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import generate as G, diagnose as D

FPS = 30


def cadence(A):
    L = D.local(A); a = L[:, 3, 2] - L[:, 7, 2]; a = a - a.mean()
    f = np.abs(np.fft.rfft(a * np.hanning(len(a)), 4096)); fr = np.fft.rfftfreq(4096, 1 / FPS)
    m = (fr > 0.3) & (fr < 4); return float(2 * fr[m][f[m].argmax()])


def gen(run, scenarios, extra=()):
    out = os.path.join(run, "_eval.js")
    G.SCENARIOS = scenarios
    sys.argv = ["g", "--run", run, "--seconds", "40", "--out", out, *extra]
    stdout = sys.stdout; sys.stdout = open(os.devnull, "w")
    try: G.main()
    finally: sys.stdout = stdout
    s = open(out, encoding="utf-8").read(); os.remove(out)
    clips = json.loads(s[s.index("{"):s.rindex("}") + 1])["clips"]
    rep = json.load(open(os.path.join(run, "report.json"), encoding="utf-8"))
    return [np.array(c["frames"], dtype=np.float32).reshape(-1, 22, 3) for c in clips], rep


def evaluate(run):
    base = list(BASE)
    A, rep = gen(run, base)
    name = [s[0] for s in base]; i = lambda key: next(k for k, n in enumerate(name) if n.startswith(key))
    m = lambda key: D.measure(A[i(key)][300:])
    r = {}
    w, s = m("直走"), m("慢走")
    r["直走前倾_度"], r["直走摆臂_厘米"], r["直走步幅_厘米"] = w["前倾角"], w["摆臂幅度"], w["步幅"]
    r["直走末10秒前倾_度"] = D.measure(A[i("直走")][900:])["前倾角"]
    r["慢走步幅_厘米"], r["慢走手脚配合"], r["慢走步频"] = s["步幅"], s["手脚配合"], cadence(A[i("慢走")][300:])
    r["转弯后前倾_度"] = D.measure(A[i("走，第 5 秒")][900:])["前倾角"]
    r["旋钮_后仰4度"], r["旋钮_前倾8度"] = m("体态：后仰")["前倾角"], m("体态：前倾")["前倾角"]
    r["旋钮_摆臂12"], r["旋钮_摆臂45"] = m("体态：小摆臂")["摆臂幅度"], m("体态：大摆臂")["摆臂幅度"]
    r["旋钮_大步步幅"], r["旋钮_碎步步幅"] = m("步频：慢走 0.6 米/秒，大步")["步幅"], m("步频：慢走 0.6 米/秒，碎步")["步幅"]
    walk = [x for x in rep if "跑" not in x["场景"]]
    r["走路脚滑_钉脚前"] = float(np.mean([x["钉脚前脚滑"] for x in walk])); r["走路脚滑_钉脚后"] = float(np.mean([x["着地时脚滑_米每秒"] for x in walk]))
    r["路径偏离_米"] = float(np.mean([x["偏离指令路径_米"] for x in rep]))
    r["速度误差_米每秒"] = float(np.mean([abs(x["实际速度"] - x["期望速度"]) for x in rep]))
    # 第二组：各种跑速，以及停下后的漂移（关掉站定锁才量得到模型本身的漂移）
    stop = lambda v, t0: (lambda t: (v if t < t0 else 0.0, 0.0))
    runs_ = [("跑3.0", lambda t: (1.3 if t < 3 else 3.0, 0.0)), ("跑3.5", lambda t: (1.3 if t < 3 else 3.5, 0.0)), ("跑4.0", lambda t: (1.3 if t < 3 else 4.0, 0.0))]
    stops = [("停", stop(v, t0), t0) for v, t0 in ((0.8, 8), (1.0, 9.3), (1.3, 10.1), (1.6, 11.7), (1.3, 12.4), (1.0, 13.9))]
    stops_run = [("跑停", (lambda t0: lambda t: (1.3 if t < 3 else (3.5 if t < t0 else 0.0), 0.0))(t0), t0) for t0 in (9, 10.3, 11.8, 13.1)]
    B, rep2 = gen(run, runs_ + [s[:2] for s in stops + stops_run], ["--standlock", "0"])
    for k, (nm, _) in enumerate(runs_):
        tail = B[k][-150:]; r[nm + "_踝起伏_厘米"] = float((tail[:, [3, 7], 1].max(0) - tail[:, [3, 7], 1].min(0)).mean() * 100)
        r[nm + "_实际速度"] = float(np.linalg.norm(np.diff(tail[:, 0, [0, 2]], axis=0), axis=1).mean() * FPS)
    r["跑步脚滑_钉脚前"] = float(np.mean([x["钉脚前脚滑"] for x in rep2[:3]])); r["跑步脚滑_钉脚后"] = float(np.mean([x["着地时脚滑_米每秒"] for x in rep2[:3]]))
    drift = []
    for k, (_, _, t0) in enumerate(stops + stops_run):
        a, b = int((t0 + 3) * FPS), int((t0 + 18) * FPS); P = B[len(runs_) + k]
        drift.append(float(np.linalg.norm(P[b, 0, [0, 2]] - P[a, 0, [0, 2]]) / 15 * 100))
    r["站立漂移_中位_厘米每秒"], r["站立漂移_最大_厘米每秒"] = float(np.median(drift)), float(np.max(drift))
    import torch
    ck = torch.load(os.path.join(run, "model.pt"), weights_only=False)
    r["隐藏层"], r["参数_万"] = int(ck["hidden"]), ck["params"] / 1e4
    lg = os.path.join(run, "log.json")
    if os.path.exists(lg): r["验证误差_自接"] = json.load(open(lg))[-1]["val_ar"]
    json.dump(r, open(os.path.join(run, "eval.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return r


def table(runs):
    rows = {os.path.basename(r.rstrip("/\\")): json.load(open(os.path.join(r, "eval.json"), encoding="utf-8")) for r in runs}
    keys = list(next(iter(rows.values())))
    print("指标".ljust(22) + "".join(n.rjust(11) for n in rows))
    for k in keys:
        print(k.ljust(22 - sum(1 for c in k if ord(c) > 127) // 2) + "".join(f"{rows[n].get(k, float('nan')):11.2f}" for n in rows))


BASE = list(G.SCENARIOS)

if __name__ == "__main__":
    if sys.argv[1] == "--table": table(sys.argv[2:])
    else:
        run = sys.argv[1]; r = evaluate(run); print(run, "评测完成")
