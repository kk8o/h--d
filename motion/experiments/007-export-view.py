"""把真人片段和几种假动作连同尺子的逐帧判定导出给查看页（viewer/contact.html）。
输出 viewer/contact.js（不入库：里面有数据集的动作）。只用校准半边。
用法（在 motion/ 下）: python experiments/007-export-view.py
"""
import sys, json, math, importlib.util
import numpy as np
sys.path.insert(0, "model")
import physcheck as PC
def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
R7 = load("e007", "experiments/007-run.py")
FPS, G = 30.0, 9.81; MAXF = 450
KIND = ("向前", "后退", "侧移", "原地"); GAIT = ("走", "跑")


def frames(P):
    """逐帧：关节、每只脚的状态（0 离地，1 贴地但在动，2 踩住）和速度、落脚、重心、外推重心、是否失衡及出界多远、需要的竖直地面力、速度。量法与 007-run.py 相同。"""
    T = len(P); com = PC._smooth(PC.com(P), 1.0); v = np.zeros((T, 2)); v[1:-1] = (com[2:, [0, 2]] - com[:-2, [0, 2]]) * FPS / 2; v[0], v[-1] = v[1], v[-2]
    w0 = math.sqrt(G / float(com[:, 1].mean())); xi = com[:, [0, 2]] + v / w0
    sp, D, strike, _ = R7.signals(P); m, x = PC.measure(P)
    st = []; fvs = []; strikes = []
    for ank, toe in ((3, 4), (7, 8)):
        ctr = (P[:, ank, [0, 2]] + P[:, toe, [0, 2]]) / 2; fv = np.zeros(T); fv[1:] = np.linalg.norm(np.diff(ctr, axis=0), axis=1) * FPS
        low = (P[:, ank, 1] < 0.13) | (P[:, toe, 1] < 0.08); pl = low & (fv < R7.PLANT_V); st.append(np.where(pl, 2, np.where(low, 1, 0))); fvs.append(fv)
        s = np.zeros(T, bool)
        for t in range(R7.MIN_RUN, T - R7.MIN_RUN):
            if pl[t] and not pl[t - R7.MIN_RUN:t].any() and pl[t:t + R7.MIN_RUN].all(): s[t] = True
        strikes.append(s)
    r = lambda a, n=3: [round(float(q), n) for q in np.asarray(a).ravel()]
    return dict(pos=[r(P[t]) for t in range(T)], foot=[[int(st[0][t]), int(st[1][t])] for t in range(T)], footv=[[round(float(fvs[0][t]), 2), round(float(fvs[1][t]), 2)] for t in range(T)],
                strike=[[int(strikes[0][t]), int(strikes[1][t])] for t in range(T)], com=[r(com[t, [0, 2]]) for t in range(T)], xi=[r(xi[t]) for t in range(T)],
                out=[(-1 if np.isinf(D[t]) else round(float(D[t]), 3)) for t in range(T)], fv=r(x["fv"], 2), speed=r(sp, 2))


def statue(P0, dv, T=120):
    t = np.maximum(np.arange(T) - 30, 0) / FPS; sh = dv * 0.25 * (1 - np.exp(-t / 0.25)); sh[:30] = 0
    s = np.repeat(P0[None], T, 0); s[:, :, 0] += sh[:, None]; return s


if __name__ == "__main__":
    C = [c for c in R7.clips() if c["i"] % 2 == 0]; out = []; seen = {}
    stops = [c for c in C if len(c["P"]) >= 150 and (a := R7.analyse(c)) and len(a["stops"]) >= 1][:4]
    for c in stops: out.append((f"真人·含停步·{KIND[c['kind']]}{GAIT[c['gait']]}·片段 {c['i']}", c["P"][:MAXF]))
    for c in C:
        k = (c["kind"], c["gait"])
        if len(c["P"]) >= 120 and seen.get(k, 0) < 2 and c not in stops:
            seen[k] = seen.get(k, 0) + 1; out.append((f"真人·{KIND[c['kind']]}{GAIT[c['gait']]}·片段 {c['i']}", c["P"][:MAXF]))
    idle = next(c for c in C if c["kind"] == 3); walk = next(c for c in C if c["kind"] == 0 and c["gait"] == 0 and len(c["P"]) >= 150)
    for dv in (0.3, 0.6, 1.0): out.append((f"假·雕像被推 {dv} 米/秒（第 1 秒起）", statue(idle["P"][0], dv)))
    g = walk["P"][:300].copy(); g[:, :, 0] += (np.arange(len(g)) * 0.5 / FPS)[:, None]; out.append(("假·向前走叠加 0.5 米/秒横向滑行", g))
    tm = walk["P"][:300].copy(); tm[:, :, [0, 2]] -= (tm[:, 0, [0, 2]] - tm[0, 0, [0, 2]])[:, None]; out.append(("假·原地踏步机", tm))
    d = np.load("dataset/locomotion3.npz", allow_pickle=True)
    data = dict(fps=FPS, joints=[str(j) for j in d["joint_names"]], parents=[int(p) for p in d["parents"]], plant_v=R7.PLANT_V, margin=R7.MARGIN, clips=[dict(label=n, **frames(P)) for n, P in out])
    open("viewer/contact.js", "w", encoding="utf-8").write("window.CONTACT_DATA=" + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";")
    sys.stdout.reconfigure(encoding="utf-8"); print(len(out), "个片段"); [print(" ", n, len(P)) for n, P in out]
