"""实验 009：拿真人被推的参照（实验 008）去量模型。方法见 experiments/009-model-vs-pushed-humans.md。

模型没有力的概念。这里把"被推"翻译成一个短暂的移动指令：站着，某一刻起要求身体朝某个方向挪一下再停住，
身体怎么动完全由模型自己生成（不像实验 003 那样由程序强加位移）。然后用和量真人时相同的定义去量。

用法（在 motion/ 下）: python model/eval009.py runs/e002_s1 ...      # 每个写 runs/<x>/eval009.json
"""
from __future__ import annotations
import os, sys, json, math
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as F
import physcheck as PC
from generate import NF, TAU, W_POS, W_DIR
from eval001 import load, PUSH_DIRS

T_UP, T_DOWN = 0.6, 0.9                    # 指令速度：0.6 秒升到峰值，0.9 秒降回 0（半个余弦）。位移 = 峰值 × 0.75 秒
PEAKS = (0.15, 0.25, 0.4, 0.6, 0.8)        # 指令的峰值速度（米/秒）
TIMES = np.random.default_rng(9).uniform(4.0, 8.0, 10)
DC = {"前": 0, "后": 1, "左": 2, "右": 2}
MOVE_V, SWING_T, SWING_D, REST_V = 0.2, 0.08, 0.03, 0.10      # 与实验 008 量真人时相同
AFTER = 4.0                                # 指令开始后再生成这么多秒


def v_cmd(t, vpk):
    if t <= 0: return 0.0
    if t < T_UP: return vpk * 0.5 * (1 - math.cos(math.pi * t / T_UP))
    if t < T_UP + T_DOWN: return vpk * 0.5 * (1 + math.cos(math.pi * (t - T_UP) / T_DOWN))
    return 0.0


def displ(t0, t1, vpk, n=24):
    """指令速度在 [t0, t1] 上的积分。"""
    s = np.linspace(t0, t1, n + 1); v = np.array([v_cmd(x, vpk) for x in s]); return float(((v[1:] + v[:-1]) / 2 * np.diff(s)).sum())


def rollout(S, t_push, dname, vpk):
    net, parents, canon = S["net"], S["parents"], S["canon"]
    PS = slice(F.D_TRAJ, F.D_TRAJ + F.D_POSE); t0 = 20
    root = S["r0"][t0].copy(); yaw = yaw0 = float(S["y0"][t0])
    hist = [(S["r0"][k].copy(), float(S["y0"][k])) for k in range(t0 - 15, t0 + 1)]
    pose = S["x0"][t0, PS].copy(); h = None; fut_pred = None
    phase = math.atan2(float(S["x0"][t0, -2]), float(S["x0"][t0, -1]))
    ip = int(t_push * F.FPS); dl = np.array(PUSH_DIRS[dname], float); dc = DC[dname]; frames = []
    for i in range(ip + int(AFTER * F.FPS)):
        t = (i - ip) / F.FPS; sp = v_cmd(t, vpk); dw = F.to_world(dl[None], yaw0)[0]
        past_p = np.stack([F.to_local(hist[o - 1][0] - root, yaw) for o in F.PAST])
        past_d = np.stack([[math.sin(hist[o - 1][1] - yaw), math.cos(hist[o - 1][1] - yaw)] for o in F.PAST])
        # 推到来之前指令是"站着不动"，模型看不到将要发生的事；到来那一刻起才给出之后的路线
        fp = F.to_local(np.array([dw * displ(t, t + tau, vpk) for tau in TAU]), yaw) if t >= 0 else np.zeros((NF, 2)); cad = S["cad_of"](sp, 0, dc if sp > 1e-6 else 0)
        fd = np.tile([math.sin(yaw0 - yaw), math.cos(yaw0 - yaw)], (NF, 1))
        if fut_pred is not None:
            pp, pd = fut_pred[:, :2], fut_pred[:, 2:]
            fp = pp + (fp - pp) * W_POS[:, None]; fd = pd + (fd - pd) * W_DIR[:, None]
            fd /= np.linalg.norm(fd, axis=1, keepdims=True) + 1e-8
        traj = np.concatenate([np.concatenate([past_p, fp]), np.concatenate([past_d, fd])], 1).reshape(-1)
        x = (np.concatenate([traj, pose, [0.0], S["z"], [cad], [math.sin(phase), math.cos(phase)]]).astype(np.float32) - S["xm"]) / S["xs"]
        with torch.no_grad():
            o, h = net.step(torch.from_numpy(x)[None], h)
        y = o[0].numpy() * S["ys"] + S["ym"]
        pose = y[:F.D_POSE]; dr = y[F.D_POSE:F.D_POSE + 3]
        fut_pred = y[F.D_POSE + 7:F.D_POSE + 7 + NF * 4].reshape(NF, 4)
        phase += float(np.clip(y[-1], 0.0, 0.6))
        root = root + F.to_world(dr[:2], yaw); yaw = yaw + float(dr[2])
        hist.append((root.copy(), yaw)); hist = hist[-16:]
        lp = F.project(pose[:F.N_J * 3].reshape(F.N_J, 3), parents, canon)
        pose = np.concatenate([lp.reshape(-1), pose[F.N_J * 3:]])
        wxz = F.to_world(lp[:, [0, 2]], yaw)
        frames.append(np.stack([wxz[:, 0] + root[0], lp[:, 1], wxz[:, 1] + root[1]], 1))
    return np.array(frames), ip


def measure(A, ip):
    """和实验 008 量真人时相同的定义，帧率是 30。A: (T, 22, 3)。"""
    T = len(A); fps = F.FPS; com = PC._smooth(PC.com(A), 1.0)[:, [0, 2]]; v = np.gradient(com, 1 / fps, axis=0); sp = np.linalg.norm(v, axis=1)
    w0 = math.sqrt(9.81 / float(PC.com(A[:ip])[:, 1].mean())); xi = com + v / w0
    swings = []; base_sp = float(sp[ip - 60:ip].max())
    for ank, toe in ((3, 4), (7, 8)):
        ctr = (A[:, ank, [0, 2]] + A[:, toe, [0, 2]]) / 2; fv = np.zeros(T); fv[1:] = np.linalg.norm(np.diff(ctr, axis=0), axis=1) * fps; mv = fv > MOVE_V; k = ip
        h0 = float(np.median(A[ip - 30:ip, ank, 1]))
        while k < T:
            if mv[k]:
                e = k
                while e < T and mv[e]: e += 1
                if (e - k) / fps >= SWING_T and np.linalg.norm(ctr[min(e, T - 1)] - ctr[k]) >= SWING_D:
                    swings.append((k, e, float(A[k:e + 1, ank, 1].max() - h0), float(min(A[k:e + 1, ank, 1].max(), A[k:e + 1, toe, 1].max()))))
                k = e
            else: k += 1
    swings.sort(); stepped = bool(swings); first = swings[0][0] if stepped else T
    moving = np.nonzero(sp[ip:] > REST_V)[0]; settle = ip + int(moving[-1]) if len(moving) else ip
    pts = A[ip - 15:ip][:, PC.FEET][:, :, [0, 2]].mean(0); out = max(PC._outside(xi[k], pts) for k in range(ip, T))
    return dict(stepped=stepped, n_steps=len(swings), delay=(first - ip) / fps if stepped else None, peak_speed=float(sp[ip:].max()),
                disp=float(np.linalg.norm(com[-1] - com[ip - 15:ip].mean(0))), settle=(settle - ip) / fps if settle < T - 6 else None,
                lift=[s[2] for s in swings], lifted=[bool(s[2] >= 0.02) for s in swings], xcom_out=float(out), base_speed=base_sp,
                pelvis=float(A[-30:, 0, 1].mean()))


def summarize(rows):
    S = [r for r in rows if r["stepped"]]; md = lambda a: round(float(np.median(a)), 3) if len(a) else None
    lifts = [x for r in S for x in r["lifted"]]
    return dict(次数=len(rows), 重心最高速度_中位=md([r["peak_speed"] for r in rows]), 迈步比例=round(float(np.mean([r["stepped"] for r in rows])), 3),
                步数_中位=md([r["n_steps"] for r in rows]), 步数分布={str(k): int(sum(r["n_steps"] == k for r in rows)) for k in sorted({r["n_steps"] for r in rows})},
                脚动延迟_中位=md([r["delay"] for r in S]), 脚动延迟_最小=round(float(min([r["delay"] for r in S])), 3) if S else None,
                位移_中位=md([r["disp"] for r in rows]), 站住用时_中位=md([r["settle"] for r in rows if r["settle"] is not None]), 没站住的=int(sum(r["settle"] is None for r in rows)),
                抬脚超过2厘米的步占比=round(float(np.mean(lifts)), 3) if lifts else None, 抬脚高度_中位=md([x for r in S for x in r["lift"]]),
                没迈步时外推重心在脚内的比例=round(float(np.mean([r["xcom_out"] <= 0.08 for r in rows if not r["stepped"]])), 3) if len(S) < len(rows) else None,
                推之前的重心速度_中位=md([r["base_speed"] for r in rows]), 骨盆_平均=round(float(np.mean([r["pelvis"] for r in rows])), 3))


def evaluate(run):
    S = load(run); rows = []
    for d in PUSH_DIRS:
        for vpk in PEAKS:
            for t in TIMES:
                A, ip = rollout(S, float(t), d, vpk); rows.append(dict(方向=d, 指令=vpk, **measure(A, ip)))
    res = {"全部": summarize(rows)}
    for vpk in PEAKS: res[f"指令 {vpk}"] = summarize([r for r in rows if r["指令"] == vpk])
    for d in PUSH_DIRS: res[f"方向 {d}"] = summarize([r for r in rows if r["方向"] == d])
    for lo, hi in ((0, 0.2), (0.2, 0.35), (0.35, 0.5), (0.5, 0.7), (0.7, 9), (0.35, 0.7), (0.35, 9)):
        X = [r for r in rows if lo <= r["peak_speed"] < hi]
        if X: res[f"重心最高速度 {lo}–{hi}"] = summarize(X)
    json.dump(res, open(os.path.join(run, "eval009.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1); return res


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    for run in sys.argv[1:]:
        res = evaluate(run); print("==", run)
        for k, v in res.items(): print(k, json.dumps(v, ensure_ascii=False))
