"""实验 003：站着被推一把，告诉模型与不告诉模型（方法见 experiments/003-push-informed.md，写在看到任何结果之前）。

两种推法的身体位移完全相同（推的那段时间里，身体的平移由程序规定，不听模型的）：
  不告知：指令照旧是"站着不动"
  告知  ：指令里的未来路线和默认步频按推的速度给，和操控页对"以这个速度往那边走"给出的输入是同一套算法

用法（在 motion/ 下）: python model/eval003.py runs/a runs/b ...      # 每个写 runs/<x>/eval003.json
      python model/eval003.py --selftest                              # 只检查指标本身（不加载模型）
"""
from __future__ import annotations
import os, sys, json, math
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as F
import footlock
from generate import NF, TAU, W_POS, W_DIR
from eval001 import load, PUSH_DIRS, PUSH_DV, PUSH_T, TAU_PUSH

V_END = 0.05          # 推的速度衰减到这个值以下就算推完，之后身体的平移重新交给模型
WIN = 30              # 推后 1 秒内量反应
DC = {"前": 0, "后": 1, "左": 2, "右": 2}
ANK, TOE = [3, 7], [4, 8]


def rollout(S, t_push, dl, dv, informed):
    """站着，t_push 秒时沿局部方向 dl 推一把（初速 dv，按 TAU_PUSH 衰减），再过 3.2 秒结束。返回 帧、着地概率、根。"""
    net, parents, canon = S["net"], S["parents"], S["canon"]
    PS = slice(F.D_TRAJ, F.D_TRAJ + F.D_POSE); t0 = 20
    root = S["r0"][t0].copy(); yaw = yaw0 = float(S["y0"][t0])
    hist = [(S["r0"][k].copy(), float(S["y0"][k])) for k in range(t0 - 15, t0 + 1)]
    pose = S["x0"][t0, PS].copy(); h = None; fut_pred = None
    phase = math.atan2(float(S["x0"][t0, -2]), float(S["x0"][t0, -1]))
    vp = np.zeros(2); frames, cons, roots = [], [], []
    ip = int(t_push * F.FPS); dc = DC[[k for k, v in PUSH_DIRS.items() if v == tuple(dl)][0]]
    for i in range(ip + int(3.2 * F.FPS)):
        if i == ip: vp = F.to_world(np.array(dl, float)[None] * dv, yaw)[0]
        sp = float(np.linalg.norm(vp)); active = sp > V_END
        past_p = np.stack([F.to_local(hist[o - 1][0] - root, yaw) for o in F.PAST])
        past_d = np.stack([[math.sin(hist[o - 1][1] - yaw), math.cos(hist[o - 1][1] - yaw)] for o in F.PAST])
        if informed and active:      # 未来各时刻身体会被带到哪：速度按指数衰减的位移
            fp = F.to_local(vp[None] * (TAU_PUSH * (1 - np.exp(-TAU / TAU_PUSH)))[:, None], yaw); cad = S["cad_of"](sp, 0, dc)
        else:
            fp = np.zeros((NF, 2)); cad = S["cad_of"](0.0, 0, 0)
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
        con = 1 / (1 + np.exp(-y[F.D_POSE + 3:F.D_POSE + 7]))
        fut_pred = y[F.D_POSE + 7:F.D_POSE + 7 + NF * 4].reshape(NF, 4)
        phase += float(np.clip(y[-1], 0.0, 0.6))
        root = root + (vp / F.FPS if active else F.to_world(dr[:2], yaw)); yaw = yaw + float(dr[2])      # 推的时候平移由程序规定
        vp = vp * math.exp(-1 / F.FPS / TAU_PUSH)
        hist.append((root.copy(), yaw)); hist = hist[-16:]
        lp = F.project(pose[:F.N_J * 3].reshape(F.N_J, 3), parents, canon)
        pose = np.concatenate([lp.reshape(-1), pose[F.N_J * 3:]])
        wxz = F.to_world(lp[:, [0, 2]], yaw)
        frames.append(np.stack([wxz[:, 0] + root[0], lp[:, 1], wxz[:, 1] + root[1]], 1)); cons.append(con); roots.append(np.r_[root, yaw])
    return np.array(frames), np.array(cons), np.array(roots), ip


def measure(A, cons, roots, ip):
    """推后 1 秒内的反应，和推后 2.2–3.2 秒的恢复情况。"""
    W = A[ip:ip + WIN + 1]; D = float(np.linalg.norm(roots[ip + WIN, :2] - roots[ip - 1, :2])) + 1e-9
    step = np.linalg.norm(np.diff(W[:, F.FEET][:, :, [0, 2]], axis=0), axis=-1)          # (WIN, 4) 每帧每个脚关节的水平位移
    low = W[1:, F.FEET, 1] < F.FOOT_H                                                     # 贴地（只看高度，不用模型自己报的着地）
    drag = float((step * low).sum(0).mean() / D)                                          # 贴着地被拖走的距离 ÷ 身体被推走的距离
    air = float((~low[:, [0, 1]].any(1) & ~low[:, [2, 3]].any(1)).mean())                 # 两只脚都不贴地的帧占比
    T = A[ip + 66:ip + 96]; rt = roots[ip + 66:ip + 96]
    drift = float(np.linalg.norm(rt[-1, :2] - rt[0, :2]) / (len(rt) - 1) * F.FPS * 100)   # 厘米/秒
    pelvis = float(T[:, 0, 1].mean())
    return dict(拖脚比例=drag, 迈步=bool(W[:, ANK, 1].max() > 0.10), 脚滑=footlock.skate(A[ip:ip + WIN], cons[ip:ip + WIN]), 悬空=air,
                恢复=bool(0.93 <= pelvis <= 1.03 and drift < 5.0), 漂移=drift, 骨盆=pelvis,
                总位移比=float(np.linalg.norm(roots[-1, :2] - roots[ip - 1, :2]) / D))


def summarize(rows):
    g = lambda k: [r[k] for r in rows]
    return dict(次数=len(rows), 拖脚比例_中位=round(float(np.median(g("拖脚比例"))), 3), 拖脚比例_四分位=[round(float(np.percentile(g("拖脚比例"), q)), 3) for q in (25, 75)],
                迈步比例=round(float(np.mean(g("迈步"))), 3), 脚滑_中位=round(float(np.median(g("脚滑"))), 3), 悬空_平均=round(float(np.mean(g("悬空"))), 3),
                恢复比例=round(float(np.mean(g("恢复"))), 3), 漂移_中位=round(float(np.median(g("漂移"))), 2), 骨盆_平均=round(float(np.mean(g("骨盆"))), 3),
                总位移比_中位=round(float(np.median(g("总位移比"))), 2))


def evaluate(run):
    S = load(run); res = {}
    for arm, informed in (("不告知", False), ("告知", True)):
        rows = []
        for dname, dl in PUSH_DIRS.items():
            for dv in PUSH_DV:
                for t in PUSH_T:
                    A, cons, roots, ip = rollout(S, float(t), dl, dv, informed)
                    rows.append(dict(方向=dname, 力度=dv, **measure(A, cons, roots, ip)))
        res[arm] = dict(全部=summarize(rows), 后左右=summarize([r for r in rows if r["方向"] != "前"]),
                        **{d: summarize([r for r in rows if r["方向"] == d]) for d in PUSH_DIRS},
                        **{f"力度{dv}": summarize([r for r in rows if r["力度"] == dv]) for dv in PUSH_DV})
    json.dump(res, open(os.path.join(run, "eval003.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(run, "完成", flush=True)


def selftest():
    """指标自检：一尊雕像被整体平移，拖脚比例应为 1；两脚一直不动、只有骨盆移动，应为 0。"""
    n = 140; ip = 30; base = np.zeros((n, F.N_J, 3)); base[:, :, 1] = 0.9; base[:, F.FEET, 1] = 0.02
    sh = np.zeros(n); sh[ip:] = 0.25 * (1 - np.exp(-np.arange(n - ip) / F.FPS / TAU_PUSH))
    roots = np.zeros((n, 3)); roots[:, 0] = sh; cons = np.ones((n, 4))
    A = base.copy(); A[:, :, 0] += sh[:, None]; a = measure(A, cons, roots, ip)
    B = base.copy(); B[:, 0, 0] += sh; b = measure(B, cons, roots, ip)
    print("雕像", round(a["拖脚比例"], 3), "脚不动", round(b["拖脚比例"], 3)); assert abs(a["拖脚比例"] - 1) < 0.02 and b["拖脚比例"] < 1e-6


if __name__ == "__main__":
    if "--selftest" in sys.argv: selftest()
    for run in [x for x in sys.argv[1:] if not x.startswith("--")]: evaluate(run)
