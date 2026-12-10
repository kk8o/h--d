"""试验：运行中突然"推一把"，看模型是踉跄稳住还是乱掉。不训练，只改生成循环。

三种把推力交给模型的方式：
  A  只改输入：在一帧里给姿态输入的全身速度加上 Δv，位置不动，看模型自己怎么接
  B  只动身体：程序按衰减的推力速度直接平移根位置（过去轨迹里能看到），模型输入的速度不改
  C  B + 姿态输入的速度每帧加上当前推力速度 + 未来轨迹里算上还会被推出去多远

用法（在 motion/ 下）: python model/push_test.py --run runs/s_I4 [--out 目录]
"""
from __future__ import annotations
import argparse, os, sys, json, math
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as F
from train import Net
import footlock
from generate import NF, TAU, W_POS, W_DIR

TAU_PUSH = 0.25      # 推力速度的衰减时间（秒）：总位移 = Δv × TAU_PUSH


def rollout(S, speed, seconds, push=None):
    """push = (方式 'A'/'B'/'C', 时刻秒, 局部方向 (右, 前), Δv 米/秒)。返回 世界坐标帧、着地概率、根轨迹。"""
    net, xm, xs, ym, ys, parents, canon, x0, r0, y0, t0, z_walk, cad_of = S
    PS = slice(F.D_TRAJ, F.D_TRAJ + F.D_POSE)
    root = r0[t0].copy(); yaw = yaw0 = float(y0[t0])
    hist = [(r0[k].copy(), float(y0[k])) for k in range(t0 - 15, t0 + 1)]
    pose = x0[t0, PS].copy(); h = None; fut_pred = None
    phase = math.atan2(float(x0[t0, -2]), float(x0[t0, -1]))
    sp = speed; vp = np.zeros(2); frames, cons, roots = [], [], []
    for i in range(int(seconds * F.FPS)):
        t = i / F.FPS
        sp = sp + float(np.clip(speed - sp, -4.0 / F.FPS, 1.5 / F.FPS))
        dvec = np.array([math.sin(yaw0), math.cos(yaw0)])
        kick = np.zeros(2)
        if push and i == int(push[1] * F.FPS):
            v_world = F.to_world(np.array(push[2], float)[None] * push[3], yaw)[0]
            if push[0] == "A": kick = F.to_local(v_world[None], yaw)[0]
            else: vp = v_world.copy()
        past_p = np.stack([F.to_local(hist[o - 1][0] - root, yaw) for o in F.PAST])
        past_d = np.stack([[math.sin(hist[o - 1][1] - yaw), math.cos(hist[o - 1][1] - yaw)] for o in F.PAST])
        fp = F.to_local(dvec[None] * sp * TAU[:, None], yaw)
        if push and push[0] == "C":      # 还会被推出去多远
            fp = fp + F.to_local(vp[None] * (TAU_PUSH * (1 - np.exp(-TAU / TAU_PUSH)))[:, None], yaw)
        fd = np.tile([math.sin(yaw0 - yaw), math.cos(yaw0 - yaw)], (NF, 1))
        if fut_pred is not None:
            pp, pd = fut_pred[:, :2], fut_pred[:, 2:]
            fp = pp + (fp - pp) * W_POS[:, None]; fd = pd + (fd - pd) * W_DIR[:, None]
            fd /= np.linalg.norm(fd, axis=1, keepdims=True) + 1e-8
        traj = np.concatenate([np.concatenate([past_p, fp]), np.concatenate([past_d, fd])], 1).reshape(-1)
        gait = 1 if sp > 2.2 else 0
        pin = pose.copy()
        add = kick if (push and push[0] == "A") else (F.to_local(vp[None], yaw)[0] if (push and push[0] == "C") else np.zeros(2))
        if np.any(add):
            v = pin[F.N_J * 3:].reshape(F.N_J, 3); v[:, 0] += add[0]; v[:, 2] += add[1]
        x = (np.concatenate([traj, pin, [float(gait)], z_walk, [cad_of(sp, gait)], [math.sin(phase), math.cos(phase)]]).astype(np.float32) - xm) / xs
        with torch.no_grad():
            o, h = net.step(torch.from_numpy(x)[None], h)
        y = o[0].numpy() * ys + ym
        pose = y[:F.D_POSE]; dr = y[F.D_POSE:F.D_POSE + 3]
        con = 1 / (1 + np.exp(-y[F.D_POSE + 3:F.D_POSE + 7]))
        fut_pred = y[F.D_POSE + 7:F.D_POSE + 7 + NF * 4].reshape(NF, 4)
        phase += float(np.clip(y[-1], 0.0, 0.6))
        root = root + F.to_world(dr[:2], yaw) + vp / F.FPS; yaw = yaw + float(dr[2])
        vp = vp * math.exp(-1 / F.FPS / TAU_PUSH)
        hist.append((root.copy(), yaw)); hist = hist[-16:]
        lp = F.project(pose[:F.N_J * 3].reshape(F.N_J, 3), parents, canon)
        pose = np.concatenate([lp.reshape(-1), pose[F.N_J * 3:]])
        wxz = F.to_world(lp[:, [0, 2]], yaw)
        frames.append(np.stack([wxz[:, 0] + root[0], lp[:, 1], wxz[:, 1] + root[1]], 1)); cons.append(con); roots.append(np.r_[root, yaw])
    return np.array(frames), np.array(cons), np.array(roots)


def measure(A, cons, roots, B, i0, dirl, speed):
    """推后 3 秒内，和不推的同一段（B）比。dirl 是局部推力方向。"""
    w = slice(i0, i0 + 90); yaw = roots[i0, 2]
    dw = F.to_world(np.array(dirl, float)[None], yaw)[0]           # 推力的世界方向
    rel = lambda X: (X[:, :, [0, 2]] - X[:, :1, [0, 2]]) @ dw      # 各关节相对骨盆、沿推力方向的偏移
    tilt = lambda X: np.degrees(np.arctan2(rel(X)[:, 12], X[:, 12, 1] - X[:, 0, 1]))      # 躯干朝推力方向倾斜的角度
    vel = lambda X: np.linalg.norm(np.diff(X - X[:, :1], axis=0), axis=-1).max() * F.FPS   # 相对骨盆的最大关节速度
    feet = lambda X: rel(X)[:, [3, 7]]
    return dict(
        沿推力方向多走_厘米=round(float(((A[w][-1, 0, [0, 2]] - B[0][w][-1, 0, [0, 2]]) @ dw) * 100), 1),
        躯干倾斜峰值_度=round(float(np.abs(tilt(A[w]) - tilt(B[0][w]).mean()).max()), 1), 不推时=round(float(np.abs(tilt(B[0][w]) - tilt(B[0][w]).mean()).max()), 1),
        骨盆高度变化_厘米=round(float((A[w][:, 0, 1].max() - A[w][:, 0, 1].min()) * 100), 1), 不推时骨盆=round(float((B[0][w][:, 0, 1].max() - B[0][w][:, 0, 1].min()) * 100), 1),
        最大关节速度=round(float(vel(A[w])), 1), 不推时速度=round(float(vel(B[0][w])), 1),
        脚朝推力方向迈出_厘米=round(float((feet(A[w]).max() - feet(B[0][w]).max()) * 100), 1),
        推后1秒脚滑=round(footlock.skate(A[i0:i0 + 30], cons[i0:i0 + 30]), 3), 不推时脚滑=round(footlock.skate(B[0][i0:i0 + 30], B[1][i0:i0 + 30]), 3),
        末1秒速度=round(float(np.linalg.norm(np.diff(roots[-30:, :2], axis=0), axis=1).mean() * F.FPS), 2), 指令速度=speed,
        末1秒骨盆高=round(float(A[-30:, 0, 1].mean()), 2))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/s_I4"); ap.add_argument("--dataset", default="dataset/locomotion2.npz")
    ap.add_argument("--out", default=""); ap.add_argument("--t", type=float, default=4.0)
    a = ap.parse_args()
    ck = torch.load(os.path.join(a.run, "model.pt"), weights_only=False); ss = ck["style_stats"]
    cc = [c[~np.isnan(c[:, 0])] for c in ck["cad_curve"]]
    cad_of = lambda v, g: float(np.interp(v, cc[g][:, 0], cc[g][:, 1])) * (0.9 if g else 1.0)
    net = Net(ck["hidden"]); net.load_state_dict(ck["state"]); net.eval()
    xm, xs, ym, ys = (ck[k].astype(np.float32) for k in ("x_mean", "x_std", "y_mean", "y_std"))
    d = np.load(a.dataset); P, st, names, parents = d["pos"], d["starts"], list(d["names"]), d["parents"]
    c = P[st[names.index("5_01")]:st[names.index("5_01") + 1]]; canon = ck["bone_len"]
    c = F.project(c, parents, canon); c[:, :, 1] -= np.percentile(c[:, [4, 8], 1], 2)
    x0, _ = F.extract(c); r0, y0 = F.root_traj(c)
    z_walk = (np.array([2.0, 25.0]) - ss[0, 0]) / ss[0, 1]
    S = (net, xm, xs, ym, ys, parents, canon, x0, r0, y0, 20, z_walk, cad_of)
    i0 = int(a.t * F.FPS); rows, keep = [], {}
    DIRS = {"右": (1, 0), "左": (-1, 0), "前": (0, 1), "后": (0, -1)}
    for sname, speed in [("站", 0.0), ("走", 1.3)]:
        base = rollout(S, speed, a.t + 4)
        keep[f"{sname}·不推"] = base[0]
        for mode in "ABC":
            for dname, dl in DIRS.items():
                for dv in (0.3, 0.6, 1.0, 1.5):
                    A, cons, roots = rollout(S, speed, a.t + 4, (mode, a.t, dl, dv))
                    m = measure(A, cons, roots, base, i0, dl, speed)
                    rows.append(dict(状态=sname, 方式=mode, 方向=dname, 冲量=dv, **m)); print(rows[-1], flush=True)
                    if dname in ("右", "后") and dv in (0.6, 1.5): keep[f"{sname}·{mode}·{dname}·{dv}"] = A
    if a.out:
        os.makedirs(a.out, exist_ok=True)
        json.dump(rows, open(os.path.join(a.out, "push.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
        np.savez_compressed(os.path.join(a.out, "push_frames.npz"), **{k: v.astype(np.float32) for k, v in keep.items()}, parents=parents, i0=i0)


if __name__ == "__main__":
    main()
