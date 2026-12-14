"""用训练好的模型按"方向 + 速度"指令生成行走，写入查看器。

用法: python model/generate.py [--run runs/v0] [--seconds 20]
"""
from __future__ import annotations
import argparse, os, sys, json, math
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as F
from train import Net
import footlock
from lead import Lead
import lead as LDM
from plan import Planner, NEW

NF = len(F.FUTURE)
TAU = np.array(F.FUTURE) / F.FPS
W_POS = ((np.arange(NF) + 1) / NF) ** 0.8      # 越远的轨迹点越听指令
W_DIR = ((np.arange(NF) + 1) / NF) ** 0.5

SCENARIOS = [
    ("直走 1.3 米/秒", lambda t: (1.3, 0.0)),
    ("慢走 0.6 米/秒", lambda t: (0.6, 0.0)),
    ("走，第 5 秒转 90 度，第 11 秒转回", lambda t: (1.3, 90.0 if 5 <= t < 11 else 0.0)),
    ("绕圈，每秒转 25 度", lambda t: (1.3, 25.0 * t)),
    ("蛇形", lambda t: (1.3, 60.0 * math.sin(2 * math.pi * t / 6))),
    ("走 5 秒，停 4 秒，再走", lambda t: (0.0 if 5 <= t < 9 else 1.3, 0.0)),
    ("走 3 秒后跑 3.5 米/秒", lambda t: (1.3 if t < 3 else 3.5, 0.0)),
    # 体态旋钮演示：(前倾角 度, 摆臂幅度 厘米)
    ("体态：后仰 4 度", lambda t: (1.3, 0.0), (-4.0, None)),
    ("体态：前倾 8 度", lambda t: (1.3, 0.0), (8.0, None)),
    ("体态：小摆臂 12 厘米", lambda t: (1.3, 0.0), (None, 12.0)),
    ("体态：大摆臂 45 厘米", lambda t: (1.3, 0.0), (None, 45.0)),
    # 步频旋钮演示：同样 0.6 米/秒，迈大步或迈碎步
    ("步频：慢走 0.6 米/秒，大步（0.9 步/秒）", lambda t: (0.6, 0.0), (None, None, 0.9)),
    ("步频：慢走 0.6 米/秒，碎步（1.6 步/秒）", lambda t: (0.6, 0.0), (None, None, 1.6)),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/v0")
    ap.add_argument("--dataset", default="dataset/locomotion.npz")
    ap.add_argument("--seconds", type=float, default=20)
    ap.add_argument("--out", default="viewer/rollouts.js")
    ap.add_argument("--project", type=int, default=1, help="每帧把骨长拉回标准值再喂回模型")
    ap.add_argument("--tag", default="")
    ap.add_argument("--accel", type=float, default=1.5, help="指令速度的最大加速度（米/秒²）；瞬间提速会让模型掉进小碎步")
    ap.add_argument("--decel", type=float, default=4.0)
    ap.add_argument("--lean", type=float, default=2.0, help="走路时的躯干前倾角（度）")
    ap.add_argument("--swing", type=float, default=25.0, help="走路时的摆臂幅度（厘米）")
    ap.add_argument("--run_above", type=float, default=2.2, help="指令速度超过这个值就切到跑")
    ap.add_argument("--cadence", type=float, default=0.0, help="步频（步/秒）；0 表示按当前速度取真实数据里匀速直行的典型值")
    ap.add_argument("--run_cad_scale", type=float, default=0.9, help="跑步默认步频相对数据中位数的比例；步频标注在跑步上偏高，照中位数给会掉进小碎步")
    ap.add_argument("--footlock", type=int, default=1, help="生成后把着地的脚钉住并重新摆腿（只改显示，不回喂模型）")
    ap.add_argument("--plan", type=int, default=0, help="1 = 用新的路线规则（plan.py）；0 = 原来的规则")
    ap.add_argument("--standlock", type=int, default=1, help="指令速度为零且双脚着地时锁住根位移；评测模型本身的站立漂移时关掉")
    a = ap.parse_args()
    ck = torch.load(os.path.join(a.run, "model.pt"), weights_only=False)
    F.set_lead(int(ck.get("lead", 0))); F.set_jump(int(ck.get("jump", 0) or 0)); prog = bool(ck.get("prog_root"))      # prog：实验 022，水平位置由程序定
    assert not prog or a.plan, "位置由程序定的模型只支持新路线规则（--plan 1）"
    assert ck.get("d_in") == F.D_IN, "这个模型是旧输入格式，当前代码无法加载"
    ss = ck["style_stats"]
    cc = [c[~np.isnan(c[:, 0])] for c in ck["cad_curve"]]
    cad_of = lambda v, g: float(np.interp(v, cc[g][:, 0], cc[g][:, 1])) * (a.run_cad_scale if g else 1.0)
    net = Net(ck["hidden"]); net.load_state_dict(ck["state"]); net.eval()
    xm, xs, ym, ys = (ck[k].astype(np.float32) for k in ("x_mean", "x_std", "y_mean", "y_std"))

    d = np.load(a.dataset)
    P, st, names, parents = d["pos"], d["starts"], list(d["names"]), d["parents"]
    c = P[st[names.index("5_01")]:st[names.index("5_01") + 1]]      # 从一段真实行走的第 20 帧起步
    canon = ck["bone_len"] if "bone_len" in ck else F.canon_lengths(P, parents, d["mirror"])
    ref_len = canon[1:]
    c = F.project(c, parents, canon); c[:, :, 1] -= np.percentile(c[:, [4, 8], 1], 2)
    if prog: F.PROG_ROOT, F.CTRL_SIGMA = True, ck["ctrl_sigma"]
    x0, _ = F.extract(c); t0 = 20
    r0, y0 = F.root_traj(c); yaw0 = float(y0[t0])
    if prog: r0 = F.root_traj(c, F.CTRL_SIGMA)[0]; F.PROG_ROOT, F.CTRL_SIGMA = False, None
    PS = slice(F.D_TRAJ, F.D_TRAJ + F.D_POSE)
    n = int(a.seconds * F.FPS)
    clips, report = [], []
    for label, cmd, *sty in SCENARIOS:
        lean, swing, cad_cmd = (tuple(sty[0]) + (None,))[:3] if sty else (None, None, None)
        cad_cmd = cad_cmd if cad_cmd is not None else (a.cadence if a.cadence > 0 else None)
        lean = lean if lean is not None else (a.lean if a.lean is not None else float(ss[0, 0, 0]))
        swing = swing if swing is not None else (a.swing if a.swing is not None else float(ss[0, 0, 1]))
        z_walk = (np.array([lean, swing]) - ss[0, 0]) / ss[0, 1]      # 跑的时候用同样的"相对人群平均的偏离量"
        root = r0[t0].copy(); yaw = yaw0
        hist = [(r0[k].copy(), float(y0[k])) for k in range(t0 - 15, t0 + 1)]
        pose = x0[t0, PS].copy(); h = None; fut_pred = None
        phase = math.atan2(float(x0[t0, -2]), float(x0[t0, -1]))
        frames, path, skate, contact_n, speeds, want, cons = [], [], 0.0, 0, [], [], []
        ghost = root.copy(); sp = cmd(0.0)[0]
        pl = Planner(NEW, F.FUTURE, v0=np.array([math.sin(yaw0), math.cos(yaw0)]) * sp, prog=prog) if a.plan else None; base = None
        ld = Lead(1.0, standing=sp <= 1e-6) if F.D_LEAD else None
        if ld and LDM.RULES: ld = LDM.AutoLead(); ld.on = sp <= 1e-6      # 实验 019：按周期给脚（这里步态本来就按速度定，起跑自然先走）
        for i in range(n):
            t = i / F.FPS
            sp_want, ang = cmd(t); th = yaw0 + math.radians(ang)
            dvec = np.array([math.sin(th), math.cos(th)])
            if pl is None: sp = sp + float(np.clip(sp_want - sp, -a.decel / F.FPS, a.accel / F.FPS)); vv = dvec * sp      # 速度不能瞬间跳变
            else: vv, fut_w = pl.step(dvec * sp_want, turn=True); sp = float(np.linalg.norm(vv))
            ghost = ghost + vv / F.FPS; path.append([round(float(ghost[0]), 3), round(float(ghost[1]), 3)])
            if prog:      # 与 eval001.rollout 相同
                if base is None: base = root - pl.org
                sh = F.to_local(root - (base + pl.org), yaw); pose = pose.copy(); pose[0:F.N_J * 3:3] += sh[0]; pose[2:F.N_J * 3:3] += sh[1]; root = base + pl.org; hist[-1] = (root.copy(), yaw)
            # 过去的轨迹来自实际走过的历史
            past_p = np.stack([F.to_local(hist[o - 1][0] - root, yaw) for o in F.PAST])
            past_d = np.stack([[math.sin(hist[o - 1][1] - yaw), math.cos(hist[o - 1][1] - yaw)] for o in F.PAST])
            # 未来的轨迹：指令外推，与模型上一步的预测混合
            fp = F.to_local(dvec[None] * sp * TAU[:, None], yaw) if pl is None else F.to_local(fut_w, yaw)
            if prog: past_p, fp = F.to_local(pl.pp, yaw), F.to_local(pl.fp, yaw)
            fd = np.tile([math.sin(th - yaw), math.cos(th - yaw)], (NF, 1))
            if fut_pred is not None:
                pp, pd = fut_pred[:, :2], fut_pred[:, 2:]
                fp = pp + (fp - pp) * W_POS[:, None]
                fd = pd + (fd - pd) * W_DIR[:, None]
                fd /= np.linalg.norm(fd, axis=1, keepdims=True) + 1e-8
            traj = np.concatenate([np.concatenate([past_p, fp]), np.concatenate([past_d, fd])], 1).reshape(-1)
            gait = 1 if sp > a.run_above else 0
            cad = cad_cmd if cad_cmd is not None else cad_of(sp, gait)
            x = (np.concatenate([traj, pose, [float(gait)], z_walk, [cad], ([ld.step(sp_want, sp, phase)] if ld else []), [0.0] * F.D_JUMP, [math.sin(phase), math.cos(phase)]]).astype(np.float32) - xm) / xs
            with torch.no_grad():
                o, h = net.step(torch.from_numpy(x)[None], h)
            y = o[0].numpy() * ys + ym
            pose = y[:F.D_POSE]; dr = y[F.D_POSE:F.D_POSE + 3]
            con = 1 / (1 + np.exp(-y[F.D_POSE + 3:F.D_POSE + 7]))
            fut_pred = y[F.D_POSE + 7:F.D_POSE + 7 + NF * 4].reshape(NF, 4)
            if a.standlock and sp <= 1e-6 and con.min() > 0.5: dr = np.zeros(3)      # 站定：指令速度为零且四个脚关节都着地时不再移动，否则身体会慢慢漂走
            phase += float(np.clip(y[-1], 0.0, 0.6))   # 周期只进不退，幅度不会衰减
            prev_root = root.copy()
            root = (root + pl.adv) if prog else (root + F.to_world(dr[:2], yaw)); yaw = yaw + float(dr[2])
            hist.append((root.copy(), yaw)); hist = hist[-16:]
            lp = pose[:F.N_J * 3].reshape(F.N_J, 3)
            if a.project:
                lp = F.project(lp, parents, canon)
                pose = np.concatenate([lp.reshape(-1), pose[F.N_J * 3:]])
            wxz = F.to_world(lp[:, [0, 2]], yaw)
            W = np.stack([wxz[:, 0] + root[0], lp[:, 1], wxz[:, 1] + root[1]], 1)
            if frames:
                prev = np.array(frames[-1]).reshape(F.N_J, 3)
                fv = np.linalg.norm((W[F.FEET] - prev[F.FEET])[:, [0, 2]], axis=1) * F.FPS
                on = con > 0.5
                skate += float(fv[on].sum()); contact_n += int(on.sum())
            speeds.append(np.linalg.norm(root - prev_root) * F.FPS); want.append(sp); cons.append(con)
            frames.append(np.round(W, 4).reshape(-1).tolist())
        A = np.array(frames).reshape(n, F.N_J, 3); cons = np.array(cons)
        raw_skate = footlock.skate(A, cons)
        if a.footlock:
            A = footlock.lock(A, cons); frames = np.round(A, 4).reshape(n, -1).tolist()
        bl = np.linalg.norm(A[:, 1:] - A[:, parents[1:]], axis=-1)
        tail = A[-90:]
        rec = dict(场景=label, 指定前倾=round(lean, 1), 指定摆臂=round(swing, 1),
                   期望速度=round(float(np.mean(want[-90:])), 2), 实际速度=round(float(np.mean(speeds[-90:])), 2),
                   着地时脚滑_米每秒=round(footlock.skate(A, cons), 3), 钉脚前脚滑=round(raw_skate, 3),
                   着地脚趾高度_厘米=round(float(A[:, [4, 8], 1][cons[:, [1, 3]] > 0.5].mean() * 100), 1),
                   骨长偏差_厘米=round(float(np.abs(bl - ref_len).mean() * 100), 2),
                   末3秒踝关节起伏_厘米=round(float((tail[:, [3, 7], 1].max(0) - tail[:, [3, 7], 1].min(0)).mean() * 100), 1),
                   骨盆高度=round(float(tail[:, 0, 1].mean()), 2),
                   偏离指令路径_米=round(float(np.linalg.norm(A[-1, 0, [0, 2]] - np.array(path[-1]))), 2))
        report.append(rec); print(rec, flush=True)
        clips.append({"label": "模型生成" + a.tag + "：" + label, "frames": frames, "path": path})
    with open(a.out, "w", encoding="utf-8") as f:
        f.write("window.MOTION_ROLLOUTS = " + json.dumps({"clips": clips}, ensure_ascii=False, separators=(",", ":")) + ";\n")
    json.dump(report, open(os.path.join(a.run, "report.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("已写入", a.out)


if __name__ == "__main__":
    main()
