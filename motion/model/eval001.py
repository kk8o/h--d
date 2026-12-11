"""实验 001 的两项新评测（方法见 experiments/001-more-motions.md，写在看到任何结果之前）。

  H2 新动作：后退走/跑、向左侧走/跑，各 20 秒，身体朝向不变
  H3 推一把：站立，4 方向 × 2 档力度 × 20 个时刻，程序直接平移身体

用法（在 motion/ 下）: python model/eval001.py runs/a runs/b ...      # 每个写 runs/<x>/eval001.json
      python model/eval001.py --ref                                   # 只算真实数据的脚滑参照
"""
from __future__ import annotations
import os, sys, json, math
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as F
from train import Net
import footlock
from generate import NF, TAU, W_POS, W_DIR

TAU_PUSH = 0.25
# 局部坐标：+x 是角色的左手边，+z 是前
SKILLS = [("后退走", 0.6, (0, -1), 0, 1), ("后退跑", 0.9, (0, -1), 1, 1), ("侧走", 0.4, (1, 0), 0, 2), ("侧跑", 1.0, (1, 0), 1, 2)]   # 名字, 速度, 方向, 步态, 方向类
PUSH_DIRS = {"前": (0, 1), "后": (0, -1), "左": (1, 0), "右": (-1, 0)}
PUSH_DV = (0.6, 1.0)
PUSH_T = np.random.default_rng(1).uniform(4.0, 8.0, 20)      # 所有模型用同一批时刻


def load(run, dataset="dataset/locomotion2.npz"):
    ck = torch.load(os.path.join(run, "model.pt"), weights_only=False); ss = ck["style_stats"]
    cdir = ck["cad_curve_dir"] if "cad_curve_dir" in ck else None

    def cad_of(v, g, dc):
        c = cdir[g, dc] if cdir is not None else ck["cad_curve"][g]
        c = c[~np.isnan(c[:, 0])]
        if len(c) < 2: c = ck["cad_curve"][g]; c = c[~np.isnan(c[:, 0])]      # 没学过这个方向：退回向前的曲线
        return float(np.interp(v, c[:, 0], c[:, 1])) * (0.9 if (g and dc == 0) else 1.0)
    net = Net(ck["hidden"]); net.load_state_dict(ck["state"]); net.eval()
    xm, xs, ym, ys = (ck[k].astype(np.float32) for k in ("x_mean", "x_std", "y_mean", "y_std"))
    d = np.load(dataset); P, st, names, parents = d["pos"], d["starts"], list(d["names"]), d["parents"]
    c = P[st[names.index("5_01")]:st[names.index("5_01") + 1]]; canon = ck["bone_len"]
    c = F.project(c, parents, canon); c[:, :, 1] -= np.percentile(c[:, [4, 8], 1], 2)
    x0, _ = F.extract(c); r0, y0 = F.root_traj(c)
    z = (np.array([2.0, 25.0]) - ss[0, 0]) / ss[0, 1]
    return dict(net=net, xm=xm, xs=xs, ym=ym, ys=ys, parents=parents, canon=canon, x0=x0, r0=r0, y0=y0, z=z, cad_of=cad_of)


PLAN_SIGMA, PLAN_R = 15.0, 45                      # 与训练时未来路线的平滑相同（features.CTRL_SIGMA）
_PK = np.exp(-0.5 * (np.arange(-PLAN_R, PLAN_R + 1) / PLAN_SIGMA) ** 2); _PK /= _PK.sum()


def rollout(S, seconds, speed=0.0, move=(0, 1), gait=0, dc=0, t_on=0.0, push=None, t_off=None, plan=None):
    """先站 t_on 秒，再按 (速度, 相对身体的移动方向) 走；给了 t_off 就在那一刻把指令速度设回 0。push = (时刻秒, 局部方向, Δv)。返回 帧、着地概率、(根x, 根z, 朝向)。
    plan = None：原来的规则（加速 1.5、减速 4 米/秒²，未来路线按当前速度匀速外推）。
    plan = dict(up_T 加速最短用时秒 或 None, up_rate 加速度上限（默认 1.5）, dn_rate 减速度, dn_T 减速最长用时秒 或 None, look 是否按计划推算未来并做与训练相同的平滑)。"""
    net, parents, canon = S["net"], S["parents"], S["canon"]
    PS = slice(F.D_TRAJ, F.D_TRAJ + F.D_POSE); t0 = 20
    root = S["r0"][t0].copy(); yaw = yaw0 = float(S["y0"][t0])
    hist = [(S["r0"][k].copy(), float(S["y0"][k])) for k in range(t0 - 15, t0 + 1)]
    pose = S["x0"][t0, PS].copy(); h = None; fut_pred = None
    phase = math.atan2(float(S["x0"][t0, -2]), float(S["x0"][t0, -1]))
    sp = 0.0; vp = np.zeros(2); frames, cons, roots = [], [], []
    dvec = F.to_world(np.array(move, float)[None], yaw0)[0]      # 移动方向（世界），朝向指令始终是 yaw0
    ip = int(push[0] * F.FPS) if push else -1
    seg = (0, 0.0, 0.0, 1); want_prev = 0.0; rpast = [root.copy()] * (PLAN_R + 1)      # 速度计划：(起始帧, 起始速度, 目标速度, 用时帧)

    def v_plan(u):
        t0, v0, v1, n = seg
        return v0 + (v1 - v0) * min(max((u - t0) / n, 0.0), 1.0)
    for i in range(int(seconds * F.FPS)):
        want = speed if i / F.FPS >= t_on and (t_off is None or i / F.FPS < t_off) else 0.0
        if plan is None: sp = sp + float(np.clip(want - sp, -4.0 / F.FPS, 1.5 / F.FPS))
        else:
            if want != want_prev:
                dv_ = want - sp
                if dv_ > 0: T_ = max(plan.get("up_T") or 0.0, dv_ / plan.get("up_rate", 1.5))
                else:
                    T_ = -dv_ / plan["dn_rate"]
                    if plan.get("dn_T"): T_ = min(T_, plan["dn_T"])
                seg = (i, sp, want, max(1, int(round(T_ * F.FPS)))); want_prev = want
            sp = v_plan(i + 1)
        if i == ip: vp = F.to_world(np.array(push[1], float)[None] * push[2], yaw)[0]
        past_p = np.stack([F.to_local(hist[o - 1][0] - root, yaw) for o in F.PAST])
        past_d = np.stack([[math.sin(hist[o - 1][1] - yaw), math.cos(hist[o - 1][1] - yaw)] for o in F.PAST])
        if plan is not None and plan.get("look"):
            # 路线 = 实际走过的 + 按计划将要走的；做和训练时一样的平滑，再取"从现在起的位移"
            fut_v = np.array([v_plan(i + 1 + k) for k in range(F.FUTURE[-1] + PLAN_R)]) / F.FPS
            path = np.concatenate([np.array(rpast[-(PLAN_R + 1):]), root[None] + dvec[None] * np.cumsum(fut_v)[:, None]])      # 下标 PLAN_R 是现在
            sm = lambda j: (_PK[:, None] * path[j - PLAN_R:j + PLAN_R + 1]).sum(0)
            c0 = sm(PLAN_R); fp = F.to_local(np.stack([sm(PLAN_R + k) - c0 for k in F.FUTURE]), yaw)
        else: fp = F.to_local(dvec[None] * sp * TAU[:, None], yaw)
        fd = np.tile([math.sin(yaw0 - yaw), math.cos(yaw0 - yaw)], (NF, 1))
        if fut_pred is not None:
            pp, pd = fut_pred[:, :2], fut_pred[:, 2:]
            fp = pp + (fp - pp) * W_POS[:, None]; fd = pd + (fd - pd) * W_DIR[:, None]
            fd /= np.linalg.norm(fd, axis=1, keepdims=True) + 1e-8
        traj = np.concatenate([np.concatenate([past_p, fp]), np.concatenate([past_d, fd])], 1).reshape(-1)
        g = gait if sp > 1e-6 else 0
        x = (np.concatenate([traj, pose, [float(g)], S["z"], [S["cad_of"](sp, g, dc)], [math.sin(phase), math.cos(phase)]]).astype(np.float32) - S["xm"]) / S["xs"]
        with torch.no_grad():
            o, h = net.step(torch.from_numpy(x)[None], h)
        y = o[0].numpy() * S["ys"] + S["ym"]
        pose = y[:F.D_POSE]; dr = y[F.D_POSE:F.D_POSE + 3]
        con = 1 / (1 + np.exp(-y[F.D_POSE + 3:F.D_POSE + 7]))
        fut_pred = y[F.D_POSE + 7:F.D_POSE + 7 + NF * 4].reshape(NF, 4)
        phase += float(np.clip(y[-1], 0.0, 0.6))
        root = root + F.to_world(dr[:2], yaw) + vp / F.FPS; yaw = yaw + float(dr[2])
        vp = vp * math.exp(-1 / F.FPS / TAU_PUSH)
        hist.append((root.copy(), yaw)); hist = hist[-16:]; rpast.append(root.copy()); rpast = rpast[-(PLAN_R + 1):]
        lp = F.project(pose[:F.N_J * 3].reshape(F.N_J, 3), parents, canon)
        pose = np.concatenate([lp.reshape(-1), pose[F.N_J * 3:]])
        wxz = F.to_world(lp[:, [0, 2]], yaw)
        frames.append(np.stack([wxz[:, 0] + root[0], lp[:, 1], wxz[:, 1] + root[1]], 1)); cons.append(con); roots.append(np.r_[root, yaw])
    return np.array(frames), np.array(cons), np.array(roots), dvec


def real_skate(dataset="dataset/locomotion3.npz"):
    """真实数据里，按同样的着地判定，着地脚关节的平均水平速度。按 (kind, 步态) 分。"""
    d = np.load(dataset); P, st, kind, gaits = d["pos"], d["starts"], d["kind"], d["gaits"]; out = {}
    for kd, g, name in ((1, 0, "后退走"), (1, 1, "后退跑"), (2, 0, "侧走"), (2, 1, "侧跑")):
        num = den = 0.0
        for i in np.where((kind == kd) & (gaits == g))[0]:
            c = P[st[i]:st[i + 1]]; v = np.zeros_like(c); v[1:] = (c[1:] - c[:-1]) * F.FPS
            con = (c[:, F.FEET, 1] < F.FOOT_H) & (np.linalg.norm(v[:, F.FEET], axis=-1) < F.FOOT_V)
            hv = np.linalg.norm(v[:, F.FEET][:, :, [0, 2]], axis=-1)
            num += hv[con].sum(); den += con.sum()
        out[name] = round(float(num / den), 3)
    return out


def evaluate(run, ref):
    S = load(run); res = {"新动作": {}, "推一把": {}}
    for name, speed, move, gait, dc in SKILLS:
        A, cons, roots, dvec = rollout(S, 20, speed, move, gait, dc, t_on=1.0)
        n = len(A); w = slice(n // 2, n)
        along = float((roots[-1, :2] - roots[n // 2, :2]) @ dvec) / ((n - n // 2) / F.FPS)
        r = dict(速度跟随=round(along / speed, 2), 朝向最大偏转_度=round(float(np.degrees(np.abs(roots[:, 2] - roots[0, 2]).max())), 1),
                 脚滑=round(footlock.skate(A[w], cons[w]), 3), 真实脚滑=ref[name], 骨盆高度=round(float(A[w, 0, 1].mean()), 3))
        r["合格"] = bool(0.8 <= r["速度跟随"] <= 1.2 and r["朝向最大偏转_度"] < 20 and r["脚滑"] <= 2 * ref[name] and 0.93 <= r["骨盆高度"] <= 1.03)
        res["新动作"][name] = r
    res["新动作全部合格"] = all(v["合格"] for v in res["新动作"].values()); res["新动作走合格"] = all(res["新动作"][k]["合格"] for k in ("后退走", "侧走"))
    sk, stepped, by = [], [], {}
    for dname, dl in PUSH_DIRS.items():
        for dv in PUSH_DV:
            for t in PUSH_T:
                A, cons, roots, _ = rollout(S, t + 1.2, 0.0, push=(t, dl, dv)); i0 = int(t * F.FPS)
                s = footlock.skate(A[i0:i0 + 30], cons[i0:i0 + 30]); st_ = bool(A[i0:i0 + 30][:, [3, 7], 1].max() > 0.10)
                sk.append(s); stepped.append(st_); by.setdefault(f"{dname}·{dv}", []).append(s)
    res["推一把"] = dict(次数=len(sk), 脚滑中位=round(float(np.median(sk)), 3), 脚滑四分位=[round(float(np.percentile(sk, q)), 3) for q in (25, 75)],
                      迈步比例=round(float(np.mean(stepped)), 2), 分条件脚滑中位={k: round(float(np.median(v)), 3) for k, v in by.items()})
    json.dump(res, open(os.path.join(run, "eval001.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(run, json.dumps({k: res[k] for k in ("新动作全部合格", "新动作走合格")}, ensure_ascii=False), res["推一把"]["脚滑中位"], res["推一把"]["迈步比例"], flush=True)


if __name__ == "__main__":
    ref = real_skate(); print("真实数据脚滑参照:", ref, flush=True)
    for run in [x for x in sys.argv[1:] if not x.startswith("--")]: evaluate(run, ref)
