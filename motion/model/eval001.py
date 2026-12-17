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
from train import Net, load_branch
import footlock
from generate import NF, TAU, W_POS, W_DIR
from plan import Planner
from lead import Lead
import lead as LDM

GRAV = 9.81
TAU_PUSH = 0.25
# 局部坐标：+x 是角色的左手边，+z 是前
SKILLS = [("后退走", 0.6, (0, -1), 0, 1), ("后退跑", 0.9, (0, -1), 1, 1), ("侧走", 0.4, (1, 0), 0, 2), ("侧跑", 1.0, (1, 0), 1, 2)]   # 名字, 速度, 方向, 步态, 方向类
PUSH_DIRS = {"前": (0, 1), "后": (0, -1), "左": (1, 0), "右": (-1, 0)}
PUSH_DV = (0.6, 1.0)
ROOT_PLAN = False
PROG_MODE, GLIDE_N = "shift", 10      # 快速检查（实验 022 之后）：位置由程序定时，计划一变怎么接。shift = 实验 022 的做法（身体不动、姿态偏移一次改完）；
#   glide = 参照点每帧只向程序位置靠近剩下差距的 1/GLIDE_N（身体在世界里仍不动，姿态偏移每帧只改一点）；follow = 不改姿态，身体跟着程序位置跳      # 快速检查用：True = 水平位置不用模型输出的位移，直接用程序的路线（平滑后的计划位置）；朝向仍用模型的
PUSH_T = np.random.default_rng(1).uniform(4.0, 8.0, 20)      # 所有模型用同一批时刻


def load(run, dataset="dataset/locomotion2.npz"):
    ck = torch.load(os.path.join(run, "model.pt"), weights_only=False); ss = ck["style_stats"]
    cdir = ck["cad_curve_dir"] if "cad_curve_dir" in ck else None

    def cad_of(v, g, dc):
        c = cdir[g, dc] if cdir is not None else ck["cad_curve"][g]
        c = c[~np.isnan(c[:, 0])]
        if len(c) < 2: c = ck["cad_curve"][g]; c = c[~np.isnan(c[:, 0])]      # 没学过这个方向：退回向前的曲线
        return float(np.interp(v, c[:, 0], c[:, 1])) * (0.9 if (g and dc == 0) else 1.0)
    F.set_lead(int(ck.get("lead", 0))); F.set_jump(int(ck.get("jump", 0) or 0)); F.set_keys(int(ck.get("keys", 0) or 0))      # 实验 015、020、026 的模型多几个输入
    if ck.get("branch_of"): net = load_branch(run)[0]; net.eval()      # 实验 028：底座 + 跳分支
    else: net = Net(ck["hidden"]); net.load_state_dict(ck["state"]); net.eval()
    xm, xs, ym, ys = (ck[k].astype(np.float32) for k in ("x_mean", "x_std", "y_mean", "y_std"))
    d = np.load(dataset); P, st, names, parents = d["pos"], d["starts"], list(d["names"]), d["parents"]
    c = P[st[names.index("5_01")]:st[names.index("5_01") + 1]]; canon = ck["bone_len"]
    c = F.project(c, parents, canon); c[:, :, 1] -= np.percentile(c[:, [4, 8], 1], 2)
    prog = bool(ck.get("prog_root")); sg_, F.PROG_ROOT = F.CTRL_SIGMA, prog      # 实验 022：起始姿态也要相对程序位置（强平滑的路线）
    if prog: F.CTRL_SIGMA = ck["ctrl_sigma"]
    x0, _ = F.extract(c, keys=0); r0, y0 = F.root_traj(c); cm = F.mirror(c, d["mirror"]); xm0, _ = F.extract(cm, keys=0); rm0, ym0 = F.root_traj(cm)      # 后一半：左右镜像的起始状态（实验 016）
    if prog: r0, rm0 = F.root_traj(c, F.CTRL_SIGMA)[0], F.root_traj(cm, F.CTRL_SIGMA)[0]
    F.CTRL_SIGMA, F.PROG_ROOT = sg_, False
    z = (np.array([2.0, 25.0]) - ss[0, 0]) / ss[0, 1]
    return dict(net=net, xm=xm, xs=xs, ym=ym, ys=ys, parents=parents, canon=canon, x0=x0, r0=r0, y0=y0, z=z, cad_of=cad_of, lead=bool(F.D_LEAD), jump=bool(F.D_JUMP), keys=bool(F.D_KEY), jstats=ck.get("jump_stats"), prog=prog, ctrl_sigma=ck.get("ctrl_sigma") or None, mir=dict(x0=xm0, r0=rm0, y0=ym0))


def rollout(S, seconds, speed=0.0, move=(0, 1), gait=0, dc=0, t_on=0.0, push=None, t_off=None, plan=None, sched=None, lead=1.0, start=None, walk_first=None, jump=None, keys=None):
    """先站 t_on 秒，再按 (速度, 相对身体的移动方向) 走；给了 t_off 就在那一刻把指令速度设回 0。push = (时刻秒, 局部方向, Δv)。返回 帧、着地概率、(根x, 根z, 朝向)。
    plan = None：原来的规则；plan = plan.NEW 这样的字典：新规则（见 plan.py）。
    sched = [(时刻秒, 速度, 移动方向, 步态, 方向类), ...]：中途换移动方向；身体朝向的指令始终是起始朝向。
    jump = dict(t=按键时刻秒, tf=腾空秒, tp=预备秒, d=水平总位移米, air="model" 或 "engine")：站着起跳（实验 020，只有带这组输入的模型用）。
      air="engine"：腾空期间骨盆高度按抛物线走（由腾空时长和重力定），模型只管姿态。
    keys = dict(rel=[(相对按键的帧数, (22,3) 关键姿态), ...], pull=N)：实验 026 的关键姿态（只支持位置由程序定的模型，要和 jump 一起给，jump 只用来定水平路线和时刻）。
      关键姿态的 x、z 相对“那一帧的程序位置”、按起始朝向（x 向右、z 向前），y 是高度。带关键姿态输入的模型把“下一个关键姿态”当输入（按键前是起始站姿，在按键那一帧）；
      pull = N > 0：推理时修正，每个关键帧前 N 帧起把输出的关节位置往关键姿态拉，权重按平滑曲线从 0 升到 1（关键帧那一帧正好是关键姿态）。"""
    net, parents, canon = S["net"], S["parents"], S["canon"]
    if LDM.RULES: lead, start, walk_first = LDM.AutoLead(), None, LDM.WALK_FIRST      # 实验 019：两条运行时规则
    if start == "mirror": S = {**S, **S["mir"]}      # 从左右镜像的站姿和周期开始（实验 016）
    PS = slice(F.D_TRAJ, F.D_TRAJ + F.D_POSE); t0 = 20
    root = S["r0"][t0].copy(); yaw = yaw0 = float(S["y0"][t0])
    hist = [(S["r0"][k].copy(), float(S["y0"][k])) for k in range(t0 - 15, t0 + 1)]
    pose = S["x0"][t0, PS].copy(); h = None; fut_pred = None
    phase = math.atan2(float(S["x0"][t0, -2]), float(S["x0"][t0, -1]))
    sp = 0.0; vp = np.zeros(2); frames, cons, roots = [], [], []
    dvec = F.to_world(np.array(move, float)[None], yaw0)[0]; dvec_t = dvec      # 移动方向（世界），朝向指令始终是 yaw0
    ip = int(push[0] * F.FPS) if push else -1; wf = True
    prog = bool(S.get("prog")); base = None; offs = []; offp = []      # 实验 022：水平位置由程序定
    assert not prog or (plan is not None and push is None), "位置由程序定的模型只支持新路线规则，不支持推一把"
    pl = Planner(plan, F.FUTURE, prog=prog) if plan is not None else None
    ld = (lead if isinstance(lead, Lead) else Lead(lead)) if S.get("lead") else None      # 先迈哪只脚（只有带这个输入的模型用）；也可以直接给一个 Lead 对象
    JP = None; RUN = bool(jump is not None and jump.get("run") and S.get("jump")); dph = []      # 实验 029：跑动中起跳（位置照常由计划定，只多跳的四列输入）
    if RUN: rjs = S["jstats"]["run"]; jpress = int(round(jump["t"] * F.FPS)); jo = ja = jb = None
    if jump is not None and not RUN and (S.get("jump") or keys is not None):
        js = S["jstats"]; jo = int(round(jump["t"] * F.FPS)); ja = jo + int(round((jump.get("tp") or js["tp"]) * F.FPS)); jb = ja + int(round((jump.get("tf") or js["tf"]) * F.FPS))
        JP = F.jump_path(int(seconds * F.FPS), ja, jb, dvec * jump.get("d", 0.0), S["ctrl_sigma"]); ya = None
    JR = F.jump_ref(int(seconds * F.FPS), jo, ja, jb, dvec * jump.get("d", 0.0), S["ctrl_sigma"]) if (JP is not None and prog) else None      # 实验 024：跳的时候程序位置按 jump_ref 走（与训练相同）
    jst = None; jend = (jb + F.JUMP_REC + 45) if JR is not None else -1
    assert keys is None or (prog and JP is not None), "关键姿态只支持位置由程序定的模型，并要给 jump"
    KW = []; W0 = None
    if keys is not None or F.D_KEY:      # 起始站姿（世界坐标）：按键之前的“关键姿态”
        p0 = pose[:F.N_J * 3].reshape(F.N_J, 3); w0 = F.to_world(p0[:, [0, 2]], yaw); W0 = np.stack([w0[:, 0] + root[0], p0[:, 1], w0[:, 1] + root[1]], 1)
    JH = F.jump_height(int(seconds * F.FPS), jo, ja, jb, js["h"]) if (JP is not None and F.JUMP_MODE == 2) else None      # 实验 025：程序给的骨盆高度路线（参数取训练数据的中位数）
    def _keyin(i):      # 实验 026：第 i 帧的关键姿态输入（下一个关键帧，相对当前参照点和朝向）
        L = [(jo if JP is not None else 10 ** 9, W0)] + KW; nk = [kw for kw in L if kw[0] > i] or [L[-1]]
        return F.key_cols(nk[0][1], root, yaw, max(nk[0][0] - i, 0) / F.FPS)
    for i in range(int(seconds * F.FPS)):
        want = speed if i / F.FPS >= t_on and (t_off is None or i / F.FPS < t_off) else 0.0
        if sched is not None:
            for ts_, v_, mv_, g_, dc_ in sched:
                if i / F.FPS >= ts_: want, gait, dc = v_, g_, dc_; dvec_t = F.to_world(np.array(mv_, float)[None], yaw0)[0]
        wfa = False      # 实验 018：从站定起跑，先按走起步（速度 walk_first、步态走），规划速度到它的 70% 再改成跑
        if walk_first is not None:
            if want <= 1e-6 and sp < 0.15: wf = True
            if wf and gait == 1 and want > walk_first:
                if sp >= 0.7 * walk_first: wf = False
                else: want = walk_first; wfa = True
        if pl is None and sched is None: sp = sp + float(np.clip(want - sp, -4.0 / F.FPS, 1.5 / F.FPS))
        else:
            if pl is None: pl = Planner(None, F.FUTURE)
            vv, fut_w = pl.step(dvec_t * want); sp = float(np.linalg.norm(vv))
        if i == ip: vp = F.to_world(np.array(push[1], float)[None] * push[2], yaw)[0]
        if prog:      # 程序位置按当前计划重算。计划一变它会跳一下：身体在世界里不动，改的是姿态相对它的位置（和数据里的含义一致）
            if base is None: base = root - pl.org
            tgt, adv_, pp_, fp_ = base + pl.org, pl.adv, pl.pp, pl.fp
            if JR is not None and jo <= i <= jend:      # 跳：从按键那一刻的程序位置起，按 jump_ref 走；计划在这段时间里不用
                if jst is None:
                    jst = base + pl.org
                    for f_, kp in (keys["rel"] if keys is not None else []):      # 关键姿态放到世界里：那一帧的程序位置 + 按起始朝向转过去
                        gw = jst + JR[jo + f_ + 120]; kx = F.to_world(np.asarray(kp)[:, [0, 2]], yaw0); KW.append((jo + f_, np.stack([kx[:, 0] + gw[0], np.asarray(kp)[:, 1], kx[:, 1] + gw[1]], 1)))
                G = lambda f: jst + JR[f + 120]
                tgt, adv_ = G(i), G(i + 1) - G(i); pp_ = np.stack([G(i + o_) - G(i) for o_ in F.PAST]); fp_ = np.stack([G(i + k_) - G(i) for k_ in F.FUTURE])
            elif JR is not None and i == jend + 1: base = jst + JR[i + 120] - pl.org; tgt = base + pl.org      # 跳完：计划接着从落点算
            if PROG_MODE == "shift": sh = F.to_local(root - tgt, yaw); pose = pose.copy(); pose[0:F.N_J * 3:3] += sh[0]; pose[2:F.N_J * 3:3] += sh[1]; root = tgt.copy(); hist[-1] = (root.copy(), yaw)
            elif PROG_MODE == "follow": root = tgt.copy(); hist[-1] = (root.copy(), yaw)
            else:
                ref = tgt + (root - tgt) * (1 - 1 / GLIDE_N)
                sh = F.to_local(root - ref, yaw); pose = pose.copy(); pose[0:F.N_J * 3:3] += sh[0]; pose[2:F.N_J * 3:3] += sh[1]; root = ref; hist[-1] = (root.copy(), yaw)
        past_p = np.stack([F.to_local(hist[o - 1][0] - root, yaw) for o in F.PAST])
        past_d = np.stack([[math.sin(hist[o - 1][1] - yaw), math.cos(hist[o - 1][1] - yaw)] for o in F.PAST])
        fp = F.to_local(dvec[None] * sp * TAU[:, None], yaw) if pl is None else F.to_local(fut_w, yaw)
        if prog: past_p, fp = F.to_local(pp_, yaw), F.to_local(fp_, yaw)
        if prog and PROG_MODE == "glide": dd = F.to_local((root - tgt)[None], yaw); past_p, fp = past_p - dd, fp - dd      # 路线相对的是还没靠过去的参照点
        fd = np.tile([math.sin(yaw0 - yaw), math.cos(yaw0 - yaw)], (NF, 1))
        if RUN and i == jpress:      # 实验 029：按键时由代码安排离地帧——步伐周期（模 π）走到训练数据离地时的中位值的那一刻，且离现在至少 RUN_PREP 帧；步频用最近 8 帧的平均
            rate = max(float(np.mean(dph[-8:])) if dph else 0.1, 1e-3); fr_ = ((rjs["phase"] - phase) % math.pi) / rate
            while fr_ < F.RUN_PREP: fr_ += math.pi / rate
            ja = i + int(round(fr_)); jo = ja - F.RUN_PREP; jb = ja + int(round((jump.get("tf") or rjs["tf"]) * F.FPS))
        jon = JP is not None or (RUN and ja is not None)
        jin = jon and jo <= i <= jb + F.JUMP_REC      # 正在跳（从预备开始到落地后 0.5 秒）
        if JP is not None and not prog and jo <= i <= jb + F.JUMP_REC + 45: fp = F.to_local(JP[i + 120 + np.array(F.FUTURE)] - JP[i + 120], yaw)      # 跳的路线：与训练时同一个函数
        if fut_pred is not None:
            pp, pd = fut_pred[:, :2], fut_pred[:, 2:]
            fp = pp + (fp - pp) * W_POS[:, None]; fd = pd + (fd - pd) * W_DIR[:, None]
            fd /= np.linalg.norm(fd, axis=1, keepdims=True) + 1e-8
        traj = np.concatenate([np.concatenate([past_p, fp]), np.concatenate([past_d, fd])], 1).reshape(-1)
        g = (0 if wfa else gait) if sp > 1e-6 else 0
        x = (np.concatenate([traj, pose, [float(g)], S["z"], [S["cad_of"](sp, g, dc)], ([(0.0 if jin else 1.0) * ld.step(want, sp, phase)] if ld else []), ((list(F.jump_hcols(JH, i, jo)) if JH is not None else list(F.jump_cols(i, jo, ja, jb)) if jon else [0.0] * F.D_JUMP) if F.D_JUMP else []), (list(_keyin(i)) if F.D_KEY else []), [math.sin(phase), math.cos(phase)]]).astype(np.float32) - S["xm"]) / S["xs"]
        with torch.no_grad():
            o, h = net.step(torch.from_numpy(x)[None], h)
        y = o[0].numpy() * S["ys"] + S["ym"]
        pose = y[:F.D_POSE]; dr = y[F.D_POSE:F.D_POSE + 3]
        con = 1 / (1 + np.exp(-y[F.D_POSE + 3:F.D_POSE + 7]))
        fut_pred = y[F.D_POSE + 7:F.D_POSE + 7 + NF * 4].reshape(NF, 4)
        phase += float(np.clip(y[-1], 0.0, 0.6)); dph.append(float(np.clip(y[-1], 0.0, 0.6)))
        root = (root + adv_) if prog else (root + F.to_world(dr[:2], yaw) + vp / F.FPS); yaw = yaw + float(dr[2])
        if ROOT_PLAN and pl is not None: root = S["r0"][t0] + pl.root
        vp = vp * math.exp(-1 / F.FPS / TAU_PUSH)
        hist.append((root.copy(), yaw)); hist = hist[-16:]
        if keys is not None and keys.get("pull") and KW:      # 实验 026：推理时修正（这一步输出的是第 i+1 帧）
            nk = [(k_, w_) for k_, w_ in KW if k_ >= i + 1]
            if nk and nk[0][0] - (i + 1) < keys["pull"]:
                u_ = 1 - (nk[0][0] - (i + 1)) / keys["pull"]; wt = u_ * u_ * (3 - 2 * u_)
                kl = F.key_cols(nk[0][1], root, yaw, 0.0)[:-1]; pose = pose.copy(); pose[:F.N_J * 3] = (1 - wt) * pose[:F.N_J * 3] + wt * kl
        lp = F.project(pose[:F.N_J * 3].reshape(F.N_J, 3), parents, canon)
        pose = np.concatenate([lp.reshape(-1), pose[F.N_J * 3:]])
        if JP is not None and jump.get("air") == "engine":      # 这一步输出的是第 i+1 帧
            if i + 1 == ja: ya = float(lp[0, 1])
            elif ja < i + 1 <= jb:
                tf_ = (jb - ja) / F.FPS; v0 = 0.5 * GRAV * tf_ + js["dy"] / tf_; hgt = lambda u: ya + v0 * u - 0.5 * GRAV * u * u; u1 = (i + 1 - ja) / F.FPS
                dy_ = hgt(u1) - lp[0, 1]; dvy = (hgt(u1) - hgt(u1 - 1 / F.FPS)) * F.FPS - pose[F.N_J * 3 + 1]
                lp = lp + np.array([0.0, dy_, 0.0]); pose = pose.copy(); pose[1:F.N_J * 3:3] += dy_; pose[F.N_J * 3 + 1::3] += dvy
        wxz = F.to_world(lp[:, [0, 2]], yaw); offs.append(float(np.hypot(lp[0, 0], lp[0, 2])))
        frames.append(np.stack([wxz[:, 0] + root[0], lp[:, 1], wxz[:, 1] + root[1]], 1)); cons.append(con); roots.append(np.r_[root, yaw])
        if prog: offp.append(float(np.linalg.norm(frames[-1][0, [0, 2]] - (tgt + adv_))))      # 骨盆离程序位置（下一帧的）；滑过去时参照点和程序位置不同
    rollout.rjinfo = (jpress, jo, ja, jb) if RUN else None
    rollout.offs = np.array(offs); rollout.offp = np.array(offp); rollout.kw = KW; rollout.jinfo = (jst, JR) if JP is not None and prog else None      # 每帧骨盆离参照点（程序位置或模型自己的根）的水平距离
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
