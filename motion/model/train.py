"""训练第一版行走模型：循环网络，输入期望轨迹和当前姿态，输出下一帧姿态。

用法: python model/train.py [--steps 20000] [--hidden 512] [--out runs/v0]
"""
from __future__ import annotations
import argparse, os, sys, time, json
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as Fn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as F
import lead as LD


class Net(nn.Module):
    def __init__(self, hidden=512, layers=2, d_in=None):
        super().__init__()
        self.enc = nn.Sequential(nn.Linear(d_in or F.D_IN, hidden), nn.ELU())
        self.gru = nn.GRU(hidden, hidden, num_layers=layers, batch_first=True)
        # 步伐周期信号在输出层再接入一次，避免它在网络深处被冲淡
        self.dec = nn.Sequential(nn.Linear(hidden + F.D_PHASE, hidden), nn.ELU(), nn.Linear(hidden, F.D_OUT))

    def step(self, x, h=None):
        o, h = self.gru(self.enc(x).unsqueeze(1), h)
        return self.dec(torch.cat([o.squeeze(1), x[:, -F.D_PHASE:]], 1)), h


class BranchNet(nn.Module):
    """实验 028：走跑模型（base，没有跳的输入）冻结不动，旁边加一个小的“跳分支”。
    输入 x 是带跳的四列的完整输入（已归一化；跳的四列不归一化，均值 0、尺度 1）。底座只看去掉这四列的输入，和原来逐位相同；
    分支看底座最上层的输出和完整输入，给出对整个输出的修正量。只在“正在跳”（第四列腾空时长 > 0，即从按键到落地后 0.5 秒）时加上，其余时刻输出就是底座的输出。"""
    def __init__(self, base, hidden=256):
        super().__init__()
        self.base = base
        for p_ in self.base.parameters(): p_.requires_grad_(False)
        self.j0 = F.D_IN - F.D_PHASE - F.D_KEY - F.D_JUMP; self.j1 = self.j0 + F.D_JUMP
        self.mlp = nn.Sequential(nn.Linear(base.gru.hidden_size + F.D_IN, hidden), nn.ELU(), nn.Linear(hidden, hidden), nn.ELU(), nn.Linear(hidden, F.D_OUT))
        nn.init.zeros_(self.mlp[-1].weight); nn.init.zeros_(self.mlp[-1].bias)      # 开始时修正量为 0，即和底座相同

    def step(self, x, h=None):
        xb = torch.cat([x[:, :self.j0], x[:, self.j1:]], 1)
        o, h = self.base.gru(self.base.enc(xb).unsqueeze(1), h); o = o.squeeze(1)
        out = self.base.dec(torch.cat([o, xb[:, -F.D_PHASE:]], 1))
        on = x[:, self.j1 - 1:self.j1] > 0
        return torch.where(on, out + self.mlp(torch.cat([o, x], 1)), out), h


def load_branch(run, dev="cpu"):
    """读实验 028 的模型：先读底座，再接上分支。返回 (BranchNet, ck)。"""
    ck = torch.load(os.path.join(run, "model.pt"), weights_only=False)
    cb = torch.load(os.path.join(ck["branch_of"], "model.pt"), weights_only=False)
    base = Net(cb["hidden"], d_in=cb["d_in"]); base.load_state_dict(cb["state"])
    net = BranchNet(base, ck["branch_hidden"]); net.mlp.load_state_dict(ck["state"]); return net.to(dev), ck


def build(dataset, val_frac=0.06, seed=0, jump_clips=True):
    d = np.load(dataset)
    P, st, gaits, mir = d["pos"], d["starts"], d["gaits"], d["mirror"]
    cw = d["weight"] if "weight" in d else np.where(gaits > 0, 8.0, 1.0)      # 每个片段被抽到的权重
    kind = d["kind"] if "kind" in d else np.zeros(len(gaits), int)             # 0 向前，1 后退，2 侧向，3 原地
    n_base = int(d["n_base"]) if "n_base" in d else len(gaits)
    n_all = int(d["n3"]) if "n3" in d else len(gaits)      # 实验 020：这之后的片段是"站着起跳"（kind 4）；没开 --jump 时不用它们，结果与 locomotion3 相同
    jev = d["jump_ev"] if "jump_ev" in d else None; n_use = len(gaits) if (F.D_JUMP and jump_clips) else n_all      # 实验 021：jump_clips=False 时保留四列输入（全 0）但不用跳的片段
    gaits, kind, cw = gaits[:n_use], kind[:n_use], cw[:n_use]
    canon = F.canon_lengths(P[:st[n_all]], d["parents"], mir)      # 所有片段统一成同一副骨架（标准骨长只用走跑片段算，加了跳也不变）
    rng = np.random.default_rng(seed)
    clips = []
    for i in range(n_use):
        c = F.project(P[st[i]:st[i + 1]], d["parents"], canon)
        c[:, :, 1] -= np.percentile(c[:, [4, 8], 1], 2)   # 骨长变了，重新对齐地面
        clips.append(c)
    sty = np.stack([F.style_raw(c) for c in clips])
    # 体态按"同一步态的人群"标准化：0 表示这种步态下的平均体态
    # 只用向前走/跑的片段算：加入后退、侧走之后，旋钮的含义和以前保持一致
    sstat = {g: (sty[(gaits == g) & (kind == 0)].mean(0), sty[(gaits == g) & (kind == 0)].std(0)) for g in (0, 1)}
    val = set(rng.choice(n_base, int(n_base * val_frac), replace=False).tolist())      # 原有片段的验证集划分不变
    if n_base < n_all: val |= set((n_base + rng.choice(n_all - n_base, max(1, int((n_all - n_base) * val_frac)), replace=False)).tolist())
    if n_use > n_all:      # 跳的片段单独抽验证集，原来的划分不变；实验 029：跑动中起跳（kind 5）只有 10 段，全部用来训练
        sj = [j for j in range(n_all, n_use) if kind[j] != 5]
        if len(sj) == n_use - n_all: val |= set((n_all + np.random.default_rng(seed + 1).choice(n_use - n_all, max(1, int((n_use - n_all) * val_frac)), replace=False)).tolist())
        else: val |= set(int(v) for v in np.random.default_rng(seed + 1).choice(sj, max(1, int(len(sj) * val_frac)), replace=False))
    parts = {"train": ([], [], [], [], []), "val": ([], [], [], [], [])}; isj = {"train": [], "val": []}; rj = np.random.default_rng(20); jst = []; jhp = []; rst = []
    for i in range(n_use):
        c = clips[i]; g_ = int(gaits[i]); z_ = (sty[i] - sstat[g_][0]) / sstat[g_][1]
        if i >= n_all and kind[i] == 5:      # 实验 029：一次跑动中起跳。整段按跑（步态 1、体态旋钮取平均），位置和步伐周期照真人动作算，只多跳的四列输入；左右镜像各一份
            o_, a_, b_ = (int(v) for v in jev[i])
            for clip in (c, F.mirror(c, mir)):
                x, y = F.extract(clip, 1, (0.0, 0.0), jump=(o_, a_, b_), moving=True); k_ = "val" if i in val else "train"
                if k_ == "train": rst.append(((b_ - a_) / F.FPS, float(np.arctan2(x[a_, -2], x[a_, -1]) % np.pi)))      # 腾空秒、离地那一帧的步伐周期（模 π：左右脚各差半个周期）
                xs, ys, lens, gs, vs = parts[k_]; xs.append(x); ys.append(y); lens.append(len(x)); gs.append(1); vs.append(float(cw[i])); isj[k_].append(np.ones(len(x), bool))
            continue
        if i >= n_all:      # 一次站着起跳：体态旋钮取平均值；周期在落地前固定，取 3 个随机值各做一份（站着的时候周期可以停在任何值）
            o_, a_, b_ = (int(v) for v in jev[i]); e_ = min(b_ + F.JUMP_REC, len(c) - 1)
            if i not in val and F.JUMP_MODE == 2: jhp.append(F.jump_hparams(c[:, 0, 1].astype(np.float64), o_, a_, b_))      # 实验 025：高度路线的参数，运行时用中位数
            if i not in val: jst.append(((a_ - o_) / F.FPS, (b_ - a_) / F.FPS, float(c[b_, 0, 1] - c[a_, 0, 1]), float(np.linalg.norm(c[e_, 0, [0, 2]] - c[o_, 0, [0, 2]]))))
            for clip in (c, F.mirror(c, mir)):
                for ph0 in rj.uniform(0, 2 * np.pi, 3):
                    x, y = F.extract(clip, 0, (0.0, 0.0), jump=(o_, a_, b_), phase0=float(ph0)); k_ = "val" if i in val else "train"
                    xs, ys, lens, gs, vs = parts[k_]; xs.append(x); ys.append(y); lens.append(len(x)); gs.append(0); vs.append(float(cw[i])); isj[k_].append(np.ones(len(x), bool))
            continue
        lab = LD.labels(c) if F.D_LEAD else None; n_lead = (n_lead if i else 0) + (lab[3] if lab else 0)
        for mi_, (clip, lb) in enumerate(((c, lab), (F.mirror(c, mir), LD.mirrored(lab) if lab else None))):
            r = F.extract(clip, g_, z_, side=(kind[i] == 2), lead=lb[:3] if lb else None, keys=(i * 2 + mi_) if F.D_KEY else None)      # 实验 026：每个片段（含镜像）用自己的种子抽关键帧
            if r is None: continue
            x, y = r
            xs, ys, lens, gs, vs = parts["val" if i in val else "train"]
            xs.append(x); ys.append(y); lens.append(len(x)); gs.append(int(gaits[i]))
            vs.append(float(cw[i])); isj["val" if i in val else "train"].append(np.zeros(len(x), bool))
    out = {k: (np.concatenate(v[0]), np.concatenate(v[1]), np.array(v[2]), np.array(v[3]), np.array(v[4])) for k, v in parts.items()}
    # 各速度下"匀速直行"的典型步频，生成时作为默认值
    CC = F.D_TRAJ + F.D_POSE + F.D_GAIT + F.D_STYLE
    out["is_jump"] = np.concatenate(isj["train"])      # 每个训练帧是不是来自跳的片段
    out["is_jump_val"] = np.concatenate(isj["val"])
    nj_ = ~np.concatenate(isj["train"]); X, Y = out["train"][0][nj_], out["train"][1][nj_]; gcol = X[:, F.D_TRAJ + F.D_POSE]      # 默认步频只用走跑的帧算
    if jst:
        jst = np.array(jst); out["jump_stats"] = dict(tp=float(np.median(jst[:, 0])), tf=float(np.median(jst[:, 1])), dy=float(np.median(jst[:, 2])), d=float(np.median(jst[:, 3])), n=len(jst))
        if jhp: out["jump_stats"]["h"] = {k: float(np.median([p_[k] for p_ in jhp])) for k in F.H_KEYS}; print("高度路线参数（中位）：", {k: round(v, 3) for k, v in out["jump_stats"]["h"].items()}, flush=True)
        if rst:
            rs = np.array(rst); out["jump_stats"]["run"] = dict(tf=float(np.median(rs[:, 0])), phase=float(np.median(rs[:, 1])), prep=F.RUN_PREP / F.FPS, n=len(rs) // 2)
            print(f"跑动中起跳：训练 {len(rs) // 2} 次（左右镜像各一份）；中位 腾空 {out['jump_stats']['run']['tf']:.2f} 秒，离地时步伐周期（模 180°）{np.degrees(out['jump_stats']['run']['phase']):.1f}°（{np.degrees(rs[:, 1].min()):.0f}–{np.degrees(rs[:, 1].max()):.0f}）", flush=True)
        fr = np.concatenate(isj["train"]); print(f"站着起跳：训练 {len(jst)} 次（每次 6 份：左右镜像 × 3 个周期值），占训练帧的 {100 * fr.mean():.1f}%；中位 预备 {out['jump_stats']['tp']:.2f} 秒 腾空 {out['jump_stats']['tf']:.2f} 秒 落地比离地 {out['jump_stats']['dy']:+.3f} 米 总位移 {out['jump_stats']['d']:.2f} 米", flush=True)
    k = np.ones(15) / 15
    spd = np.convolve(np.linalg.norm(Y[:, F.D_POSE:F.D_POSE + 2], axis=1) * F.FPS, k, "same")
    turn = np.abs(np.convolve(Y[:, F.D_POSE + 2] * F.FPS, k, "same"))      # 先平均再取绝对值：跑步时躯干左右扭动不算转弯
    # 移动方向相对身体：0 向前，1 向后，2 侧向
    vloc = np.stack([np.convolve(Y[:, F.D_POSE + k_] * F.FPS, k, "same") for k_ in (0, 1)], 1)
    dirc = np.where(np.abs(vloc[:, 0]) > np.abs(vloc[:, 1]), 2, np.where(vloc[:, 1] < 0, 1, 0))
    curve = []
    for g_, edges in ((0, np.arange(0.3, 2.01, 0.2)), (1, np.arange(1.2, 4.61, 0.4))):
        pts = [(0.0, 0.0)] if g_ == 0 else []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (gcol == g_) & (spd >= lo) & (spd < hi) & (turn < 0.2) & (dirc == 0)
            if m.sum() >= 200: pts.append(((lo + hi) / 2, float(np.median(X[m, CC]))))
        pts = np.array(pts); pts[:, 1] = np.maximum.accumulate(pts[:, 1])      # 步频随速度只增不减
        c = np.full((12, 2), np.nan); c[:len(pts)] = pts; curve.append(c)
    out["cad_curve"] = np.stack(curve)
    # 后退和侧向各自的默认步频（步态 × 方向）；向前的仍用上面那两条
    cdir = np.full((2, 3, 12, 2), np.nan); cdir[:, 0] = out["cad_curve"]
    for g_ in (0, 1):
        for dc in (1, 2):
            pts = [(0.0, 0.0)] if g_ == 0 else []
            edges = np.arange(0.2, 2.41, 0.2)
            for lo, hi in zip(edges[:-1], edges[1:]):
                m = (gcol == g_) & (spd >= lo) & (spd < hi) & (turn < 0.2) & (dirc == dc)
                if m.sum() >= 200: pts.append(((lo + hi) / 2, float(np.median(X[m, CC]))))
            if len(pts) > 1:
                pts = np.array(pts); pts[:, 1] = np.maximum.accumulate(pts[:, 1]); cdir[g_, dc, :len(pts)] = pts[:12]
    out["cad_curve_dir"] = cdir
    if F.D_LEAD: print(f"起步标注：{n_lead} 次（加镜像后左右各 {n_lead} 次）；先迈脚这一列非零的帧占训练帧的 {100 * float((out['train'][0][:, -F.D_PHASE - F.D_KEY - F.D_JUMP - 1] != 0).mean()):.2f}%", flush=True)
    out["bone_len"] = canon; out["style_stats"] = np.stack([np.stack(sstat[0]), np.stack(sstat[1])])   # (步态, 均值/标准差, 2)
    return out


def windows(lens, gaits, speeds, L):
    off = np.concatenate([[0], np.cumsum(lens)])
    starts, w = [], []
    for i, n in enumerate(lens):
        if n < L: continue
        s = np.arange(0, n - L + 1)
        starts.append(off[i] + s); w.append(np.full(len(s), speeds[i]))   # speeds 这一列现在存的是抽样权重
    return np.concatenate(starts), np.concatenate(w)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="dataset/locomotion2.npz")
    ap.add_argument("--out", default="runs/v0")
    ap.add_argument("--steps", type=int, default=20000)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--len", type=int, default=30)
    ap.add_argument("--long", type=int, default=90, help="长序列的帧数，与短序列各占一半")
    ap.add_argument("--mid", type=int, default=48, help="中等长度序列：多数跑步片段不足 3 秒，只能进这一档")
    ap.add_argument("--self_phase", type=int, default=0, help="训练时步伐周期由模型自己累加（试过，慢走变差，默认关）")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--proj", type=int, default=1, help="自己接自己时先把骨长拉回标准值再喂回（与生成时一致）")
    ap.add_argument("--hidden", type=int, default=512)
    ap.add_argument("--skate", type=float, default=0.0, help="着地时脚的世界位移、脚高与真实值的偏差的损失权重（试过 1.0 和 0.3：脚滑只降一点，步幅和速度跟随变差，默认关）")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--rootrel", type=float, default=0.0, help="根位移的相对误差损失：按当时的真实速度归一，站着不动时的一点漂移也会被重罚")
    ap.add_argument("--jump_clips", type=int, default=1, help="实验 021：0 = 开着 --jump 的四列输入但不用跳的片段")
    ap.add_argument("--norm_loco", type=int, default=0, help="实验 021：1 = 输入输出的归一化只用走跑的帧算")
    ap.add_argument("--prog_root", type=int, default=0, help="实验 022：1 = 水平位置由程序定。姿态相对强平滑的路线（要同时给 --ctrl_sigma）；自己接自己时位置始终用数据里的路线，只有朝向用模型自己的")
    ap.add_argument("--stand_boost_jump", type=int, default=1, help="实验 021：0 = 跳的片段里的站立窗口不参加 --stand_boost 的加权")
    ap.add_argument("--stand_boost", type=float, default=1.0, help="平均速度低于 0.15 米/秒的训练窗口被抽到的权重倍数（站立帧只占约百分之四）")
    ap.add_argument("--fast_boost", type=float, default=1.0, help="实验 030：平均速度在 2.4–3.2 米/秒、且不在跳的片段里的训练窗口，抽样权重乘这个倍数（快跑数据很少）")
    ap.add_argument("--init", default="", help="从已有模型继续训练（微调）")
    ap.add_argument("--p_self_min", type=float, default=0.0, help="自接概率的下限；微调时设 1")
    ap.add_argument("--teacher", default="", help="蒸馏：老师模型的目录。学生每一步看到什么输入，老师也看同样的输入，学生学老师的输出")
    ap.add_argument("--distill", type=float, default=1.0, help="向老师学的损失权重（给了 --teacher 才生效）")
    ap.add_argument("--rootrel_data", type=int, default=0, help="蒸馏时相对根位移损失以真实数据为准（默认以老师为准）")
    ap.add_argument("--ctrl_sigma", type=float, default=0.0, help="未来路线改用更强的平滑（帧）；0 表示不改")
    ap.add_argument("--self_past", type=int, default=0, help="自己接自己的时候，输入里“过去走过的路”也用模型自己走出来的（与生成时一致）；默认仍用真实数据的")
    ap.add_argument("--data_w", type=float, default=1.0, help="向真实数据学的损失权重；蒸馏时可调低")
    ap.add_argument("--keys", type=int, default=0, help="实验 026：1 = 多 67 个输入：下一个关键姿态（22 个关节在当前局部系里的位置）和离它的秒数（见 features.key_cols）")
    ap.add_argument("--jump", type=int, default=0, help="实验 020：1 = 多四个输入“跳”（进度，见 features.jump_cols），并用上数据集里站着起跳的片段；实验 025：2 = 换成十列程序给的骨盆高度路线（features.jump_height）")
    ap.add_argument("--branch", default="", help="实验 028：底座模型的目录（没有跳的输入）。底座冻结，只训练一个小的跳分支，训练窗口只取跳的片段；要同时给 --jump 1")
    ap.add_argument("--branch_hidden", type=int, default=256)
    ap.add_argument("--lead", type=int, default=0, help="实验 015：多一个输入“起步先迈哪只脚”，同时起步段的未来路线只保留沿前进方向的位移（见 lead.py）")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)        # 只影响网络初始值和抽样顺序；验证集划分固定不变

    F.CTRL_SIGMA = a.ctrl_sigma or None; F.set_lead(a.lead); F.set_jump(a.jump); F.set_keys(a.keys); F.PROG_ROOT = bool(a.prog_root)
    assert not a.prog_root or (a.ctrl_sigma and a.self_past), "--prog_root 要和 --ctrl_sigma、--self_past 1 一起用"      # 实验 024 起支持 --jump（跳的片段里程序位置见 features.jump_ref）
    data = build(a.dataset, jump_clips=bool(a.jump_clips))
    Xtr, Ytr, ltr, gtr, vtr = data["train"]; Xva, Yva, lva, gva, vva = data["val"]; Yspd = Ytr
    if a.prog_root:      # 默认步频曲线、“站立窗口”的判断仍按原来的根轨迹算，和不开这个开关时逐位相同（只改一样）
        F.PROG_ROOT = False; ref = build(a.dataset, jump_clips=bool(a.jump_clips)); F.PROG_ROOT = True
        data["cad_curve"], data["cad_curve_dir"] = ref["cad_curve"], ref["cad_curve_dir"]; Yspd = ref["train"][1]; assert len(Yspd) == len(Ytr)
    C0, C1 = F.D_POSE + F.D_ROOT, F.D_POSE + F.D_ROOT + F.D_CONTACT      # 着地标签所在的列
    x_mean, x_std = Xtr.mean(0), np.maximum(Xtr.std(0), 0.02)
    y_mean, y_std = Ytr.mean(0), np.maximum(Ytr.std(0), 0.02)
    if a.norm_loco and data["is_jump"].any():      # 实验 021：归一化的均值和尺度只用走跑的帧算（跳的四列输入除外，它们在走跑的帧里恒为 0）
        lo_ = ~data["is_jump"]; JC = slice(F.D_IN - F.D_PHASE - F.D_KEY - F.D_JUMP, F.D_IN - F.D_PHASE - F.D_KEY); keep = (x_mean[JC].copy(), x_std[JC].copy())
        x_mean, x_std = Xtr[lo_].mean(0), np.maximum(Xtr[lo_].std(0), 0.02); x_mean[JC], x_std[JC] = keep
        y_mean, y_std = Ytr[lo_].mean(0), np.maximum(Ytr[lo_].std(0), 0.02)
    y_mean[C0:C1], y_std[C0:C1] = 0, 1
    T = lambda v: torch.tensor(v, dtype=torch.float32, device=dev)
    xm, xs, ym, ys = T(x_mean), T(x_std), T(y_mean), T(y_std)
    Xtr_t, Ytr_t = (T(Xtr) - xm) / xs, (T(Ytr) - ym) / ys
    Xva_t, Yva_t = (T(Xva) - xm) / xs, (T(Yva) - ym) / ys
    st_tr, w_tr = windows(ltr, gtr, vtr, a.len); st_va, _ = windows(lva, gva, vva, a.long)
    st_tr_t, w_tr_t, st_va_t = torch.tensor(st_tr, device=dev), T(w_tr), torch.tensor(st_va, device=dev)
    st_lg, w_lg = windows(ltr, gtr, vtr, a.long)
    st_lg_t, w_lg_t = torch.tensor(st_lg, device=dev), T(w_lg)
    st_md, w_md = windows(ltr, gtr, vtr, a.mid)
    if a.stand_boost != 1.0:
        cs = np.concatenate([[0.0], np.cumsum(np.linalg.norm(Yspd[:, F.D_POSE:F.D_POSE + 2], axis=1) * F.FPS)])
        for st_, w_, L_ in ((st_tr, w_tr, a.len), (st_md, w_md, a.mid), (st_lg, w_lg, a.long)):
            slow = (cs[st_ + L_] - cs[st_]) / L_ < 0.15
            if not a.stand_boost_jump: slow &= ~data["is_jump"][st_]      # 实验 021：跳的片段里站着的窗口不加权
            w_[slow] *= a.stand_boost
            print(f"{L_} 帧窗口中站立的占 {slow.mean()*100:.1f}%，加权后占 {w_[slow].sum()/w_.sum()*100:.1f}%", flush=True)
        w_tr_t, w_lg_t = T(w_tr), T(w_lg)
    if a.fast_boost != 1.0:      # 实验 030：快跑窗口加权（与 --stand_boost 同一做法；三档窗口都算）
        cs = np.concatenate([[0.0], np.cumsum(np.linalg.norm(Yspd[:, F.D_POSE:F.D_POSE + 2], axis=1) * F.FPS)])
        for st_, w_, L_ in ((st_tr, w_tr, a.len), (st_md, w_md, a.mid), (st_lg, w_lg, a.long)):
            v_ = (cs[st_ + L_] - cs[st_]) / L_
            fast = (v_ >= 2.4) & (v_ <= 3.2) & ~data["is_jump"][st_]
            before = w_[fast].sum() / w_.sum()
            w_[fast] *= a.fast_boost
            print(f"{L_} 帧窗口中快跑（2.4–3.2 米/秒，不含跳）的占 {fast.mean()*100:.1f}%，按权重 {before*100:.1f}%，加权后 {w_[fast].sum()/w_.sum()*100:.1f}%", flush=True)
        w_tr_t, w_lg_t = T(w_tr), T(w_lg)
    if a.branch:      # 实验 028：只用跳的片段里的窗口（走跑的窗口里分支不起作用，梯度为 0）
        ij, ijv = data["is_jump"], data["is_jump_val"]
        st_tr, w_tr = st_tr[ij[st_tr]], w_tr[ij[st_tr]]; st_md, w_md = st_md[ij[st_md]], w_md[ij[st_md]]; st_lg, w_lg = st_lg[ij[st_lg]], w_lg[ij[st_lg]]; st_va = st_va[ijv[st_va]]
        st_tr_t, w_tr_t, st_lg_t, w_lg_t, st_va_t = torch.tensor(st_tr, device=dev), T(w_tr), torch.tensor(st_lg, device=dev), T(w_lg), torch.tensor(st_va, device=dev)
        print(f"跳分支：训练窗口 短 {len(st_tr)} 中 {len(st_md)} 长 {len(st_lg)}，验证窗口 {len(st_va)}", flush=True)
    st_md_t, w_md_t = torch.tensor(st_md, device=dev), T(w_md)
    for nm, L in (("短", a.len), ("中", a.mid), ("长", a.long)):
        n_run = sum(1 for n, g in zip(ltr, gtr) if g and n >= L)
        print(f"{nm}序列 {L} 帧：可用跑步片段 {n_run}", flush=True)
    print("体态统计 走: 前倾 %.1f±%.1f 度 摆臂 %.1f±%.1f 厘米；跑: 前倾 %.1f±%.1f 摆臂 %.1f±%.1f" % tuple(np.stack([data["style_stats"][:, 0], data["style_stats"][:, 1]], -1).reshape(-1)), flush=True)
    for g_, nm in ((0, "走"), (1, "跑")):
        c = data["cad_curve"][g_]; c = c[~np.isnan(c[:, 0])]
        print(f"默认步频（{nm}）: " + " ".join(f"{v:.1f}米/秒→{f:.2f}" for v, f in c), flush=True)
        for dc, dn in ((1, "后退"), (2, "侧向")):
            c = data["cad_curve_dir"][g_, dc]; c = c[~np.isnan(c[:, 0])]
            if len(c): print(f"默认步频（{nm}·{dn}）: " + " ".join(f"{v:.1f}米/秒→{f:.2f}" for v, f in c), flush=True)
    print(f"设备 {dev}；训练帧 {len(Xtr)}，验证帧 {len(Xva)}；训练窗口 {len(st_tr)}，验证窗口 {len(st_va)}", flush=True)

    net = Net(a.hidden).to(dev); bck = None
    if a.branch:
        assert F.D_JUMP == 4 and not a.teacher, "--branch 要和 --jump 1 一起用"
        bck = torch.load(os.path.join(a.branch, "model.pt"), weights_only=False)
        assert bck["d_in"] == F.D_IN - F.D_JUMP and not bck.get("jump") and bool(bck.get("prog_root")) == bool(a.prog_root) and bck.get("lead") == a.lead
        base = Net(bck["hidden"], d_in=bck["d_in"]); base.load_state_dict(bck["state"]); net = BranchNet(base, a.branch_hidden).to(dev)
        JC = slice(F.D_IN - F.D_PHASE - F.D_KEY - F.D_JUMP, F.D_IN - F.D_PHASE - F.D_KEY)
        x_mean = np.insert(bck["x_mean"], JC.start, np.zeros(F.D_JUMP, np.float32)); x_std = np.insert(bck["x_std"], JC.start, np.ones(F.D_JUMP, np.float32))      # 底座的归一化不变；跳的四列不归一化
        y_mean, y_std = bck["y_mean"], bck["y_std"]
        xm, xs, ym, ys = T(x_mean), T(x_std), T(y_mean), T(y_std)
        Xtr_t, Ytr_t = (T(Xtr) - xm) / xs, (T(Ytr) - ym) / ys; Xva_t, Yva_t = (T(Xva) - xm) / xs, (T(Yva) - ym) / ys
        for k_ in ("cad_curve", "cad_curve_dir", "style_stats", "bone_len"): data[k_] = bck[k_]      # 走跑用到的统计全部沿用底座的
        print("跳分支，底座", a.branch, flush=True)
        if a.init: ck0 = torch.load(os.path.join(a.init, "model.pt"), weights_only=False); assert ck0["branch_of"] == a.branch; net.mlp.load_state_dict(ck0["state"]); print("从", a.init, "继续训练", flush=True)
    if a.init and not a.branch:
        ck0 = torch.load(os.path.join(a.init, "model.pt"), weights_only=False); net.load_state_dict(ck0["state"])
        # 沿用原模型的归一化统计，否则权重对不上
        x_mean, x_std, y_mean, y_std = ck0["x_mean"], ck0["x_std"], ck0["y_mean"], ck0["y_std"]
        xm, xs, ym, ys = T(x_mean), T(x_std), T(y_mean), T(y_std)
        Xtr_t, Ytr_t = (T(Xtr) - xm) / xs, (T(Ytr) - ym) / ys; Xva_t, Yva_t = (T(Xva) - xm) / xs, (T(Yva) - ym) / ys
        print("从", a.init, "继续训练", flush=True)
    teacher = None
    if a.teacher:
        ckt = torch.load(os.path.join(a.teacher, "model.pt"), weights_only=False)
        teacher = Net(ckt["hidden"]).to(dev); teacher.load_state_dict(ckt["state"]); teacher.eval()
        for p_ in teacher.parameters(): p_.requires_grad_(False)
        # 学生用老师的归一化统计，两者才能吃同一份输入、比同一种输出
        x_mean, x_std, y_mean, y_std = ckt["x_mean"], ckt["x_std"], ckt["y_mean"], ckt["y_std"]
        xm, xs, ym, ys = T(x_mean), T(x_std), T(y_mean), T(y_std)
        Xtr_t, Ytr_t = (T(Xtr) - xm) / xs, (T(Ytr) - ym) / ys; Xva_t, Yva_t = (T(Xva) - xm) / xs, (T(Yva) - ym) / ys
        print("老师", a.teacher, "隐藏层", ckt["hidden"], flush=True)
    n_par = sum(p.numel() for p in net.parameters())
    print(f"参数量 {n_par/1e6:.2f} 百万" + (f"（其中跳分支 {sum(p.numel() for p in net.mlp.parameters())/1e6:.3f} 百万，只训练它）" if a.branch else ""), flush=True)
    opt = torch.optim.AdamW([p_ for p_ in net.parameters() if p_.requires_grad], lr=a.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=a.lr, total_steps=a.steps, pct_start=0.05)
    wcol = torch.ones(F.D_OUT, device=dev)
    wcol[F.D_POSE:C0] = 3.0          # 根位移最重要：错了会越走越歪
    wcol[C1:] = 0.5
    wcol[-1] = 3.0                   # 步伐周期的推进量
    ar, ar_lg, ar_md = torch.arange(a.len, device=dev), torch.arange(a.long, device=dev), torch.arange(a.mid, device=dev)
    PH = slice(F.D_IN - F.D_PHASE, F.D_IN); GT = slice(F.D_TRAJ + F.D_POSE, F.D_IN - F.D_PHASE)
    PS = slice(F.D_TRAJ, F.D_TRAJ + F.D_POSE)
    par = [int(v) for v in np.load(a.dataset)["parents"]]; blen = T(data["bone_len"])
    anc = np.zeros((F.N_J, F.N_J), np.float32)
    for j in range(F.N_J):
        k = j
        while k >= 0: anc[j, k] = 1; k = par[k]
    anc = T(anc); par[0] = 0
    pose_in_scale = (ys[:F.D_POSE] / xs[PS]), ((ym[:F.D_POSE] - xm[PS]) / xs[PS])

    FJ = torch.tensor(F.FEET, device=dev)

    def foot_move(p_prev, p_next, dr):
        """脚在世界里一帧的位移（在前一帧的局部系里表达）。p_*: (B,132) 原始单位；dr: (B,3) 根位移。"""
        a = p_prev[:, :F.N_J * 3].reshape(-1, F.N_J, 3)[:, FJ]; b = p_next[:, :F.N_J * 3].reshape(-1, F.N_J, 3)[:, FJ]
        c, s_ = torch.cos(dr[:, 2:3]), torch.sin(dr[:, 2:3])
        x = c * b[..., 0] + s_ * b[..., 2] + dr[:, 0:1]; z = -s_ * b[..., 0] + c * b[..., 2] + dr[:, 1:2]
        return torch.stack([x - a[..., 0], b[..., 1] - a[..., 1], z - a[..., 2]], -1), b[..., 1]

    def rollout(X, Y, p_self, noise=0.0, distill=0.0):
        """X,Y: (B,L,D)。p_self: 用模型自己上一步输出作为姿态输入的概率。"""
        B = X.shape[0]; h = None; ht = None; pose = X[:, 0, PS]; loss_m = loss_c = 0.0; dw = a.data_w if distill else 1.0
        true_phi = lambda t: torch.atan2(X[:, t, -2] * xs[-2] + xm[-2], X[:, t, -1] * xs[-1] + xm[-1])
        phi = true_phi(0)
        # 自己走出来的根轨迹和真实的根轨迹，都放在窗口第一帧的局部系里
        NP = len(F.PAST) * 4; R = torch.zeros(B, 2, device=X.device); Yw = torch.zeros(B, device=X.device); Rt, Yt = R, Yw; hist = []
        rot = lambda v, c, s_: torch.stack([v[:, 0] * c - v[:, 1] * s_, v[:, 0] * s_ + v[:, 1] * c], 1)      # 世界→局部用 (cos, sin)；局部→世界用 (cos, -sin)
        for t in range(X.shape[1]):
            ph = (torch.stack([torch.sin(phi), torch.cos(phi)], 1) - xm[PH]) / xs[PH]
            traj_in = X[:, t, :F.D_TRAJ]
            if a.self_past:
                hist.append((R, Yw))
                if t > 0:
                    tr = (X[:, t, :NP] * xs[:NP] + xm[:NP]).reshape(B, len(F.PAST), 4); pts = []
                    for k_, o_ in enumerate(F.PAST):
                        if t + o_ >= 0: Pw, Ys = hist[t + o_]
                        else:       # 窗口开始之前的点：取真实的，按真实轨迹放回世界
                            Pw = Rt + rot(tr[:, k_, :2], torch.cos(Yt), -torch.sin(Yt)); Ys = Yt + torch.atan2(tr[:, k_, 2], tr[:, k_, 3])
                        pts += [rot(Pw - R, torch.cos(Yw), torch.sin(Yw)), torch.sin(Ys - Yw)[:, None], torch.cos(Ys - Yw)[:, None]]
                    own_past = ((torch.cat(pts, 1) - xm[:NP]) / xs[:NP]).detach()
                    if p_self == 0 and not noise: rollout.chk = max(getattr(rollout, "chk", 0.0), float(((own_past - X[:, t, :NP]) * xs[:NP]).abs().max()))
                    traj_in = torch.cat([own_past, X[:, t, NP:F.D_TRAJ]], 1)
            inp = torch.cat([traj_in, pose, X[:, t, GT], ph], 1)
            if noise: inp = inp + noise * torch.randn_like(inp)
            out, h = net.step(inp, h)
            tgt = Y[:, t]
            mse = ((out - tgt) ** 2 * wcol)
            loss_m = loss_m + dw * (mse[:, :C0].mean() + mse[:, C1:].mean())
            loss_c = loss_c + dw * Fn.binary_cross_entropy_with_logits(out[:, C0:C1], tgt[:, C0:C1])
            if distill:
                with torch.no_grad(): tout, ht = teacher.step(inp, ht)
                mt = ((out - tout) ** 2 * wcol)
                loss_m = loss_m + distill * (mt[:, :C0].mean() + mt[:, C1:].mean())
                loss_c = loss_c + distill * Fn.binary_cross_entropy_with_logits(out[:, C0:C1], torch.sigmoid(tout[:, C0:C1]))
                if not a.rootrel_data: tgt = tout          # 下面的相对根位移损失也以老师为准（--rootrel_data 1 则以真实数据为准）
            raw = out[:, :F.D_POSE] * ys[:F.D_POSE] + ym[:F.D_POSE]
            if a.rootrel:
                dp = (out[:, F.D_POSE:F.D_POSE + 2] * ys[F.D_POSE:F.D_POSE + 2] + ym[F.D_POSE:F.D_POSE + 2]) * F.FPS
                dt_ = (tgt[:, F.D_POSE:F.D_POSE + 2] * ys[F.D_POSE:F.D_POSE + 2] + ym[F.D_POSE:F.D_POSE + 2]) * F.FPS
                loss_m = loss_m + a.rootrel * (((dp - dt_) ** 2).sum(1) / (dt_.norm(dim=1) + 0.15) ** 2).mean()
            if a.skate:
                # 着地的脚：从上一帧（喂进来的姿态）到这一帧（输出）在世界里的位移、以及脚高，都要和真实一致
                un = lambda v, m_, s__: v * s__ + m_
                mv, hy = foot_move(un(pose, xm[PS], xs[PS]), raw, un(out[:, F.D_POSE:C0], ym[F.D_POSE:C0], ys[F.D_POSE:C0]))
                mv_t, hy_t = foot_move(un(X[:, t, PS], xm[PS], xs[PS]), un(tgt[:, :F.D_POSE], ym[:F.D_POSE], ys[:F.D_POSE]), un(tgt[:, F.D_POSE:C0], ym[F.D_POSE:C0], ys[F.D_POSE:C0]))
                con = tgt[:, C0:C1]
                sk = (con * (((mv - mv_t) * F.FPS / 0.15) ** 2).sum(-1)).mean() + (con * ((hy - hy_t) / 0.03) ** 2).mean()
                loss_m = loss_m + a.skate * sk
            if t + 1 < X.shape[1]:
                if a.proj:
                    q = raw[:, :F.N_J * 3].reshape(B, F.N_J, 3)
                    dv = q - q[:, par]; off = dv / (dv.norm(dim=2, keepdim=True) + 1e-6) * blen[None, :, None]
                    off = torch.cat([q[:, :1], off[:, 1:]], 1)             # 骨盆保持原位，其余关节 = 沿途各骨的标准长度向量之和
                    raw = torch.cat([torch.einsum("jk,bkc->bjc", anc, off).reshape(B, -1), raw[:, F.N_J * 3:]], 1)
                    own = (raw - xm[PS]) / xs[PS]
                else:
                    own = out[:, :F.D_POSE] * pose_in_scale[0] + pose_in_scale[1]
                use = (torch.rand(B, 1, device=X.device) < p_self).float()
                pose = use * own + (1 - use) * X[:, t + 1, PS]
                if a.self_past:
                    RS = slice(F.D_POSE, F.D_POSE + 3); dt = Y[:, t, RS] * ys[RS] + ym[RS]
                    dm = (use * (out[:, RS] * ys[RS] + ym[RS]) + (1 - use) * dt).detach()
                    R = R + rot(dm[:, :2], torch.cos(Yw), -torch.sin(Yw)); Yw = Yw + dm[:, 2]
                    Rt = Rt + rot(dt[:, :2], torch.cos(Yt), -torch.sin(Yt)); Yt = Yt + dt[:, 2]
                    if a.prog_root: R = Rt      # 实验 022：位置不是模型走出来的，是程序给的

                # 步伐周期也由模型自己累加（与生成时一致），这样它推进得不准会在后续姿态上受罚
                own_phi = phi + torch.clamp(out[:, -1] * ys[-1] + ym[-1], 0.0, 0.6)
                phi = torch.where(use[:, 0] > 0, own_phi, true_phi(t + 1)) if a.self_phase else true_phi(t + 1)
        n = X.shape[1]
        return loss_m / n, loss_c / n

    def evaluate():
        net.eval(); out = {}
        with torch.no_grad():
            idx = st_va_t[torch.randperm(len(st_va_t), device=dev)[:1024]][:, None] + ar_lg
            X, Y = Xva_t[idx], Yva_t[idx]
            for name, p in (("给标准答案", 0.0), ("自己接自己", 1.0)):
                m, c = rollout(X, Y, p); out[name] = (m.item(), c.item())
        net.train(); return out

    t0 = time.time(); log = []
    for step in range(1, a.steps + 1):
        frac = step / a.steps
        p_self = max(a.p_self_min, float(np.clip((frac - 0.1) / 0.5, 0, 1)))
        if step % 3 == 0:
            idx = st_tr_t[torch.multinomial(w_tr_t, a.batch, replacement=True)][:, None] + ar
        elif step % 3 == 1:
            idx = st_md_t[torch.multinomial(w_md_t, a.batch * 3 // 4, replacement=True)][:, None] + ar_md
        else:
            idx = st_lg_t[torch.multinomial(w_lg_t, a.batch // 2, replacement=True)][:, None] + ar_lg
        m, c = rollout(Xtr_t[idx], Ytr_t[idx], p_self, noise=0.03, distill=a.distill if teacher is not None else 0.0)
        loss = m + 0.2 * c
        opt.zero_grad(set_to_none=True); loss.backward()
        nn.utils.clip_grad_norm_([p_ for p_ in net.parameters() if p_.requires_grad], 1.0); opt.step(); sched.step()
        if step % 1000 == 0 or step == 1:
            ev = evaluate()
            if a.self_past and step == 1: print(f"核对：全用真实数据时，按轨迹重算的过去点与数据里的最大相差 {getattr(rollout, 'chk', float('nan')) * 100:.3f} 厘米（朝向按 sin/cos 同量级）", flush=True)
            rec = dict(step=step, p_self=round(p_self, 2), train=round(m.item(), 4),
                       val_tf=round(ev["给标准答案"][0], 4), val_ar=round(ev["自己接自己"][0], 4), secs=round(time.time() - t0))
            log.append(rec)
            print(f"步 {step:6d} 自接概率 {p_self:.2f} 训练 {m.item():.4f} | 验证(给标准答案) {ev['给标准答案'][0]:.4f} "
                  f"验证(自己接自己) {ev['自己接自己'][0]:.4f} | {time.time()-t0:.0f} 秒", flush=True)
    if a.branch:      # 实验 028：只存分支；底座的设置原样带上，读的时候从 branch_of 读底座（model/train.py load_branch）
        keep = {k_: bck[k_] for k_ in ("hidden", "style_stats", "bone_len", "cad_curve", "cad_curve_dir", "ctrl_sigma", "self_past", "lead", "prog_root")}
        torch.save({**keep, "state": net.mlp.state_dict(), "branch_of": a.branch, "branch_hidden": a.branch_hidden, "x_mean": x_mean, "x_std": x_std, "y_mean": y_mean, "y_std": y_std,
                    "params": n_par, "d_in": F.D_IN, "jump": a.jump, "keys": 0, "jump_stats": data.get("jump_stats")}, os.path.join(a.out, "model.pt"))
        json.dump(log, open(os.path.join(a.out, "log.json"), "w"), indent=1); print("已保存", os.path.join(a.out, "model.pt"), flush=True); return
    torch.save({"state": net.state_dict(), "hidden": a.hidden, "x_mean": x_mean, "x_std": x_std,
                "y_mean": y_mean, "y_std": y_std, "params": n_par, "d_in": F.D_IN, "style_stats": data["style_stats"], "bone_len": data["bone_len"], "cad_curve": data["cad_curve"], "cad_curve_dir": data["cad_curve_dir"], "ctrl_sigma": a.ctrl_sigma, "self_past": a.self_past, "lead": a.lead, "prog_root": a.prog_root, "jump": a.jump, "keys": a.keys, "jump_stats": data.get("jump_stats")}, os.path.join(a.out, "model.pt"))
    json.dump(log, open(os.path.join(a.out, "log.json"), "w"), indent=1)
    print("已保存", os.path.join(a.out, "model.pt"), flush=True)


if __name__ == "__main__":
    main()
