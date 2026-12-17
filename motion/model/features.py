"""把世界坐标的关节位置转换成以角色自身为参照的训练特征。

约定：Y 向上；角色局部坐标系以骨盆在地面的投影为原点，局部 +z 为身体朝向。
"""
from __future__ import annotations
import numpy as np

FPS = 30
PAST = [-15, -10, -5]                 # 过去半秒
FUTURE = [5, 10, 15, 20, 25, 30]      # 未来一秒
OFFSETS = PAST + FUTURE
N_J = 22
L_HIP, R_HIP, L_SH, R_SH = 1, 5, 14, 18
FEET = [3, 4, 7, 8]                    # 左踝、左趾、右踝、右趾
FOOT_H = np.array([0.13, 0.08, 0.13, 0.08], dtype=np.float32)
FOOT_V = 0.45                          # 米/秒，低于此速度且贴地视为着地
D_TRAJ, D_POSE, D_ROOT, D_CONTACT = len(OFFSETS) * 4, N_J * 6, 3, 4
D_FUT = len(FUTURE) * 4
D_PHASE = 2                            # 输入：步伐周期的 (sin, cos)；输出多一维：周期每帧推进量
D_GAIT = 1          # 步态开关：0 走，1 跑
D_STYLE = 2         # 体态旋钮：躯干前倾角、摆臂幅度（按同步态人群标准化后的值）
D_CAD = 1                             # 步频（步/秒）：同一速度下步子可大可小，必须明说
D_LEAD = 0                             # 实验 015：多一个输入"起步先迈哪只脚"（+1 左，−1 右，0 不在起步）；默认没有这一列
D_KEY = 0                              # 实验 026：关键姿态输入（下一个关键姿态的 22 个关节在当前局部系里的位置 + 离它还有几秒）；默认没有
D_JUMP = 0                             # 实验 020：四个输入"跳"（预备进度、腾空进度、落地恢复进度、腾空时长）；默认没有
D_IN, D_OUT = D_TRAJ + D_POSE + D_GAIT + D_STYLE + D_CAD + D_PHASE, D_POSE + D_ROOT + D_CONTACT + D_FUT + 1
JUMP_REC = 15                          # 落地后的恢复段固定算 0.5 秒
RUN_PREP = 12                          # 实验 029：跑动中起跳，预备开始固定在离地前 12 帧（0.4 秒）；运行时代码按步伐周期安排离地


def set_lead(n):
    """打开/关闭"先迈哪只脚"这一列（放在步频之后、周期之前，其余各列的位置不变）。"""
    global D_LEAD, D_IN
    D_LEAD = int(n); D_IN = D_TRAJ + D_POSE + D_GAIT + D_STYLE + D_CAD + D_LEAD + D_JUMP + D_KEY + D_PHASE


JUMP_MODE = 0                          # 1 = 实验 020 的四列“进度”；2 = 实验 025 的十列“程序给的骨盆高度路线”（见 jump_height）


def set_jump(n):
    """打开/关闭"跳"的输入列（放在"先迈脚"之后、周期之前，其余各列的位置不变）。n = 1：四列进度（实验 020）；n = 2：十列高度路线（实验 025）。"""
    global D_JUMP, D_IN, JUMP_MODE
    JUMP_MODE = int(n or 0); D_JUMP = {0: 0, 1: 4, 2: len(HOFF)}[JUMP_MODE]; D_IN = D_TRAJ + D_POSE + D_GAIT + D_STYLE + D_CAD + D_LEAD + D_JUMP + D_KEY + D_PHASE


HOFF = [-15, -10, -5, 0, 5, 10, 15, 20, 25, 30]      # 实验 025：高度路线取这些时刻（相对当前帧）
GRAV = 9.81
H_REC_DEF = 0.367      # 落地后回到站姿 ±1.5 厘米所需秒数的数据中位数（56 次里 5 次没回到，用它代替）
H_KEYS = ("dip", "tm", "ya", "yb", "ldip", "tl", "rec")


def jump_hparams(y, o, a, b):
    """从一次跳的骨盆高度 y (T,) 量出高度路线的参数（都相对按键前 0.5 秒的站姿高度，米 / 比例 / 秒）。"""
    y0 = float(np.median(y[max(0, o - 15):o + 1])); m = o + int(np.argmin(y[o:a + 1])); lm = b + int(np.argmin(y[b:min(len(y), b + 20)]))
    rec = next((t for t in range(lm, len(y)) if abs(y[t] - y0) < 0.015), None)
    return dict(dip=y0 - float(y[m]), tm=(m - o) / max(a - o, 1), ya=float(y[a]) - y0, yb=float(y[b]) - y0, ldip=y0 - float(y[lm]), tl=(lm - b) / FPS, rec=(rec - b) / FPS if rec is not None else H_REC_DEF)


def _herm(p0, v0, p1, v1, h, s):
    return (2 * s ** 3 - 3 * s ** 2 + 1) * p0 + (s ** 3 - 2 * s ** 2 + s) * h * v0 + (-2 * s ** 3 + 3 * s ** 2) * p1 + (s ** 3 - s ** 2) * h * v1


def jump_height(n, o, a, b, prm, lead_in=120):
    """实验 025：程序给的骨盆高度路线（相对站姿，米），返回 (n + 2 * lead_in,)，下标 = 帧号 + lead_in。训练和运行用同一个函数。
    按键前 0；预备段先平滑下沉到 −dip（在预备段 tm 处），再三次曲线升到离地高度 ya、离地速度与腾空抛物线相接；
    腾空按重力走抛物线，正好在落地帧到 yb；落地后三次曲线（起点速度与抛物线相接）下沉到 −ldip（落地后 tl 秒），再平滑回到 0（落地后 rec 秒）。"""
    N = n + 2 * lead_in; H = np.zeros(N); f = np.arange(N) - lead_in
    tf = max(b - a, 1) / FPS; v0 = (prm["yb"] - prm["ya"]) / tf + GRAV * tf / 2; vb = v0 - GRAV * tf
    m = o + int(round(prm["tm"] * (a - o))); m = min(max(m, o + 1), a - 1) if a - o >= 2 else o
    lm = b + max(1, int(round(prm["tl"] * FPS))); R = max(lm + 1, b + int(round(prm["rec"] * FPS)))
    s = lambda u0, u1: np.clip((f - u0) / max(u1 - u0, 1e-9), 0, 1)
    k = (f >= o) & (f < m); H[k] = -prm["dip"] * (1 - np.cos(np.pi * s(o, m)[k])) / 2
    k = (f >= m) & (f < a); H[k] = _herm(-prm["dip"], 0.0, prm["ya"], v0, (a - m) / FPS, s(m, a)[k])
    k = (f >= a) & (f <= b); u = (f[k] - a) / FPS; H[k] = prm["ya"] + v0 * u - GRAV * u * u / 2
    k = (f > b) & (f < lm); H[k] = _herm(prm["yb"], vb, -prm["ldip"], 0.0, (lm - b) / FPS, s(b, lm)[k])
    k = (f >= lm) & (f < R); H[k] = -prm["ldip"] * (1 + np.cos(np.pi * s(lm, R)[k])) / 2
    return H


def jump_hcols(H, t, o, lead_in=120):
    """第 t 帧（可以是数组）的十列：高度路线在 t + HOFF 处的值；按键之前全是 0（那时还不知道要跳）。"""
    t = np.asarray(t); idx = np.clip(t[..., None] + lead_in + np.array(HOFF), 0, len(H) - 1)
    return H[idx] * (t >= o)[..., None]


KEY_GAP = (8, 45)      # 实验 026：训练时关键姿态之间隔多少帧（每个片段随机抽，均匀分布，含两端）


def set_keys(n):
    """打开/关闭关键姿态输入（放在"跳"之后、周期之前，其余各列的位置不变）。"""
    global D_KEY, D_IN
    D_KEY = (N_J * 3 + 1) if n else 0; D_IN = D_TRAJ + D_POSE + D_GAIT + D_STYLE + D_CAD + D_LEAD + D_JUMP + D_KEY + D_PHASE


def key_schedule(T, seed):
    """实验 026：一个片段里的关键帧（帧号，递增，最后一个是最后一帧）。"""
    rng = np.random.default_rng(seed); ks = []; k = int(rng.integers(KEY_GAP[0], KEY_GAP[1] + 1))
    while k < T - 1: ks.append(k); k += int(rng.integers(KEY_GAP[0], KEY_GAP[1] + 1))
    return ks + [T - 1]


def key_cols(Pk, root, yaw, rem):
    """关键姿态的输入：Pk (…,22,3) 世界坐标的关键姿态，root (…,2)、yaw (…) 当前帧的参照点和朝向，rem (…) 离它还有几秒。返回 (…,67)。"""
    xz = to_local(Pk[..., [0, 2]] - np.asarray(root)[..., None, :], np.asarray(yaw)[..., None])
    loc = np.stack([xz[..., 0], Pk[..., 1], xz[..., 1]], -1)
    return np.concatenate([loc.reshape(*loc.shape[:-2], -1), np.asarray(rem, float)[..., None]], -1)


def jump_cols(t, o, a, b):
    """第 t 帧的四列。o 预备开始（按键那一帧），a 第一个腾空帧，b 落地帧。事件之外全是 0；事件之内最后一列是腾空时长（秒），所以它也是"正在跳"的标志。"""
    t = np.asarray(t, float); on = (t >= o) & (t <= b + JUMP_REC)
    c = np.stack([np.clip((t - o) / max(a - o, 1), 0, 1), np.clip((t - a) / max(b - a, 1), 0, 1), np.clip((t - b) / JUMP_REC, 0, 1), np.full(t.shape, (b - a) / FPS)], -1)
    return c * on[..., None]


def jump_path(n, a, b, D, sigma=None, lead_in=120):
    """跳的时候给模型的路线：腾空之前原地不动，腾空期间匀速移动 D（世界，米），落地后不动；再做和训练时相同的平滑。
    返回 (n + 2 * lead_in, 2)，下标 = 帧号 + lead_in。训练和运行用同一个函数，所以两边给的路线完全相同。"""
    u = np.arange(-lead_in, n + lead_in, dtype=float)
    p = np.clip((u - a) / max(b - a, 1), 0, 1)[:, None] * np.asarray(D, float)[None]
    return _smooth(p, sigma or CTRL_SIGMA or ROOT_SIGMA)


def jump_ref(n, o, a, b, D, sigma=None, lead_in=120):
    """实验 024（位置由程序定 + 跳）：跳的时候的程序位置（世界，相对按键那一刻的程序位置）。
    按键之前是 0（那时还不知道要跳）；按键之后沿 jump_path 那条平滑路线走，从按键那一刻的 0 起算，按比例拉到最后正好走完 D。
    返回 (n + 2 * lead_in, 2)，下标 = 帧号 + lead_in。训练和运行用同一个函数。"""
    s = jump_path(n, a, b, [1.0, 0.0], sigma, lead_in)[:, 0]; s0 = s[o + lead_in]
    r = np.where(np.arange(-lead_in, n + lead_in) >= o, (s - s0) / (1.0 - s0), 0.0)
    return r[:, None] * np.asarray(D, float)[None]
L_ANK, R_ANK = 3, 7
ROOT_SIGMA = 6.0                       # 根轨迹平滑（帧）：去掉每一步的晃动，轨迹里不再带步伐节奏


def _smooth(x, sigma=4.0):
    r = int(sigma * 3)
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2); k /= k.sum()
    xp = np.pad(x, [(r, r)] + [(0, 0)] * (x.ndim - 1), mode="edge")
    return np.stack([np.convolve(xp[:, i], k, mode="valid") for i in range(x.shape[1])], 1)


def facing(P):
    """身体朝向的水平单位向量 (T,2)=(x,z)，由髋和肩的左右连线平滑后求垂直方向。"""
    across = (P[:, L_HIP] - P[:, R_HIP]) + (P[:, L_SH] - P[:, R_SH])
    ax, az = across[:, 0], across[:, 2]
    f = _smooth(np.stack([-az, ax], 1))       # 左方向顺时针转 90 度即前方
    return f / (np.linalg.norm(f, axis=1, keepdims=True) + 1e-8)


def to_local(v, yaw):
    """把世界系水平向量 (…,2) 旋转到朝向为 yaw 的局部系（局部 +z 为前）。"""
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([v[..., 0] * c - v[..., 1] * s, v[..., 0] * s + v[..., 1] * c], -1)


def to_world(v, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    return np.stack([v[..., 0] * c + v[..., 1] * s, -v[..., 0] * s + v[..., 1] * c], -1)


PROG_ROOT = False     # 实验 022：True = 位置的参照点不用轻平滑的骨盆轨迹，改用“程序位置”（强平滑 CTRL_SIGMA 的那条路线）；姿态、过去的路、每帧位移都相对它
CTRL_SIGMA = None      # 给了数值（帧）时，输入和输出里的"未来路线"改用这个更强的平滑：去掉一步之内的快慢，和操控时给的匀速路线一致


def root_traj(P, sigma=None):
    """平滑后的根位置 (T,2) 与朝向角 (T,)。"""
    f = facing(P); sigma = ROOT_SIGMA if sigma is None else sigma
    r = P[:, 0, [0, 2]].astype(np.float64); n = int(sigma * 3); T = len(r)
    # 两端先按末端速度线性外推再平滑，否则平滑后的根在片段首尾会滞后
    m = max(1, min(8, T - 1)); k = np.arange(1, n + 1)[:, None]
    v0, v1 = (r[m] - r[0]) / m, (r[-1] - r[-1 - m]) / m
    ext = np.concatenate([r[0] - v0 * k[::-1], r, r[-1] + v1 * k])
    return _smooth(ext, sigma)[n:-n], np.unwrap(np.arctan2(f[:, 0], f[:, 1]))


SIDE_GAIN = 2.0      # 侧走时左右间距的摆幅比前后走时小，放大到相近的幅度


def gait_phase(P, yaw, h=0.05, side=False):
    """步伐周期（连续递增的弧度）。以两脚踝前后位置之差过零为事件，每个事件推进半个周期。

    返回 (phase, 事件数)。用带回差的阈值避免站立时的抖动被当成迈步。
    """
    rel = P[:, [L_ANK, R_ANK]][:, :, [0, 2]] - P[:, :1, [0, 2]]
    loc = to_local(rel, yaw[:, None])
    s = loc[:, 0, 1] - loc[:, 1, 1]
    if side:
        # 侧着走时两脚前后不交替，改看两脚左右间距的"张开/并拢"：每张开或并拢一次是一步。
        # 间距围绕一个随片段和速度变化的中心摆动，所以减去前后约 2 秒的滑动中位数。
        dx = loc[:, 0, 0] - loc[:, 1, 0]; r = 30
        pad = np.pad(dx, (r, r), mode="edge")
        med = np.median(np.lib.stride_tricks.sliding_window_view(pad, 2 * r + 1), axis=1)
        s = SIDE_GAIN * (dx - med)
    T = len(s); state = 0; ev_t, ev_k = [], []
    for t in range(T):
        new = 1 if s[t] > h else (-1 if s[t] < -h else 0)
        if new != 0 and new != state:
            k = t
            while k > 0 and (s[k - 1] > 0) == (new > 0): k -= 1          # 回溯到真正过零的位置
            tc = k - s[k] / (s[k] - s[k - 1]) if k > 0 and s[k] != s[k - 1] else float(k)
            if not ev_t or tc > ev_t[-1] + 1e-6:
                ev_t.append(tc); ev_k.append(0 if new > 0 else 1)
            state = new
    if len(ev_t) < 2:
        return np.zeros(T), len(ev_t)
    ph = np.array([np.pi * (i + ev_k[0]) for i in range(len(ev_t))])
    ev_t = np.array(ev_t); t = np.arange(T, dtype=np.float64)
    out = np.interp(t, ev_t, ph)
    r0 = (ph[1] - ph[0]) / (ev_t[1] - ev_t[0]); r1 = (ph[-1] - ph[-2]) / (ev_t[-1] - ev_t[-2])
    out = np.where(t < ev_t[0], ph[0] - r0 * (ev_t[0] - t), out)
    out = np.where(t > ev_t[-1], ph[-1] + r1 * (t - ev_t[-1]), out)
    return out, len(ev_t)


def cadence(phase, n=30):
    """每帧附近约 1 秒内的平均步频（步/秒）。"""
    d = np.diff(phase, append=phase[-1] + (phase[-1] - phase[-2])) * FPS / np.pi
    k = np.ones(min(n, len(d)))
    return np.convolve(d, k, "same") / np.convolve(np.ones(len(d)), k, "same")


def style_raw(P):
    """一个片段的体态：躯干前倾角（度，正为前倾）、摆臂幅度（厘米，手腕相对肩的前后摆动范围）。"""
    f = facing(P); yaw = np.arctan2(f[:, 0], f[:, 1]); rel = P - P[:, :1]
    z = to_local(rel[:, :, [0, 2]], yaw[:, None])[..., 1]
    lean = np.degrees(np.arctan2(z[:, 12], rel[:, 12, 1])).mean()
    p2p = lambda v: np.percentile(v, 95) - np.percentile(v, 5)
    return np.array([lean, (p2p(z[:, 16] - z[:, 14]) + p2p(z[:, 20] - z[:, 18])) / 2 * 100], np.float32)


def extract(P, gait=0, style=(0.0, 0.0), side=False, lead=None, jump=None, phase0=0.0, keys=None, moving=False):
    """P: (T,22,3) -> (x, y)，长度 T-1；片段里迈步事件不足两次时返回 None。
    lead = (先迈脚 (T,), 权重 (T,), 前进方向 (T,2))，见 lead.py：权重大于 0 的帧，未来路线只保留沿前进方向的位移。
    jump = (o, a, b)：这个片段是一次站着起跳（实验 020）。步伐周期在落地前固定为 phase0；未来路线换成 jump_path 的（按键之前是原地不动）。
    moving = True（实验 029，跑动中起跳）：只多跳的四列输入；位置、步伐周期、未来路线都和走跑片段一样从真人动作算。"""
    stand = jump is not None and not moving
    T = len(P)
    root, yaw = root_traj(P)
    if PROG_ROOT: root = root_traj(P, CTRL_SIGMA)[0]
    phase, n_ev = gait_phase(P, yaw, side=side)
    if stand:
        o_, a_, b_ = jump; t1 = min(b_ + 5, T - 1)
        if PROG_ROOT:      # 实验 024：跳的片段里，程序位置 = 按键时骨盆的位置 + jump_ref（与运行时相同；不用真人骨盆的平滑）
            e_ = min(b_ + JUMP_REC, T - 1); jr_ = jump_ref(T, o_, a_, b_, P[e_, 0, [0, 2]] - P[o_, 0, [0, 2]]); root = P[o_, 0, [0, 2]].astype(np.float64) + jr_[120:120 + T]
        phase = phase0 + (np.maximum.accumulate(np.maximum(phase - phase[t1], 0.0)) if n_ev >= 2 else np.zeros(T)); phase[:t1] = phase0
    elif n_ev < 2:
        if T < 30 or np.linalg.norm(root[-1] - root[0]) / (T / FPS) > 0.15: return None
        phase = np.zeros(T)      # 原地站着的片段：没有迈步，周期不动
    # 两端按末端速度外推，保证短片段也有完整的轨迹窗口
    pad = 32
    v0, v1 = (root[min(5, T - 1)] - root[0]) / max(1, min(5, T - 1)), (root[-1] - root[-min(6, T)]) / max(1, min(5, T - 1))
    k = np.arange(1, pad + 1)[:, None]
    root_e = np.concatenate([root[0] - v0 * k[::-1], root, root[-1] + v1 * k])
    yaw_e = np.concatenate([np.full(pad, yaw[0]), yaw, np.full(pad, yaw[-1])])

    # 局部姿态
    rel = P.astype(np.float64).copy()
    rel[:, :, 0] -= root[:, None, 0]; rel[:, :, 2] -= root[:, None, 1]
    lxz = to_local(rel[:, :, [0, 2]], yaw[:, None])
    lpos = np.stack([lxz[..., 0], rel[..., 1], lxz[..., 1]], -1)            # (T,22,3)
    vel = np.zeros_like(P, dtype=np.float64); vel[1:] = (P[1:] - P[:-1]) * FPS; vel[0] = vel[1]
    vxz = to_local(vel[:, :, [0, 2]], yaw[:, None])
    lvel = np.stack([vxz[..., 0], vel[..., 1], vxz[..., 1]], -1)
    pose = np.concatenate([lpos.reshape(T, -1), lvel.reshape(T, -1)], 1)     # (T,132)

    # 轨迹窗口
    idx = np.arange(T)[:, None] + np.array(OFFSETS)[None] + pad              # (T,9)
    tp = to_local(root_e[idx] - root[:, None], yaw[:, None])                 # 位置
    if CTRL_SIGMA:      # 未来的点：强平滑后的路线上，从现在起的位移（过去的点不变，仍是实际走过的）
        ctrl = root_traj(P, CTRL_SIGMA)[0]; nf_ = len(FUTURE)
        c0, c1 = (ctrl[min(5, T - 1)] - ctrl[0]) / max(1, min(5, T - 1)), (ctrl[-1] - ctrl[-min(6, T)]) / max(1, min(5, T - 1))
        ctrl_e = np.concatenate([ctrl[0] - c0 * k[::-1], ctrl, ctrl[-1] + c1 * k])
        disp = ctrl_e[idx[:, -nf_:]] - ctrl[:, None]
        if lead is not None:      # 起步段：未来路线里去掉左右（重心移向支撑脚的那一下不该由路线告诉模型）
            w_, fw_ = lead[1][:, None, None], lead[2][:, None, :]
            disp = disp + w_ * ((disp * fw_).sum(-1, keepdims=True) * fw_ - disp)
        if stand:
            e_ = min(b_ + JUMP_REC, T - 1); sp_ = jump_path(T, a_, b_, P[e_, 0, [0, 2]] - P[o_, 0, [0, 2]]); ti = np.arange(T)[:, None] + 120
            if PROG_ROOT: sp_ = jr_      # 实验 024：未来路线也从程序位置算
            disp = (sp_[ti + np.array(FUTURE)[None]] - sp_[ti]) * (np.arange(T) >= o_)[:, None, None]
        tp[:, -nf_:] = to_local(disp, yaw[:, None])
    dy = yaw_e[idx] - yaw[:, None]
    td = np.stack([np.sin(dy), np.cos(dy)], -1)                              # 朝向
    traj = np.concatenate([tp, td], -1).reshape(T, -1)                       # (T,36)
    nf = len(FUTURE)
    fut = np.concatenate([tp[:, -nf:], td[:, -nf:]], -1).reshape(T, -1)      # (T,24)

    # 根节点位移（从 t 到 t+1，在 t 的局部系中表达）
    droot = np.zeros((T, 3))
    droot[:-1, :2] = to_local(root[1:] - root[:-1], yaw[:-1])
    droot[:-1, 2] = yaw[1:] - yaw[:-1]

    foot_speed = np.linalg.norm(vel[:, FEET], axis=-1)
    contact = ((P[:, FEET, 1] < FOOT_H) & (foot_speed < FOOT_V)).astype(np.float32)

    ph_in = np.stack([np.sin(phase), np.cos(phase)], 1)
    dphase = np.diff(phase)[:, None]
    cad = cadence(phase)[:, None]
    ld = [(lead[0][:, None] if lead is not None else np.zeros((T, 1)))] if D_LEAD else []
    if D_JUMP and JUMP_MODE == 2 and jump is not None:      # 实验 025：参数从这次跳本身量（运行时用数据的中位数）
        jp = [jump_hcols(jump_height(T, *jump, jump_hparams(P[:, 0, 1].astype(np.float64), *jump)), np.arange(T), jump[0])]
    else: jp = [(jump_cols(np.arange(T), *jump) if jump is not None else np.zeros((T, D_JUMP)))] if D_JUMP else []
    kc = []
    if D_KEY:      # 实验 026：每帧给“下一个关键帧”的姿态（相对当前帧的参照点和朝向）和离它的秒数；keys 是这个片段抽关键帧用的种子
        assert keys is not None, "关键姿态输入要给抽关键帧的种子"
        ks = np.array(key_schedule(T, keys)); t_ = np.arange(T); K = ks[np.minimum(np.searchsorted(ks, t_, side="right"), len(ks) - 1)]
        kc = [key_cols(P[K].astype(np.float64), root, yaw, (K - t_) / FPS)]
    x = np.concatenate([traj, pose, np.full((T, D_GAIT), float(gait)), np.tile(np.asarray(style, np.float32), (T, 1)), cad, *ld, *jp, *kc, ph_in], 1)[:-1]
    y = np.concatenate([pose[1:], droot[:-1], contact[1:], fut[1:], dphase], 1)
    return x.astype(np.float32), y.astype(np.float32)


def canon_lengths(P, parents, mirror_idx):
    """标准骨长：全体数据的平均值，并取左右对称。返回长度 22 的数组（第 0 项无意义）。"""
    par = np.asarray(parents)
    bl = np.zeros(len(par)); bl[1:] = np.linalg.norm(P[:, 1:] - P[:, par[1:]], axis=-1).mean(0)
    return ((bl + bl[np.asarray(mirror_idx)]) / 2).astype(np.float32)


def project(P, parents, lengths):
    """把姿态 (...,22,3) 的每根骨头沿原方向拉回标准长度（从骨盆向外逐级处理）。"""
    out = np.array(P, dtype=np.float64, copy=True)
    for j in range(1, len(parents)):
        d = P[..., j, :] - P[..., parents[j], :]
        out[..., j, :] = out[..., parents[j], :] + d / (np.linalg.norm(d, axis=-1, keepdims=True) + 1e-9) * lengths[j]
    return out.astype(P.dtype)


def mirror(P, mirror_idx):
    Q = P[:, mirror_idx].copy(); Q[..., 0] *= -1
    return Q
