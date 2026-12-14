"""把指令（想要的速度向量）变成速度计划和给模型的"未来路线"。评测、生成脚本和浏览器运行脚本用同一套算法。

旧规则 rule=None：速度按固定的加速度 1.5、减速度 4 米/秒² 靠近目标；未来的点按当前速度匀速外推。
新规则 rule=dict(up_T, up_rate, dn_rate, dn_T)：
  目标一变，定一段计划：速度向量从当前值线性变到目标值。
  变快时用时 = max(up_T, 变化量 / up_rate)；变慢时用时 = min(变化量 / dn_rate, dn_T)。
  未来路线 = 已经下达过的计划速度（过去）和计划里将要有的速度（未来）接成的路，做和训练时相同的平滑，再取从现在起的位移。
  过去用的是计划而不是实际走过的路：匀速时给出的未来点正好是 速度 × 时间。
  turn=True（朝着面向的方向走，转向靠改朝向）：只给速度的大小定计划，方向立刻跟目标，和旧规则对转向的处理相同。
  turn=False（移动方向和朝向分开，比如前走换成侧走）：给速度向量定计划，换方向时先慢下来再往新方向加速。
"""
from __future__ import annotations
import numpy as np

FPS = 30
SIGMA, R = 15.0, 45                               # 与训练时未来路线的平滑相同（features.CTRL_SIGMA）
_K = np.exp(-0.5 * (np.arange(-R, R + 1) / SIGMA) ** 2); _K /= _K.sum()
NEW = dict(up_T=1.1, up_rate=1.5, dn_rate=0.85, dn_T=1.5)
PAST = [-15, -10, -5]                             # 与 features.PAST 相同
NP = 15
EPS = 0.05                                        # 目标变化小于这个量（米/秒）不重新定计划


class Planner:
    def __init__(self, rule, future, v0=(0.0, 0.0), prog=False):
        self.rule, self.future = rule, list(future); self.v = np.array(v0, float); self.i = 0; self.prog = bool(prog)
        self.q = np.zeros(2); self.root = np.zeros(2)      # q：计划速度累加出的位置；root：平滑后的“程序位置”（相对起点），只有 eval001.ROOT_PLAN 用
        self.seg = (0, self.v.copy(), self.v.copy(), 1); self.past = [self.v.copy() / FPS] * (R + NP); self.mode = "v"
        n0 = float(np.linalg.norm(self.v)); self.dir = self.v / n0 if n0 > 1e-9 else np.array([0.0, 1.0])

    def _at(self, u):
        t0, a, b, n = self.seg
        return a + (b - a) * min(max((u - t0) / n, 0.0), 1.0)

    def step(self, target, turn=False):
        """target: 想要的速度向量（世界，米/秒）。返回 (当前计划速度向量, 未来各点相对现在的位移 (NF,2))。"""
        target = np.asarray(target, float); self.i += 1; i = self.i; nt = float(np.linalg.norm(target))
        if self.rule is None:
            if turn:
                s = float(np.linalg.norm(self.v)); s += float(np.clip(nt - s, -4.0 / FPS, 1.5 / FPS))
                if nt > 1e-9: self.dir = target / nt
                self.v = self.dir * s
            else:
                e = target - self.v; n = np.linalg.norm(e); lim = (4.0 if nt < np.linalg.norm(self.v) else 1.5) / FPS
                self.v = self.v + (e * (lim / n) if n > lim else e)
            self.q = self.q + self.v / FPS; self.root = self.q.copy()
            return self.v.copy(), np.stack([self.v * (k / FPS) for k in self.future])
        r = self.rule; dur = lambda d, faster: max(1, int(round((max(r["up_T"], d / r["up_rate"]) if faster else min(d / r["dn_rate"], r["dn_T"])) * FPS)))
        if turn:
            if nt > 1e-9: self.dir = target / nt
            s = float(np.linalg.norm(self.v))
            if self.mode != "s" or abs(nt - self.seg[2]) > EPS or (nt < 1e-9 < self.seg[2]):
                self.seg = (i - 1, s, nt, dur(abs(nt - s), nt > s)); self.mode = "s"
            self.v = self.dir * self._at(i)
            fut = np.array([self.dir * self._at(i + k) for k in range(1, self.future[-1] + R + 1)]) / FPS
        else:
            if self.mode != "v" or np.linalg.norm(target - self.seg[2]) > EPS or (nt < 1e-9 < np.linalg.norm(self.seg[2])):
                self.seg = (i - 1, self.v.copy(), target.copy(), dur(float(np.linalg.norm(target - self.v)), nt > np.linalg.norm(self.v))); self.mode = "v"
            self.v = self._at(i)
            fut = np.array([self._at(i + k) for k in range(1, self.future[-1] + R + 1)]) / FPS
        if self.prog: self._prog(fut)
        steps = np.concatenate([np.array(self.past[-R:]), fut])                       # 每帧的位移；steps[R-1] 是到"现在"的那一步
        pos = np.concatenate([[np.zeros(2)], np.cumsum(steps, 0)]); pos -= pos[R]     # pos[R] = 现在
        sm = lambda j: (_K[:, None] * pos[j - R:j + R + 1]).sum(0)
        c0 = sm(R); out = np.stack([sm(R + k) - c0 for k in self.future])
        self.past.append(self.v / FPS); self.past = self.past[-(R + NP):]
        self.root = self.q + sm(R + 1); self.q = self.q + self.v / FPS      # 下一帧的平滑位置（模型这一步输出的是下一帧）
        return self.v.copy(), out

    def _prog(self, fut):
        """实验 022（水平位置由程序定）用的量，都按“当前这份计划”算，和训练时的定义一致：程序位置 = 强平滑后的路线上“现在”那一点。
        org：程序位置（世界，相对起点）；adv：按当前计划，到下一帧程序位置走多少；pp / fp：过去、未来各点相对程序位置的位移。
        这里的路 = 过去下达过的每帧位移 + 这一帧的 + 计划里以后的（上面给旧做法用的那条路少了“这一帧的”，差一帧，为保持已有结果不动没有改）。"""
        steps = np.concatenate([np.array(self.past[-(R + NP):]), [self.v / FPS], fut]); n0 = R + NP
        pos = np.concatenate([[np.zeros(2)], np.cumsum(steps, 0)]); pos -= pos[n0]
        sm = lambda j: (_K[:, None] * pos[j - R:j + R + 1]).sum(0)
        c0 = sm(n0); self.org = self.q + c0; self.adv = sm(n0 + 1) - c0
        self.pp = np.stack([sm(n0 + o) - c0 for o in PAST]); self.fp = np.stack([sm(n0 + k) - c0 for k in self.future])
