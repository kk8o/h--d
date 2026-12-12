"""实验 015："起步先迈哪只脚"这个输入。训练时从数据里标，运行时由规则给。

标注用实验 011 那套起步的量法（eval011.start_at）：
  从这次起步之前站定的第一帧，到速度达到巡航的 70% 为止，这一列 = +1（先迈左脚）或 −1（先迈右脚），其余为 0。
  同一段里，未来路线只保留沿前进方向的位移（features.extract）；过了这一段，用 15 帧线性恢复。
"""
from __future__ import annotations
import os, sys, math
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval010 import speeds, V_STOP
from eval011 import start_at, onsets
FADE = 15
RULES = False      # 实验 019：打开后，评测里统一用两条运行时规则（AutoLead 按周期给脚；从站定起跑先走再跑），忽略评测自己指定的脚
WALK_FIRST = 1.3


def labels(P):
    """P: (T,22,3) 世界坐标。返回 (先迈脚 (T,), 权重 (T,), 前进方向 (T,2), 起步次数)。"""
    T = len(P); val = np.zeros(T); w = np.zeros(T); fw = np.zeros((T, 2)); n = 0
    if T < 90: return val, w, fw, n
    pv, fv = speeds(P)
    for e in onsets(pv):
        r = start_at(P, pv, fv, e)
        if r is None: continue
        tf, t70 = r["tf"], r["t70"]; s0 = min(e, tf)
        while s0 > 0 and pv[s0 - 1] < V_STOP: s0 -= 1
        d = P[min(tf + 45, T - 1), 0, [0, 2]] - P[tf, 0, [0, 2]]; d = d / np.linalg.norm(d)
        val[s0:t70 + 1] = 1.0 if r["swing"] == 0 else -1.0; n += 1
        hi = min(T, t70 + 1 + FADE); ww = np.concatenate([np.ones(t70 + 1 - s0), 1 - np.arange(1, hi - t70) / FADE])
        w[s0:hi] = np.maximum(w[s0:hi], ww); fw[s0:hi] = d
    return val, w, fw, n


def mirrored(lab):
    val, w, fw, n = lab
    return -val, w, fw * np.array([-1.0, 1.0]), n


class Lead:
    """运行时：站着的时候和起步的头一段给出先迈的脚，速度到了目标的 70% 就归零；再次站定后重新给。"""
    def __init__(self, foot=1.0, standing=True):
        self.foot = float(foot); self.on = bool(standing)

    def step(self, want, sp, phase=None):
        if self.on and want > 1e-6 and sp >= 0.7 * want: self.on = False
        elif not self.on and want <= 1e-6 and sp < V_STOP: self.on = True
        return self.foot if self.on else 0.0


class AutoLead(Lead):
    """实验 017 的运行时规则：站着等指令的时候，按当前的步伐周期决定给哪只脚（周期在 130 到 280 度之间给右脚，其余给左脚）；
    收到要走的指令后不再改，速度到目标的 70% 归零。log 记下每一帧给出的值。"""
    LO, HI = 130.0, 280.0

    def __init__(self):
        super().__init__(1.0, True); self.log = []

    def step(self, want, sp, phase=None):
        if self.on and want <= 1e-6 and phase is not None:
            self.foot = -1.0 if self.LO <= math.degrees(phase) % 360.0 < self.HI else 1.0
        v = super().step(want, sp); self.log.append(v); return v
