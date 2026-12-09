"""BVH 动作文件的解析与正向运动学（仅 numpy）。只读取数据，不执行文件里的任何内容。

load(path, step=1) -> (names, parents, pos)，pos 为 (T, J, 3)，单位与文件相同（100STYLE 是厘米），Y 向上。
"""
from __future__ import annotations
import numpy as np


def _rot(axis, deg):
    a = np.radians(deg); c, s = np.cos(a), np.sin(a); z, o = np.zeros_like(a), np.ones_like(a)
    if axis == "X": m = [o, z, z, z, c, -s, z, s, c]
    elif axis == "Y": m = [c, z, s, z, o, z, -s, z, c]
    else: m = [c, -s, z, s, c, z, z, z, o]
    return np.stack(m, -1).reshape(a.shape + (3, 3))


def parse(path):
    """返回 (names, parents, offsets, channels, frame_time, data)。End Site 也算作关节（名字为 父名_End）。"""
    names, parents, offsets, channels = [], [], [], []
    stack, cur = [], -1
    with open(path, encoding="utf-8", errors="replace") as f:
        it = iter(f)
        for line in it:
            tk = line.split()
            if not tk: continue
            if tk[0] in ("ROOT", "JOINT"):
                names.append(tk[1]); parents.append(stack[-1] if stack else -1); offsets.append(None); channels.append([])
                cur = len(names) - 1
            elif tk[0] == "End":
                names.append(names[stack[-1]] + "_End"); parents.append(stack[-1]); offsets.append(None); channels.append([])
                cur = len(names) - 1
            elif tk[0] == "{": stack.append(cur)
            elif tk[0] == "}": stack.pop()
            elif tk[0] == "OFFSET": offsets[stack[-1]] = [float(v) for v in tk[1:4]]
            elif tk[0] == "CHANNELS": channels[stack[-1]] = tk[2:2 + int(tk[1])]
            elif tk[0] == "MOTION": break
        n_frames = int(next(it).split()[-1]); frame_time = float(next(it).split()[-1])
        data = np.loadtxt(it, dtype=np.float64, ndmin=2)
    assert len(data) == n_frames or len(data) > 0
    return names, parents, np.array(offsets), channels, frame_time, data


def fk(parents, offsets, channels, data):
    T = len(data); J = len(parents)
    pos = np.zeros((T, J, 3)); R = np.zeros((T, J, 3, 3)); col = 0
    for j in range(J):
        loc = np.tile(np.eye(3), (T, 1, 1)); tr = np.tile(offsets[j], (T, 1))
        for ch in channels[j]:
            v = data[:, col]; col += 1
            if ch.endswith("position"): tr = tr.copy(); tr[:, "XYZ".index(ch[0])] = v if parents[j] < 0 else tr[:, "XYZ".index(ch[0])] + v
            else: loc = loc @ _rot(ch[0], v)
        if parents[j] < 0:
            pos[:, j] = tr; R[:, j] = loc
        else:
            p = parents[j]
            pos[:, j] = pos[:, p] + np.einsum("tij,tj->ti", R[:, p], tr); R[:, j] = R[:, p] @ loc
    return pos


def load(path, step=1):
    names, parents, offsets, channels, ft, data = parse(path)
    return names, parents, fk(parents, offsets, channels, data[::step]), ft * step
