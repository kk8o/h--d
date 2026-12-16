"""实验 026：关键姿态补间（方法见 experiments/026-keyframes.md）。

关键姿态取自训练数据里 56 次真人站着起跳（locomotion4 里 kind 4 的片段，按模型的标准骨长投影、对齐地面）：
  预备最低点、腾空最高点、落地最低点、落地后 1.5 秒，再加一个“落地后 2.5 秒、同一姿态”（站住）。
  关键姿态的 x、z 相对那一帧的程序位置（与实验 024 相同的 jump_ref，距离、方向、时刻都取这次真人的），按真人按键时的朝向转成局部；y 是高度。
每组模型：先站 1 秒，按键，跑到最后一个关键帧之后 0.5 秒。位置由程序定的模型都用“滑过去 5 帧”、两条运行时规则（与实验 024 相同）。

组：
  linear  线性插值：从 B 组种子 0 按键那一帧的姿态起，相邻关键姿态之间逐关节按世界坐标直线插值（最低基准）
  pull    推理时修正（--pull 帧数，登记定为 10）：每个关键帧前 N 帧起把输出的关节位置往关键姿态拉，到关键帧正好是关键姿态
  nopull  不修正（只看模型自己）
  jump    带跳输入的模型（实验 024）按自己的跳的输入跳，不给关键姿态（距离、时刻取这次真人的）

用法（在 motion/ 下）: python model/eval026.py <组名> <输出 json> runs/a ...      # 组名：pull / nopull / jump / linear / real
"""
from __future__ import annotations
import sys, os, json
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as F, eval020 as V, eval024 as V4

FPS = F.FPS; T_PRESS = 1.0; PULL = 10
KEYS = ["跳起来", "预备下沉 米", "腾空 秒", "升高 米", "下落加速度", "落地脚滑", "加速度峰", "和真人差 厘米", "关键帧误差 厘米"]


def real_jumps(canon, parents):
    d = np.load("dataset/locomotion4.npz"); st = d["starts"]; out = []
    for i in np.where(d["kind"] == 4)[0]:
        P = F.project(d["pos"][st[i]:st[i + 1]], parents, canon).astype(np.float64); P[:, :, 1] -= np.percentile(P[:, [4, 8], 1], 2)
        o, a, b = (int(v) for v in d["jump_ev"][i]); T = len(P); y = P[:, 0, 1]
        m = o + int(np.argmin(y[o:a + 1])); ap = a + int(np.argmax(y[a:b + 1])); lm = b + int(np.argmin(y[b:min(T, b + 20)])); end = min(b + 45, T - 1)
        Dw = P[min(b + 15, T - 1), 0, [0, 2]] - P[o, 0, [0, 2]]; yaw_o = float(F.root_traj(P)[1][o])
        jr = F.jump_ref(T, o, a, b, Dw, 15); prog = lambda f, P=P, o=o, jr=jr: P[o, 0, [0, 2]] + jr[f + 120]      # 默认参数：每次跳绑住自己的数据
        def rel(K, P=P, prog=prog, yaw_o=yaw_o):
            xz = F.to_local(P[K][:, [0, 2]] - prog(K), yaw_o); return np.stack([xz[:, 0], P[K][:, 1], xz[:, 1]], 1)
        Dl = F.to_local(Dw[None], yaw_o)[0]; dd = float(np.linalg.norm(Dl))
        keys = [(K - o, rel(K)) for K in (m, ap, lm, end)]; keys.append((end - o + 30, keys[-1][1]))
        out.append(dict(name=str(d["names"][i]), P=P, o=o, a=a, b=b, end=end, tp=(a - o) / FPS, tf=(b - a) / FPS, d=dd, move=tuple(Dl / dd) if dd > 1e-3 else (0.0, 1.0),
                        keys=keys, rel=rel, prog=prog, yaw=yaw_o, last=end - o + 30))
    return out


def compare(A, J, jo, progA, yawA):
    """和真人差：按键到最后一个关键帧，每帧所有关节（相对程序位置、按各自朝向转成局部）的平均距离，再对帧平均（厘米）。"""
    e = []
    for n in range(jo + 1, min(jo + J["last"], len(A)) + 1):
        rn = min(J["o"] + n - jo, len(J["P"]) - 1)
        g = A[n - 1]; gx = F.to_local(g[:, [0, 2]] - progA(n), yawA)
        r = J["rel"](rn) if J["o"] + n - jo < len(J["P"]) else J["keys"][-1][1]
        e.append(np.linalg.norm(np.stack([gx[:, 0], g[:, 1], gx[:, 1]], 1) - r, axis=1).mean())
    return float(np.mean(e)) * 100


def metrics(A, jo, J, progA, yawA, kw=None):
    m = V4.measure(A, jo); r = {"跳起来": bool(m.get("ok"))}
    for k, nm in (("dip", "预备下沉 米"), ("fl", "腾空 秒"), ("rise", "升高 米"), ("g", "下落加速度"), ("skate", "落地脚滑"), ("acc", "加速度峰")): r[nm] = m.get(k)
    r["和真人差 厘米"] = compare(A, J, jo, progA, yawA)
    if kw: r["关键帧误差 厘米"] = float(np.mean([np.linalg.norm(A[k - 1] - w, axis=1).mean() for k, w in kw[:-1]])) * 100
    return r


def summary(rows):
    s = {"n": len(rows), "跳起来": float(np.mean([r["跳起来"] for r in rows]))}
    for k in KEYS[1:]:
        v = [r[k] for r in rows if r.get(k) is not None and np.isfinite(r[k])]
        s[k] = [round(float(np.median(v)), 3), round(float(np.percentile(v, 10)), 3), round(float(np.percentile(v, 90)), 3), len(v)] if v else None
    return s


def run(group, path):
    import eval001 as E, lead as LDM
    from plan import NEW
    LDM.RULES = True; E.PROG_MODE, E.GLIDE_N = "glide", 5
    S = E.load(path); JS = real_jumps(S["canon"], S["parents"]); jo = int(round(T_PRESS * FPS)); rows = []
    for J in JS:
        sec = T_PRESS + (J["last"] + 16) / FPS; jd = dict(t=T_PRESS, tp=J["tp"], tf=J["tf"], d=J["d"], air="model" if group == "jump" else "keys")
        kd = None if group == "jump" else dict(rel=J["keys"], pull=PULL if group == "pull" else 0)
        A, cons, roots, _ = E.rollout(S, sec, plan=NEW, move=J["move"], jump=jd, keys=kd)
        jst, JR = E.rollout.jinfo; progA = lambda n: jst + JR[n + 120]
        yawA = float(S["y0"][20]); kw = E.rollout.kw if kd else None      # 起始朝向（rollout 里 t0 = 20）
        if group == "linear":      # 从按键那一帧的姿态起，关键姿态之间直线插值
            pts = [(jo, A[jo - 1])] + kw; L = A.copy()
            for n in range(jo + 1, len(A) + 1):
                k = next((q for q in range(1, len(pts)) if pts[q][0] >= n), None)
                if k is None: L[n - 1] = pts[-1][1]; continue
                (n0, w0), (n1, w1) = pts[k - 1], pts[k]; u = (n - n0) / (n1 - n0); L[n - 1] = (1 - u) * w0 + u * w1
            A = L
        rows.append(dict(J=J["name"], **metrics(A, jo, J, progA, yawA, kw if group != "jump" else None)))
    return rows


def real_rows():
    """真人自己（用同样的量法，作为线是否合理的参照）。"""
    import eval001 as E
    S = E.load("runs/e022_s0"); rows = []
    for J in real_jumps(S["canon"], S["parents"]):
        P = J["P"]; rows.append(dict(J=J["name"], **metrics(P[1:], J["o"], dict(J, P=P), lambda n: J["prog"](n), J["yaw"])))
    return rows


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    group, out = sys.argv[1], sys.argv[2]; res = {}
    for p in (sys.argv[3:] or ["real"]):
        rows = real_rows() if group == "real" else run(group, p)
        s = summary(rows); res[p] = dict(summary=s, rows=rows)
        print(group, p, " | ".join(f"{k} {s[k] if k == '跳起来' else (s[k][0] if s[k] else None)}" for k in KEYS), flush=True)
    json.dump(res, open(out, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
