"""导出"真人被推"和"模型被推"的几组动作给并排演示页（viewer/push.html）。输出 viewer/push_demo.js（不入库）。
真人：DeCIMo 数据（Thomas Chatagnon，DOI 10.5281/zenodo.10512652，CC BY 4.0），用校准的 11 人、不戴耳罩的那一组。
模型：实验 002 种子 1（线上用的），推法同实验 009。
每一组按"重心被带到的最高速度"的档和方向配对；每边取这一档这个方向里最居中的一次（步数最接近中位，其次位移最接近中位）。
用法（在 motion/ 下）: python -I experiments/009-export-demo.py
"""
import sys, os, json, math, importlib.util
import numpy as np
sys.path.insert(0, "model"); sys.path.insert(0, "data")
def load(n, p):
    s = importlib.util.spec_from_file_location(n, p); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
R8 = load("e008", "experiments/008-run.py"); E9 = load("eval009", "model/eval009.py")
from c3d import read_c3d
import features as F, physcheck as PC
from eval001 import load as load_model, PUSH_DIRS

BINS = [("轻推", 0.0, 0.2), ("中等", 0.35, 0.5), ("较重", 0.5, 0.7), ("重", 0.7, 1.3)]
PAIRS = [("轻推", "前"), ("中等", "前"), ("较重", "前"), ("较重", "后"), ("较重", "左"), ("重", "前"), ("重", "左")]
PRE, POST = 0.5, 3.0

# 真人的火柴人：用标记点拼。每个点是若干标记点的平均
H_PTS = {"head": ["LFHD", "RFHD", "LBHD", "RBHD"], "neck": ["C7", "CLAV"], "lsho": ["LSHO"], "rsho": ["RSHO"], "lelb": ["LHUM"], "relb": ["RHUM"], "lwri": ["LWRA", "LWRB"], "rwri": ["RWRA", "RWRB"],
         "pelvis": ["LFWT", "RFWT", "LBWT", "RBWT"], "lhip": ["LFWT", "LBWT"], "rhip": ["RFWT", "RBWT"], "lkne": ["LKNE", "LKNI"], "rkne": ["RKNE", "RKNI"], "lank": ["LANE", "LANI"], "rank": ["RANE", "RANI"],
         "lhee": ["LHEE"], "rhee": ["RHEE"], "ltoe": ["LTOE"], "rtoe": ["RTOE"]}
H_NAMES = list(H_PTS)
H_BONES = [("head", "neck", "c"), ("neck", "pelvis", "c"), ("neck", "lsho", "l"), ("lsho", "lelb", "l"), ("lelb", "lwri", "l"), ("neck", "rsho", "r"), ("rsho", "relb", "r"), ("relb", "rwri", "r"),
           ("pelvis", "lhip", "l"), ("lhip", "lkne", "l"), ("lkne", "lank", "l"), ("lank", "ltoe", "l"), ("lank", "lhee", "l"), ("lhee", "ltoe", "l"),
           ("pelvis", "rhip", "r"), ("rhip", "rkne", "r"), ("rkne", "rank", "r"), ("rank", "rtoe", "r"), ("rank", "rhee", "r"), ("rhee", "rtoe", "r")]


def side(d):          # d: (向左, 向前)
    return ("前" if d[1] > 0 else "后") if abs(d[1]) > abs(d[0]) else ("左" if d[0] > 0 else "右")


def pick(C):
    ms = np.median([c["n_steps"] for c in C]); md = np.median([c["disp"] for c in C])
    return min(C, key=lambda c: (abs(c["n_steps"] - ms), abs(c["disp"] - md)))


def human_all():
    out = []
    for tr, mass in R8.trials(0):
        if "_NI/" not in tr: continue
        a = R8.analyse(tr, mass)
        if not a: continue
        com = R8.load(tr, "COM"); Fs = np.abs(R8.load(tr, "ForceSensor")[0]); Fs = np.abs(Fs - np.median(Fs[:60])); i0 = int(np.nonzero(Fs > R8.F_ON)[0][0])
        d = com[:2, -1] - com[:2, :i0].mean(1); a.update(i0=i0, dir=side((-d[0], d[1])), force=Fs); out.append(a)      # 数据里 X 向右
    return out


def human_frames(a):
    tr = a["trial"]; lab, x, rate, units = read_c3d(os.path.join(R8.ROOT, tr, tr.split("/")[1] + ".c3d")); i0 = a["i0"]
    pel = np.nanmean([x[:40, lab.index(n)] for n in ("RFWT", "LFWT", "LBWT", "RBWT")], axis=(0, 1))
    lo, hi = max(i0 - int(PRE * 200), 0), min(i0 + int(POST * 200), len(x)); fr = []
    for t in range(lo, hi, 4):                       # 每秒 50 帧
        row = []
        for n in H_NAMES:
            p = np.nanmean([x[t, lab.index(m)] for m in H_PTS[n] if m in lab], axis=0)
            row += [round(float(-(p[1] - pel[1]) / 1000), 3), round(float(p[2] / 1000), 3), round(float(-(p[0] - pel[0]) / 1000), 3)]      # 查看页坐标：x 向左，y 向上，z 向前
        fr.append(row)
    f = a["force"][lo:hi:4]
    return dict(fps=50, t0=(i0 - lo) / 200, frames=fr, force=[round(float(v), 1) for v in f])


def model_all(S):
    out = []
    for d in ("前", "后", "左"):
        for vpk in E9.PEAKS:
            for t in E9.TIMES:
                A, ip = E9.rollout(S, float(t), d, vpk); m = E9.measure(A, ip); m.update(A=A, ip=ip, dir=d, cmd=vpk); out.append(m)
    return out


def model_frames(m):
    A, ip = m["A"], m["ip"]; lo, hi = ip - int(PRE * 30), min(ip + int(POST * 30), len(A)); B = A[lo:hi].copy()
    left = B[0, 1, [0, 2]] - B[0, 5, [0, 2]]; left /= np.linalg.norm(left); fwd = np.array([-left[1], left[0]])      # 把起始朝向转到 +z，左手边转到 +x
    if np.dot(fwd, B[0, 4, [0, 2]] - B[0, 3, [0, 2]]) < 0: fwd = -fwd
    o = B[0, 0, [0, 2]].copy(); rel = B[:, :, [0, 2]] - o
    out = np.stack([rel @ left, B[:, :, 1], rel @ fwd], -1)
    return dict(fps=30, t0=PRE, frames=[[round(float(v), 3) for v in f.ravel()] for f in out])


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    H = human_all(); print("真人试验", len(H), flush=True)
    M = model_all(load_model("runs/e002_s1")); print("模型次数", len(M), flush=True)
    d = np.load("dataset/locomotion3.npz", allow_pickle=True); pairs = []
    for bname, lo, hi in BINS:
        for pb, dr in PAIRS:
            if pb != bname: continue
            hc = [h for h in H if lo <= h["peak_speed"] < hi and h["dir"] == dr]; mc = [m for m in M if lo <= m["peak_speed"] < hi and m["dir"] == dr]
            if len(hc) < 3 or len(mc) < 1: print("跳过", bname, dr, len(hc), len(mc)); continue
            h, m = pick(hc), pick(mc)
            info = lambda r: dict(peak_speed=round(r["peak_speed"], 2), n_steps=int(r["n_steps"]), disp=round(r["disp"], 2), settle=None if r["settle"] is None else round(r["settle"], 2), delay=None if r["delay"] is None else round(r["delay"], 2))
            pairs.append(dict(label=f"{bname}（重心被带到 {lo}–{hi} 米/秒）· 向{dr}", human=dict(**human_frames(h), **info(h), n=len(hc), src=h["trial"], peak_force=round(h["peak"], 0)),
                              model=dict(**model_frames(m), **info(m), n=len(mc), cmd=m["cmd"])))
            print(pairs[-1]["label"], "真人", info(h), "候选", len(hc), "| 模型", info(m), "候选", len(mc), flush=True)
    data = dict(pairs=pairs, h_names=H_NAMES, h_bones=[[H_NAMES.index(a), H_NAMES.index(b), c] for a, b, c in H_BONES], m_joints=[str(j) for j in d["joint_names"]], m_parents=[int(p) for p in d["parents"]])
    open("viewer/push_demo.js", "w", encoding="utf-8").write("window.PUSH_DEMO=" + json.dumps(data, ensure_ascii=False, separators=(",", ":")) + ";")
    print(os.path.getsize("viewer/push_demo.js"))
