"""把训练好的模型导出给浏览器：viewer/model.bin（全部权重，float32）+ viewer/model.json（说明与起步状态）。

用法: python model/export_web.py --run runs/s_E2
"""
from __future__ import annotations
import argparse, os, sys, json, math
import numpy as np, torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import features as F


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="runs/s_E2")
    ap.add_argument("--dataset", default="dataset/locomotion.npz")
    ap.add_argument("--out", default="viewer")
    ap.add_argument("--bits", type=int, default=8, help="8 = 量化（体积约四分之一，评测无差别）；32 = 原始 float32")
    a = ap.parse_args()
    ck = torch.load(os.path.join(a.run, "model.pt"), weights_only=False)
    F.set_lead(int(ck.get("lead", 0))); F.set_jump(int(ck.get("jump", 0) or 0))      # 实验 015、020 的模型多几个输入
    assert int(ck.get("jump", 0) or 0) != 2, "实验 025 的高度路线输入还没有移植到浏览器"
    assert not ck.get("keys"), "实验 026 的关键姿态输入还没有移植到浏览器"
    assert not ck.get("branch_of"), "实验 028 的跳分支还没有移植到浏览器"
    assert ck["d_in"] == F.D_IN
    order = ["enc.0.weight", "enc.0.bias"]
    for l in (0, 1): order += [f"gru.weight_ih_l{l}", f"gru.weight_hh_l{l}", f"gru.bias_ih_l{l}", f"gru.bias_hh_l{l}"]
    order += ["dec.0.weight", "dec.0.bias", "dec.2.weight", "dec.2.bias"]
    blob, tensors, off = [], {}, 0
    os.makedirs(a.out, exist_ok=True)
    if a.bits == 32:
        for k in order:
            w = ck["state"][k].cpu().numpy().astype("<f4")
            tensors[k] = {"offset": off, "shape": list(w.shape)}; blob.append(w.reshape(-1)); off += w.size
        np.concatenate(blob).tofile(os.path.join(a.out, "model.bin")); nbytes = off * 4
    else:
        # 8 位：权重矩阵每行一个比例（与 model/quantize.py 相同），存 int8 + 每行比例 float32；偏置仍是 float32。offset 以字节计
        q = 2 ** (a.bits - 1) - 1; assert a.bits == 8
        for k in order:
            w = ck["state"][k].cpu().numpy().astype("<f4")
            if w.ndim == 2:
                sc = np.maximum(np.abs(w).max(1, keepdims=True), 1e-12) / q
                qi = np.clip(np.round(w / sc), -q, q).astype(np.int8)
                tensors[k] = {"offset": off, "shape": list(w.shape), "q": 1, "scale": off + qi.size}
                blob += [qi.tobytes(), sc.astype("<f4").tobytes()]; off += qi.size + sc.size * 4
            else:
                tensors[k] = {"offset": off, "shape": list(w.shape)}; blob.append(w.tobytes()); off += w.size * 4
        open(os.path.join(a.out, "model.bin"), "wb").write(b"".join(blob)); nbytes = off

    # 起步状态：与 generate.py 相同，从真实行走片段 5_01 的第 20 帧开始
    d = np.load(a.dataset); P, st, names = d["pos"], d["starts"], list(d["names"])
    c = P[st[names.index("5_01")]:st[names.index("5_01") + 1]]
    canon = ck["bone_len"]
    c = F.project(c, d["parents"], canon); c[:, :, 1] -= np.percentile(c[:, [4, 8], 1], 2)
    prog = bool(ck.get("prog_root"))      # 实验 022：起始姿态和过去的路相对程序位置（强平滑的路线），与 eval001.load 相同
    if prog: F.PROG_ROOT, sg_, F.CTRL_SIGMA = True, F.CTRL_SIGMA, ck["ctrl_sigma"]
    x0, _ = F.extract(c); t0 = 20; r0, y0 = F.root_traj(c)
    if prog: r0 = F.root_traj(c, F.CTRL_SIGMA)[0]; F.PROG_ROOT, F.CTRL_SIGMA = False, sg_
    PS = slice(F.D_TRAJ, F.D_TRAJ + F.D_POSE)
    cc = [x[~np.isnan(x[:, 0])].tolist() for x in ck["cad_curve"]]
    fl = lambda v: [round(float(x), 6) for x in np.asarray(v).reshape(-1)]
    extra = {}
    if "cad_curve_dir" in ck:      # 步态 × 方向（前/后/侧）各一条"速度→步频"曲线；没数据的是空表，运行时退回向前的曲线
        extra["cad_curve_dir"] = [[x[~np.isnan(x[:, 0])].tolist() for x in g] for g in ck["cad_curve_dir"]]
    if ck.get("ctrl_sigma"): extra["ctrl_sigma"] = float(ck["ctrl_sigma"])
    if prog: extra["prog"] = 1
    meta = dict(
        hidden=int(ck["hidden"]), d_in=F.D_IN, d_out=F.D_OUT, n_j=F.N_J, fps=F.FPS, past=F.PAST, future=F.FUTURE,
        d_traj=F.D_TRAJ, d_pose=F.D_POSE, tensors=tensors, bits=a.bits,
        x_mean=fl(ck["x_mean"]), x_std=fl(ck["x_std"]), y_mean=fl(ck["y_mean"]), y_std=fl(ck["y_std"]),
        style_mean=fl(ck["style_stats"][0, 0]), style_std=fl(ck["style_stats"][0, 1]), cad_curve=cc,
        bone_len=fl(canon), parents=[int(v) for v in d["parents"]], joints=[str(n) for n in d["joints"]] if "joints" in d else None,
        init=dict(pose=fl(x0[t0, PS]), phase=math.atan2(float(x0[t0, -2]), float(x0[t0, -1])),
                  hist=[[float(r0[k, 0]), float(r0[k, 1]), float(y0[k])] for k in range(t0 - 15, t0 + 1)]),
        **({"lead": 1} if F.D_LEAD else {}), **({"jump": 1, "jump_stats": {k: ({kk: float(vv) for kk, vv in v.items()} if isinstance(v, dict) else float(v)) for k, v in ck["jump_stats"].items()}} if F.D_JUMP and ck.get("jump_stats") else {}), **extra,
    )
    json.dump(meta, open(os.path.join(a.out, "model.json"), "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
    print("已导出", round(nbytes / 1e6, 2), "MB，", a.bits, "位；来源", a.run)


if __name__ == "__main__":
    main()
