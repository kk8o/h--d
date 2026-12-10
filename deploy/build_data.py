"""把网站图表要用的数字从实验记录里取出来，写成 site/data.json。数字只来自 motion/runs 和数据集，不手填。

用法（在 C:/h--d 下）: motion/.venv/Scripts/python deploy/build_data.py
"""
import json, os, collections
import numpy as np, torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "motion", "runs")
ev = lambda r: json.load(open(os.path.join(R, r, "eval.json"), encoding="utf-8"))
lg = lambda r: json.load(open(os.path.join(R, r, "log.json")))
out = {}

# 训练曲线
out["curves"] = {k: [dict(step=x["step"], p_self=x["p_self"], val_tf=x["val_tf"], val_ar=x["val_ar"], secs=x["secs"]) for x in lg(r)]
                 for k, r in (("base", "s_E2"), ("finetune", "s_I4"))}

# 评测
runs = dict(base="s_E2", cur="s_I4", cur_q8="s_I4_q8", h512="z_h512", h512_q8="z_h512_q8", h256="z_h256", h256_q8="z_h256_q8",
            h256_s1_q8="z_h256_s1_q8", h256_s2_q8="z_h256_s2_q8", h256_two_a_q8="y_h256_a_q8", h256_two_b_q8="y_h256_b_q8",
            h128="z_h128", h128_q8="z_h128_q8", h64="z_h64", d_a_q8="d_h256_w0.3_q8", d_b_q8="d_h256_w0_q8", d_f1_q8="d_h256_f1_q8", d_f2_q8="d_h256_f2_q8")
out["eval"] = {k: {m: (None if isinstance(v, float) and v != v else v) for m, v in ev(r).items()} for k, r in runs.items()}

# 线上模型（实验 002 的种子 1，8 位量化）。"cur" 那一组是上一版线上模型，训练过程和压缩实验都是在它上面做的，所以留着
for _k, _r in (("live_q8", "e002_s1_q8"), ("live", "e002_s1"), ("live_base", "e002_s1_base")):      # live_base：修站立之前的那一版
    out["eval"][_k] = {m: (None if isinstance(v, float) and v != v else v) for m, v in ev(_r).items()}
# 后退、侧移四个场景（experiments/002）：线上模型，加上实验组、对照组各三个种子的范围。键写成"场景_指标"，网页表格按键取数
e2 = lambda r: json.load(open(os.path.join(R, r, "eval002.json"), encoding="utf-8"))
SC, ME = ("后退走", "后退跑", "侧走", "侧跑"), ("速度跟随", "朝向最大偏转_度", "脚滑", "同模型向前的脚滑", "骨盆高度", "脚间距_95")
out["eval"]["live_moves"] = {f"{sc}_{m}": e2("e002_s1_q8")[sc][m] for sc in SC for m in ME}
for grp, key in (("e002", "moves_new"), ("e001_new", "moves_ctl")):
    rs = [e2(f"{grp}_s{i}") for i in range(3)]
    out["eval"][key] = {f"{sc}_{m}_{nm}": f([r[sc][m] for r in rs]) for sc in SC for m in ("脚滑", "脚间距_95") for nm, f in (("最小", min), ("最大", max))}
    out["eval"][key]["全部合格的种子数"] = sum(bool(r["四个场景全部合格"]) for r in rs)

# 新加的数据（后退、侧移、原地），分钟
d3 = np.load(os.path.join(ROOT, "motion", "dataset", "locomotion3.npz"), allow_pickle=True)
L3 = np.diff(d3["starts"]); f3 = float(d3["fps"]); k3, g3 = d3["kind"], d3["gaits"]
out["eval"]["data3"] = {"小时": len(d3["pos"]) / f3 / 3600, "片段": len(L3), "新片段": int(len(L3) - int(d3["n_base"])),
    **{f"{n}_分钟": float(L3[(k3 == kd) & (g3 == gg)].sum() / f3 / 60) for n, kd, gg in (("后退走", 1, 0), ("后退跑", 1, 1), ("侧走", 2, 0), ("侧跑", 2, 1), ("原地", 3, 0))}}

# 数据集
d = np.load(os.path.join(ROOT, "motion", "dataset", "locomotion2.npz"), allow_pickle=True)
L = np.diff(d["starts"]); fps = float(d["fps"]); src, g = d["source"], d["gaits"]
out["dataset"] = dict(fps=fps, frames=int(len(d["pos"])), hours=round(len(d["pos"]) / fps / 3600, 2), joints=[str(x) for x in d["joint_names"]],
    parts=[dict(source=("CMU", "100STYLE")[s], gait=("走", "跑")[k], clips=int(((src == s) & (g == k)).sum()),
                minutes=round(float(L[(src == s) & (g == k)].sum() / fps / 60), 1)) for s in (0, 1) for k in (0, 1)],
    clip_seconds=[round(float(v), 1) for v in np.percentile(L / fps, [5, 25, 50, 75, 95])])

# 默认步频曲线
ck = torch.load(os.path.join(R, "s_I4", "model.pt"), map_location="cpu", weights_only=False)
out["cadence"] = {n: [[round(float(a), 2), round(float(b), 2)] for a, b in c[~np.isnan(c[:, 0])]] for n, c in zip(("walk", "run"), ck["cad_curve"])}
out["params"] = int(ck["params"])
# 真实动捕数据上用同一方法量出的着地脚速（米/秒）。来自当时的诊断脚本，评测套件不重复计算，所以写在这里
out["refs"] = dict(skate_walk=0.08, skate_run=0.13, toe_height_cm=1.8)
json.dump(out, open(os.path.join(ROOT, "site", "data.json"), "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))
print(json.dumps(out["dataset"], ensure_ascii=False)); print(out["cadence"]); print(out["curves"]["base"])
print({k: v for k, v in out["eval"]["base"].items()})
