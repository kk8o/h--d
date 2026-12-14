"""实验 022 按登记逐条判定。用法（在 motion/ 下）: python model/judge022.py"""
import json, sys
import numpy as np
sys.stdout.reconfigure(encoding="utf-8")
REF = [f"runs/e015_s{s}" for s in range(3)] + [f"runs/e021z_s{s}" for s in range(3)]      # 对照：现在的做法，6 个模型
ARM = [f"runs/e022_s{s}" for s in range(3)]
KINDS = ("匀速", "起步", "停步", "换方向")
RUNNING = {("匀速", "跑"), ("起步", "跑"), ("停步", "跑"), ("换方向", "前走→前跑"), ("换方向", "前跑→前走")}
load = lambda r: json.load(open(r + "/eval022.json", encoding="utf-8"))


def absolute(e, ref):
    """H3：一个种子的全部 15 个场景，返回不满足的项目。"""
    f = []
    for k in KINDS:
        for n, x in e[k].items():
            if x["pelvis"] < 0.85: f.append(f"{k}{n} 骨盆最低 {x['pelvis']:.3f}")
            if x["yaw"] > 20: f.append(f"{k}{n} 朝向偏 {x['yaw']:.1f}")
            lim = 0.54 if (k, n) in RUNNING else 0.38
            if x["off"] > lim: f.append(f"{k}{n} 骨盆离程序位置 {x['off']:.3f}>{lim}")
            cmin = min(r[k][n]["con"] for r in ref)
            if x["con"] < 0.8 * cmin: f.append(f"{k}{n} 着地比例 {x['con']:.2f}<0.8x{cmin:.2f}")
            if k == "起步" and x["steps"] < 2: f.append(f"{k}{n} 只迈了 {x['steps']} 步")
            if k == "停步" and x["foot_end"] > 0.25: f.append(f"{k}{n} 停下后脚还在动 {x['foot_end']:.2f}")
    return f


if __name__ == "__main__":
    R = [load(r) for r in REF]; A = [load(r) for r in ARM]
    assert all(a["程序定位置"] for a in A) and not any(r["程序定位置"] for r in R)
    for key, nm, hn in (("skate", "脚滑", "H1"), ("acc", "加速度峰", "H2")):
        over = []; better = 0; print(f"== {hn} {nm}：本实验 3 个种子的中位数 ≤ 对照 6 个模型里最大的")
        for k in KINDS:
            for n in R[0][k]:
                ref = [r[k][n][key] for r in R]; arm = [a[k][n][key] for a in A]; m = float(np.median(arm)); ok = m <= max(ref) + 1e-9
                if not ok: over.append(k + n)
                better += m < min(ref)
                print(f"   {k} {n}: 本实验 {[round(v, 3) for v in arm]} 中位 {m:.3f} | 对照 {min(ref):.3f}–{max(ref):.3f}（中位 {float(np.median(ref)):.3f}）→ {'在范围内' if ok else '超出'}{'，比对照全部都小' if m < min(ref) else ''}")
        print(f"   超出 {len(over)} 项 {over or ''} → {hn} {'成立' if len(over) <= 2 else '不成立'}；比对照全部都小的有 {better} 项")
    n3 = 0; print("== H3 每个种子的绝对线")
    for s, a in enumerate(A):
        f = absolute(a, R); n3 += not f; print(f"   种子 {s}: 不满足 {f or '无'}")
    print(f"   {n3}/3 → H3 {'成立' if n3 >= 2 else '不成立'}")
