"""实验 027 按登记逐条判定（J、W 的线与实验 024 相同，另加 H 头的方向）。用法（在 motion/ 下）: python model/judge027.py [实验名，默认 e027]"""
import sys, os, json
sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import judge023 as J23, judge024 as J24
P = sys.argv[1] if len(sys.argv) > 1 else "e027"
ARM = [f"runs/{P}_s{s}" for s in range(3)]
REF24 = [f"runs/e024_s{s}" for s in range(3)]      # 只报告：实验 024（同样的命令，数据没校正）
SCN = ("走 0.9", "快走 1.7", "跑 2.8", "向前跳")


def head(runs, label):
    ok = 0
    for r in runs:
        h = json.load(open(f"{r}/eval027.json", encoding="utf-8")); bad = [f"{k} {h[k]['fwd']:.1f}°" for k in SCN if not 7.0 <= h[k]["fwd"] <= 19.0]; ok += not bad
        print(f"   {label} {r}: " + " | ".join(f"{k} 前倾 {v['fwd']:.1f}° 侧倾 {v['side']:.1f}° 起伏 {v['iqr']:.1f}°" for k, v in h.items()) + f" → {bad or '全部满足'}")
    print(f"   {label}：满足的种子 {ok}/3 → {'成立' if ok >= 2 else '不成立'}"); return ok >= 2


if __name__ == "__main__":
    print("== H 头的方向（走 0.9、快走 1.7、跑 2.8、向前跳四个场景的前倾中位数都在 7–19°；3 个种子至少 2 个）")
    H = head(ARM, "本实验")
    print("== J 跳（每种做法 × 每个条件，3 个种子至少 2 个满足 G1–G6、G8）")
    J, E = J24.jump_part(ARM, "本实验")
    print("== W 没学坏走跑（实验 023 的三条，对照同样 6 个模型）")
    R = [J23.load(r) for r in J23.REF]; A = [J23.load(r) for r in ARM]
    assert all(a["程序定位置"] and a["接法"] == "glide5" for a in A)
    hs = []; cnt = {}
    for key, nm in (("skate", "脚滑"), ("acc", "加速度峰")):
        over, better = J23.compare(A, R, key, "本实验"); cnt[key] = len(over); hs.append(len(over) <= 2); print(f"   {nm} 超出 {len(over)} 项 {over or ''} → {'成立' if hs[-1] else '不成立'}；比对照全部都小的有 {better} 项")
    n3 = sum(not J23.absolute(a, R) for a in A); hs.append(n3 >= 2)
    for s, a in enumerate(A): print(f"   种子 {s} 绝对线不满足: {J23.absolute(a, R) or '无'}")
    idle = [e["没按键时双脚同时离地的次数"] for e in E]; idle_ok = sum(all(v == 0 for v in x.values()) for x in idle) >= 2; hs.append(idle_ok)
    print(f"   绝对线 {n3}/3 → {'成立' if n3 >= 2 else '不成立'}；没按键时双脚离地 {idle} → {'成立' if idle_ok else '不成立'}")
    W = all(hs); print(f"   W {'成立' if W else '不成立'}")
    print("== 和实验 024 比（同样的命令，只差数据）")
    A24 = [J23.load(r) for r in REF24]; c24 = {}
    for key, nm in (("skate", "脚滑"), ("acc", "加速度峰")):
        over, _ = J23.compare(A24, R, key, "实验 024"); c24[key] = len(over)
    J24r, _ = J24.jump_part(REF24, "实验 024")
    nj, nj24 = sum(J.values()), sum(J24r.values())
    notworse = cnt["skate"] <= c24["skate"] and cnt["acc"] <= c24["acc"] and nj >= nj24
    print(f"   走跑超出项数：脚滑 {cnt['skate']}（实验 024 {c24['skate']}），加速度峰 {cnt['acc']}（实验 024 {c24['acc']}）；跳成立的格子 {nj}（实验 024 {nj24}）→ {'不比实验 024 差' if notworse else '比实验 024 差'}")
    print("== 只报告：实验 024 的头")
    head(REF24, "实验 024")
    print("== 结论")
    print(f"   H {'成立' if H else '不成立'}；不比实验 024 差：{'是' if notworse else '否'} → 校正过的数据{'可以作为以后实验的基础' if H and notworse else '不能直接作为以后实验的基础'}")
    print(f"   W {'成立' if W else '不成立'}；" + "；".join(f"{J24.NAMES[m]} · {c}: {'成立' if v else '不成立'}" for (m, c), v in J.items()))
