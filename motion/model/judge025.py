"""实验 025 按登记逐条判定（线与实验 024 相同）。用法（在 motion/ 下）: python model/judge025.py"""
import sys, os
sys.stdout.reconfigure(encoding="utf-8"); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import judge023 as J23, judge024 as J24
ARM = [f"runs/e025_s{s}" for s in range(3)]
REF24 = [f"runs/e024_s{s}" for s in range(3)]      # 只报告：实验 024（跳的输入是四列进度）
REF20 = J24.REF20

if __name__ == "__main__":
    print("== J 跳（每种做法 × 每个条件，3 个种子至少 2 个满足 G1–G6、G8）")
    J, E = J24.jump_part(ARM, "本实验")
    print("== W 没学坏走跑（实验 023 的三条，对照同样 6 个模型）")
    R = [J23.load(r) for r in J23.REF]; A = [J23.load(r) for r in ARM]
    assert all(a["程序定位置"] and a["接法"] == "glide5" for a in A)
    hs = []
    for key, nm in (("skate", "脚滑"), ("acc", "加速度峰")):
        over, better = J23.compare(A, R, key, "本实验"); hs.append(len(over) <= 2); print(f"   {nm} 超出 {len(over)} 项 {over or ''} → {'成立' if hs[-1] else '不成立'}；比对照全部都小的有 {better} 项")
    n3 = sum(not J23.absolute(a, R) for a in A); hs.append(n3 >= 2)
    for s, a in enumerate(A): print(f"   种子 {s} 绝对线不满足: {J23.absolute(a, R) or '无'}")
    idle = [e["没按键时双脚同时离地的次数"] for e in E]; idle_ok = sum(all(v == 0 for v in x.values()) for x in idle) >= 2; hs.append(idle_ok)
    print(f"   绝对线 {n3}/3 → {'成立' if n3 >= 2 else '不成立'}；没按键时双脚离地 {idle} → {'成立' if idle_ok else '不成立'}")
    W = all(hs); print(f"   W {'成立' if W else '不成立'}")
    print("== 结论")
    if not W: print("   W 不成立：这组网络不能替换现有模型，不管跳得怎么样")
    for (mode, cond), v in J.items(): print(f"   {J24.NAMES[mode]} · {cond}: {'跳这一项成立' if v else '跳这一项不成立'}；{'可用' if v and W else '不可用'}")
    print("== 只报告：实验 024 的模型（跳的输入是四列进度）")
    J24.jump_part(REF24, "实验 024")
    print("== 只报告：实验 024 的走跑（同样的对照）")
    A24 = [J23.load(r) for r in REF24]
    for key, nm in (("skate", "脚滑"), ("acc", "加速度峰")):
        over, _ = J23.compare(A24, R, key, "实验 024"); print(f"   实验 024 {nm} 超出 {len(over)} 项")
    print("== 只报告：实验 020 的模型（位置由模型定）")
    J24.jump_part(REF20, "实验 020")
