"""从 CMU 原始数据生成第一版训练集：平地上的走与跑，30 帧/秒，22 关节世界坐标。

用法: python data/build_dataset.py <cmu目录> [输出目录]
"""
from __future__ import annotations
import sys, os, re, json, glob, time
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from cmu import Skeleton, load_amc, PARENTS, JOINT_NAMES, MIRROR

INC = re.compile(r"walk|run|jog|wander|navigate")
# 第一版只要中性的平地移动：排除地形、道具、跳跃、带情绪或角色扮演的风格
EXC = re.compile(
    r"stair|\bstep|climb|ladder|uneven|terrain|obstacle|stool|jump|hop|leap|dive|roll|skip|duck|"
    r"\bover\b|under|ball|dribbl|kick|carry|pick|\bsit|danc|playground|swing|push|pull|\bbox|cart|suitcase|"
    r"mickey|sneak|wound|balanc|bounc|stiff|march|stretch|careful|creep|tiptoe|drunk|limp|zombie|"
    r"\bold|sad|happy|angry|anger|frustrat|child|\bcat\b|chicken|dinosaur|monkey|robot|ghost|penguin|elderly|"
    r"macho|strut|sexy|cool|proud|depress|scared|shy|clumsy|painful|injur|hurt|hobble|shuffle|drag|"
    r"crouch|crawl|slope|beam|heel|toes|arms|\bhand|\bhead|wave|\blook|search|bend|bent|squat|lean|trip|"
    r"stumble|fall|slip|dodge|punch|sword|gun|golf|bask|soccer|throw|catch|wash|drink|\beat|phone|talk|"
    r"laugh|yawn|scratch|shake|\bpass|follow|partner|person|\btwo\b|both|couple|mope|joy|nurs|weav|vault|"
    r"exagg|rope|spin|twirl|pirouette|cartwheel|baby|charl|george|vignet|story|pregnant|moonwalk|"
    r"stern|lavish|achey|ghetto|wild|stealth|traffic|wide|narrow|scramble|seat|subject"
)
MIN_FRAMES = 32  # 短于约 1 秒的片段不要


def main():
    base = sys.argv[1]
    out_dir = sys.argv[2] if len(sys.argv) > 2 else "dataset"
    os.makedirs(out_dir, exist_ok=True)
    clips, names, descs, gaits, skipped = [], [], [], [], []
    t0 = time.time()
    for meta_path in sorted(glob.glob(os.path.join(base, "*", "meta.json")), key=lambda p: int(os.path.basename(os.path.dirname(p)))):
        subj = os.path.basename(os.path.dirname(meta_path))
        meta = json.load(open(meta_path, encoding="utf-8"))
        want = {t: d for t, d in meta["trials"].items() if INC.search(d.lower()) and not EXC.search(d.lower())}
        if not want:
            continue
        sk = Skeleton(os.path.join(base, subj, f"{subj}.asf"))
        for t, d in sorted(want.items()):
            amc = os.path.join(base, subj, f"{subj}_{t}.amc")
            if not os.path.exists(amc):
                skipped.append((f"{subj}_{t}", "缺文件")); continue
            try:
                P = sk.fk(load_amc(amc))
            except Exception as e:  # 个别文件格式异常
                skipped.append((f"{subj}_{t}", repr(e)[:80])); continue
            if len(P) < MIN_FRAMES:
                skipped.append((f"{subj}_{t}", f"太短 {len(P)} 帧")); continue
            speed = np.linalg.norm(np.diff(P[:, 0, [0, 2]], axis=0), axis=1) * 30
            if not np.isfinite(P).all() or speed.max() > 9 or not (0.5 < np.median(P[:, 0, 1]) < 1.3):
                skipped.append((f"{subj}_{t}", f"数值异常 最大速度 {speed.max():.1f} 骨盆高 {np.median(P[:,0,1]):.2f}")); continue
            # 把地面对齐到 y=0：以脚趾高度的低分位数为地面
            ground = np.percentile(P[:, [4, 8], 1], 2)
            P[:, :, 1] -= ground
            clips.append(P); names.append(f"{subj}_{t}"); descs.append(d)
            gaits.append(1 if re.search(r"run|jog", d.lower()) else 0)
    starts = np.cumsum([0] + [len(c) for c in clips])
    pos = np.concatenate(clips, 0)
    np.savez_compressed(
        os.path.join(out_dir, "locomotion.npz"),
        pos=pos, starts=starts, names=np.array(names), descs=np.array(descs), gaits=np.array(gaits),
        parents=np.array(PARENTS), joint_names=np.array(JOINT_NAMES), mirror=np.array(MIRROR), fps=30,
    )
    g = np.array(gaits); L = np.diff(starts)
    print(f"片段 {len(clips)} 个，共 {len(pos)} 帧 = {len(pos)/30/60:.1f} 分钟，用时 {time.time()-t0:.0f} 秒")
    print(f"  走 {int((g==0).sum())} 个 {L[g==0].sum()/30/60:.1f} 分钟；跑 {int((g==1).sum())} 个 {L[g==1].sum()/30/60:.1f} 分钟")
    print(f"  片段时长 中位 {np.median(L)/30:.1f} 秒，最长 {L.max()/30:.1f} 秒；受试者 {len(set(n.split('_')[0] for n in names))} 人")
    print(f"  跳过 {len(skipped)} 个:", skipped[:12])

    # 导出几段样本给查看器
    picks = {}
    for key, pat in [("走", r"^walk$"), ("跑", r"^run"), ("走并转弯", r"90.degree"), ("绕八字", r"8"), ("走停走", r"stop")]:
        for i, d in enumerate(descs):
            if re.search(pat, d.lower()) and len(clips[i]) > 90:
                picks[key] = i; break
    sample = {
        "fps": 30, "parents": PARENTS, "joints": JOINT_NAMES,
        "clips": [{"label": f"{k}（{names[i]}：{descs[i]}）", "frames": np.round(clips[i], 4).reshape(len(clips[i]), -1).tolist()} for k, i in picks.items()],
    }
    os.makedirs("viewer", exist_ok=True)
    with open("viewer/samples.js", "w", encoding="utf-8") as f:
        f.write("window.MOTION_DATA = " + json.dumps(sample, ensure_ascii=False, separators=(",", ":")) + ";\n")
    print("  样本:", [c["label"] for c in sample["clips"]])


if __name__ == "__main__":
    main()
