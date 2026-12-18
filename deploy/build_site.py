"""把网站需要的文件凑齐到 site/（0.3.0）：运行时脚本、模型权重、3D 角色、各页 HTML。

用法: python deploy/build_site.py        （在 C:/h--d 下运行）
  · deploy/pages/*.html 是各页正文（第一行注释写 标题 | 描述 | 导航键），这里套上统一的页头页脚
  · deploy/play.html 是全屏操控页（自带样式和脚本），这里只填版本号
  · deploy/experiments.json 生成"实验"页的档案列表（替换 experiments.html 里的 <!--EXPERIMENTS-->）
  · 模型来自 motion/viewer/e029/s1（实验 029 种子 1，带标准站姿）
  · 3D 角色：three.js、three-vrm（MIT，带许可文件）和两个 VRM（pixiv 示例、自制大肥鱼）
对外的文件里不出现项目名。英文版这一轮没有重写：site/en/ 保持原样，等中文版定稿再译。
"""
import glob, hashlib, html, json, os, re, shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SRC, DST = os.path.join(ROOT, "motion", "viewer"), os.path.join(ROOT, "site")
MODEL = os.path.join(SRC, "e029", "s1")
VERSION, VDATE = "0.3.0", "2026-12"
REPO = "https://github.com/kk8o/h--d"
SITE = "https://h--d.com/"
h = lambda b: hashlib.sha256(b).hexdigest()[:10]
read = lambda p: open(p, encoding="utf-8").read()
def write(p, s):
    os.makedirs(os.path.dirname(p), exist_ok=True); open(p, "w", encoding="utf-8", newline="\n").write(s)

# ---- 运行时脚本：把源码路径换成读者能懂的说法 ----
js = {}
for f in ("runtime.js", "body.js", "pose2rot.js", "shell3d.js"):
    s = read(os.path.join(SRC, f))
    s = s.replace("model/generate.py", "训练端的生成脚本").replace("model/footlock.py", "离线版").replace("generate.py", "生成脚本")
    s = s.replace("只在本地用。", "").replace("（试验，只在本地）", "")
    js[f] = s; write(os.path.join(DST, f), s)

# ---- 模型：文件名带内容哈希（Cloudflare 会缓存几小时，换了模型不能让人拿到旧的） ----
for old in glob.glob(os.path.join(DST, "model.*.bin")): os.remove(old)
blob = open(os.path.join(MODEL, "model.bin"), "rb").read(); bin_name = f"model.{h(blob)}.bin"
open(os.path.join(DST, bin_name), "wb").write(blob)
meta = json.load(open(os.path.join(MODEL, "model.json"), encoding="utf-8")); meta["bin"] = bin_name; meta["bin_bytes"] = len(blob)
json.dump(meta, open(os.path.join(DST, "model.json"), "w", encoding="utf-8"), ensure_ascii=False, separators=(",", ":"))

# ---- 3D 角色：程序库和角色文件 ----
LIB = [("lib/three/three.module.js",), ("lib/three/three.core.js",), ("lib/three/LICENSE",), ("lib/three/addons/loaders/GLTFLoader.js",),
       ("lib/three/addons/utils/BufferGeometryUtils.js",), ("lib/three/addons/utils/SkeletonUtils.js",),
       ("lib/three-vrm/three-vrm.module.min.js",), ("lib/three-vrm/LICENSE",), ("assets/vrm/sample.vrm",), ("assets/vrm/dafeiyu.vrm",)]
for (rel,) in LIB:
    s, d = os.path.join(SRC, rel), os.path.join(DST, rel)
    os.makedirs(os.path.dirname(d), exist_ok=True)
    if not os.path.exists(d) or os.path.getsize(d) != os.path.getsize(s) or open(d, "rb").read() != open(s, "rb").read(): shutil.copyfile(s, d)
write(os.path.join(DST, "assets", "vrm", "LICENSE.txt"), """sample.vrm
  VRM1_Constraint_Twist_Sample, (c) 2022 pixiv Inc.
  VRM Public License 1.0 (https://vrm.dev/licenses/1.0/): redistribution and modification allowed, credit unnecessary.

dafeiyu.vrm
  大肥鱼（鲸鱼娘·女仆）
  Original character design "溟月" (c) 上善无形; maid outfit design (c) ZipZipPipe. Licensed CC BY-NC-SA 4.0.
  This 3D adaptation is also offered under CC BY-NC-SA 4.0 (https://creativecommons.org/licenses/by-nc-sa/4.0/).
  Attribution required, non-commercial use only, share alike.
  3D model made with Charakuru + Tripo (contains AI-generated content).
""")

# ---- 页面里的图（角色页的制作过程） ----
os.makedirs(os.path.join(DST, "img"), exist_ok=True)
for f in glob.glob(os.path.join(ROOT, "deploy", "img", "*.webp")): shutil.copyfile(f, os.path.join(DST, "img", os.path.basename(f)))

# ---- 全屏操控页：填版本号 ----
ver = lambda s: h(s.encode())
play = read(os.path.join(ROOT, "deploy", "play.html"))
for k, f in (("__V_RUNTIME__", "runtime.js"), ("__V_BODY__", "body.js"), ("__V_POSE2ROT__", "pose2rot.js"), ("__V_SHELL__", "shell3d.js")): play = play.replace(k, ver(js[f]))
write(os.path.join(DST, "play.html"), play)

# ---- 实验档案 ----
EXP = json.load(open(os.path.join(ROOT, "deploy", "experiments.json"), encoding="utf-8"))
MD = {os.path.basename(p)[:3]: os.path.basename(p) for p in glob.glob(os.path.join(ROOT, "motion", "experiments", "*.md"))}
CLS = {"成立": "ok", "不成立": "no", "部分成立": "part", "可行性通过": "part", "只报告": "", "未完成": "wait"}
def exp_list():
    tags = []
    for e in EXP:
        for t in e["tags"]:
            if t not in tags: tags.append(t)
    out = ['<div class="filters" role="group" aria-label="按主题筛选"><button aria-pressed="true" data-tag="">全部</button>'
           + "".join(f'<button aria-pressed="false" data-tag="{html.escape(t)}">{html.escape(t)}</button>' for t in tags) + "</div>", '<ol class="archive">']
    for e in reversed(EXP):
        no, md = e["no"], MD.get(e["no"])
        link = f' <a href="{REPO}/blob/main/motion/experiments/{md}">完整记录 ↗</a>' if md else ""
        rows = "".join(f"<dt>{k}</dt><dd>{html.escape(v)}</dd>" for k, v in (("问题", e["question"]), ("改了什么", e["change"]), ("结果", e["finding"]), ("用在哪", e["online"])) if v)
        out.append(f'<li data-tags="{html.escape(" ".join(e["tags"]))}"><details><summary><span class="no">{no}</span><span class="t">{html.escape(e["title"])}</span>'
                   f'<span class="tag {CLS.get(e["result"], "")}">{html.escape(e["result"])}</span><span class="d">{e["date"][5:]}</span></summary>'
                   f'<dl>{rows}</dl><p class="small">{"、".join(e["tags"])}{link}</p></details></li>')
    out.append("</ol>")
    n = {k: sum(1 for e in EXP if e["result"] == k) for k in CLS}
    summary = f'<p class="small dim">共 {len(EXP)} 条：成立 {n["成立"]}、部分成立 {n["部分成立"]}、不成立 {n["不成立"]}、未完成 {n["未完成"]}。003–009 是一条偏离主线的探索（被推一把的反应），不在这里。</p>'
    return summary + "\n" + "\n".join(out)

# ---- 各页：套页头页脚 ----
NAV = [("index", "首页", "./"), ("play", "试一试", "play.html"), ("experiments", "实验", "experiments.html"), ("how", "原理", "how.html"),
       ("character", "角色", "character.html"), ("data", "数据", "data.html"), ("reproduce", "复现", "reproduce.html"), ("about", "关于", "about.html")]
ICON = "data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' fill='%230c0c0c'/%3E%3Crect x='6' y='14' width='8' height='3' fill='%23f4f4f4'/%3E%3Crect x='18' y='14' width='8' height='3' fill='%23f4f4f4'/%3E%3C/svg%3E"
fv = lambda f: h(open(os.path.join(DST, f), "rb").read())
PAGES = os.path.join(ROOT, "deploy", "pages")
for f in sorted(os.listdir(PAGES)):
    if f.endswith((".txt", ".md")): shutil.copyfile(os.path.join(PAGES, f), os.path.join(DST, f))
    if not f.endswith(".html"): continue
    src = read(os.path.join(PAGES, f))
    head, body = src.split("-->", 1); title, desc, key = [x.strip() for x in head.replace("<!--", "").split("|")]
    body = body.replace("<!--EXPERIMENTS-->", exp_list() if f == "experiments.html" else "").replace("__VERSION__", VERSION)
    cur = ' aria-current="page"'
    nav = "".join(f'<li><a href="{u}"{cur if k == key else ""}>{t}</a></li>' for k, t, u in NAV)
    page = "" if f == "index.html" else f
    full_title = title if f == "index.html" else f"{title} · h--d"
    out = f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{full_title}</title>
<meta name="description" content="{desc}">
<link rel="canonical" href="{SITE + page}">
<link rel="icon" href="{ICON}">
<link rel="stylesheet" href="site.css?v={fv('site.css')}">
</head>
<body>
<a class="skip" href="#main">跳到正文</a>
<header class="site-header"><div class="in">
  <a class="brand" href="./" aria-label="h--d 首页">h--d</a><span class="ver">v{VERSION}</span>
  <nav aria-label="主导航"><ul>{nav}<li><a href="{REPO}" rel="noopener">GitHub ↗</a></li></ul></nav>
</div></header>
<main id="main" class="page-{key}">{body.strip()}
</main>
<footer><div class="in">
  <div><span class="brand">h--d</span> © 2026 / Always unfinished_</div>
  <div>一个公开的学习项目 · v{VERSION}（{VDATE}） · <a href="about.html#licenses">数据与许可</a> · <a href="{REPO}">源码</a> · <a href="{REPO}/issues">讨论</a> · <a href="llms.txt">llms.txt</a></div>
</div></footer>
<script src="charts.js?v={fv('charts.js')}" defer></script>
<script src="site.js?v={fv('site.js')}" defer></script>
</body>
</html>
"""
    write(os.path.join(DST, f), out)

# ---- 检查：自己写的文本里不出现项目名。lib/ 和 assets/ 是第三方库和角色文件（VRM 规范里"人形骨架"的英文词与之相同），不查；
# shell3d.js 里这个词只允许作为 three-vrm 的接口名出现 ----
bad = []
for d, _, fs in os.walk(DST):
    for f in fs:
        p = os.path.join(d, f); rel = os.path.relpath(p, DST).replace("\\", "/")
        if rel.startswith(("lib/", "assets/", "en/")) or not f.endswith((".html", ".js", ".json", ".md", ".txt", ".css")): continue
        s = read(p)
        if rel == "shell3d.js": s = s.replace("vrm.h" + "umanoid", "")
        if "umanoid" in s: bad.append(rel)
assert not bad, bad
for d, _, fs in os.walk(DST):
    for f in sorted(fs):
        p = os.path.join(d, f)
        if os.path.getsize(p) > 200_000: print(f"{os.path.relpath(p, DST):40s} {os.path.getsize(p) / 1e6:7.2f} MB")
print("ok", VERSION)
