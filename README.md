# h--d

**中文** · [English](README.en.md)

一个公开的学习项目：用约三小时的公开动作捕捉数据（外加 52 次跳），在一块笔记本显卡上训练一个能按指令走、跑、后退、侧移和跳的小神经网络（GRU，359 万参数，8 位量化后 3.6 MB），并在浏览器里用纯 JavaScript 实时运行。0.3 起，位置、起跳时机和站稳由程序负责，模型只管身体；外面还可以套上 3D 角色（VRM）。

[![实时演示动图：火柴人走、右转、跑、左转、慢下来、停住，左上角显示当前速度](docs/demo.gif)](https://h--d.com/play.html)

上图录自[实时演示页](https://h--d.com/play.html)：走、右转、跑起来、左转、慢下来、停住，约 10 秒。没有预先录好的动画，每一帧都是神经网络在浏览器里当场算出来的。点图片可以自己操控。

网站：<https://h--d.com> —— 演示、原理、全部实验的档案（包括不成立的）、角色怎么做、数据处理，以及让 AI 助手重做一遍的说明。

## 目录

| 目录 | 内容 |
|---|---|
| `motion/data/` | 读取 CMU（ASF/AMC）、100STYLE 和 ACCAD（BVH），统一成 22 关节骨架，生成训练集 |
| `motion/experiments/` | 每次实验的预先登记和结果（先登记再训练） |
| `motion/model/` | 特征、训练、生成、钉脚、评测、8 位量化、导出给浏览器 |
| `motion/viewer/` | 本地查看器、浏览器运行时 `runtime.js`（网络的矩阵乘法默认用 WASM SIMD，源码 `matvec.wat`，用 `wasm_embed.py` 嵌进 runtime.js；不支持时用纯 JS）、体态 `body.js`、3D 角色 `shell3d.js` |
| `deploy/pages/` | 网站各页面的正文，以及写给 AI 的 `reproduce.md`、`llms.txt` |
| `deploy/build_site.py`、`build_data.py` | 把正文、图表数据和模型拼成 `site/` |
| `site/` | 构建好的静态网站（含线上模型）。three.js、three-vrm 和网站用的瘦身版角色文件构建时才生成或复制进去，不在仓库里（大肥鱼的原版在 `characters/`） |

仓库里没有原始数据集、处理后的训练集和训练中间产物。数据请从官方来源获取，步骤见 [`deploy/pages/reproduce.md`](deploy/pages/reproduce.md)。

## 下载模型

训练好的模型在 [Releases](https://github.com/kk8o/h--d/releases/latest)：

- `model.07e0861c1c.bin` + `model.json`：浏览器用的 8 位量化版（3.6 MB），就是网站上在跑的那个，配合 `site/runtime.js` 使用（跳和站稳要用 0.3 的运行时）。仓库的 `site/` 里也有同一份。
- `model.pt`：PyTorch 检查点（14.4 MB），可以用来生成、评测、继续训练或微调。放到 `motion/runs/<名字>/model.pt` 即可被脚本读取。

检查点是 pickle 文件，加载时可以执行代码，请核对 Release 里的校验值。

## 状态

进行中，很不完善：跑速 2.6–2.9 米/秒几乎不腾空（由程序跳过），加了跳以后跑的脚滑变多，还不会“登上高处”的跳，不会斜着走。代码是边做实验边写的，没有整理成库。

## 交流

问题、不一样的复现结果、对页面上说法的质疑，都欢迎提到 [Issues](https://github.com/kk8o/h--d/issues)。

## 许可

代码和网站文字采用 [MIT 许可证](LICENSE)。`characters/` 里的角色文件不在 MIT 范围内，许可见各自目录（大肥鱼女仆版、小童版，克劳德短裙版，GPT 龙娘：CC BY-NC-SA 4.0）。`site/clips.json` 里的演示片段和模型权重源自下面三个数据集，使用时请同时遵守它们各自的条款。

## 数据致谢

- The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217.
- The 100STYLE Dataset - Ian Mason. Mason, Starke, Komura (2022), doi:10.1145/3522618, CC BY 4.0.
- ACCAD Motion Capture Library - Advanced Computing Center for the Arts and Design, The Ohio State University, CC BY 3.0.

网站上的角色：大肥鱼女仆版和小童版（原设计「溟月」© 上善无形，女仆版设计 © ZipZipPipe，CC BY-NC-SA 4.0；3D 版同许可）、克劳德短裙版、GPT 龙娘（原角色形象作者佚名，CC BY-NC-SA 4.0；3D 版同许可）、VRM1_Constraint_Twist_Sample（© 2022 pixiv Inc.，VRM Public License 1.0）。
