# h--d

**中文** · [English](README.en.md)

一个公开的学习项目：用约两小时的公开动作捕捉数据，在一块笔记本显卡上训练一个能按指令走和跑的小神经网络（GRU，359 万参数，8 位量化后 3.6 MB），并在浏览器里用纯 JavaScript 实时运行。

[![实时演示动图：火柴人走、右转、跑、左转、慢下来、停住，左上角显示当前速度](docs/demo.gif)](https://h--d.com/play.html)

上图录自[实时演示页](https://h--d.com/play.html)：走、右转、跑起来、左转、慢下来、停住，约 10 秒。没有预先录好的动画，每一帧都是神经网络在浏览器里当场算出来的。点图片可以自己操控。

网站：<https://h--d.com> —— 演示、原理、完整的训练过程（包括失败的实验和猜错的地方）、评测数字、数据处理，以及让 AI 助手重做一遍的说明。

## 目录

| 目录 | 内容 |
|---|---|
| `motion/data/` | 读取 CMU（ASF/AMC）和 100STYLE（BVH），统一成 22 关节骨架，生成训练集 |
| `motion/model/` | 特征、训练、生成、钉脚、评测、8 位量化、导出给浏览器 |
| `motion/viewer/` | 本地查看器和浏览器运行时 `runtime.js` |
| `deploy/pages/` | 网站各页面的正文，以及写给 AI 的 `reproduce.md`、`llms.txt` |
| `deploy/build_site.py`、`build_data.py` | 把正文、图表数据和模型拼成 `site/` |
| `site/` | 构建好的静态网站（含线上模型和演示片段） |

仓库里没有原始数据集、处理后的训练集和训练中间产物。数据请从官方来源获取，步骤见 [`deploy/pages/reproduce.md`](deploy/pages/reproduce.md)。

## 下载模型

训练好的模型在 [Releases](https://github.com/kk8o/h--d/releases/latest)：

- `model.c1439843aa.bin` + `model.json`：浏览器用的 8 位量化版（3.6 MB），就是网站上在跑的那个，配合 `site/runtime.js` 使用。仓库的 `site/` 里也有同一份。
- `model.pt`：PyTorch 检查点（14.4 MB），可以用来生成、评测、继续训练或微调。放到 `motion/runs/<名字>/model.pt` 即可被脚本读取。

检查点是 pickle 文件，加载时可以执行代码，请核对 Release 里的校验值。

## 状态

进行中，很不完善：跑步时脚会滑，只会向前走，站立靠一条规则稳住。多数数字来自单个随机种子。代码是边做实验边写的，没有整理成库。

## 交流

问题、不一样的复现结果、对页面上说法的质疑，都欢迎提到 [Issues](https://github.com/kk8o/h--d/issues)。

## 许可

代码和网站文字采用 [MIT 许可证](LICENSE)。`site/clips.json` 里的演示片段和模型权重源自下面两个数据集，使用时请同时遵守它们各自的条款。

## 数据致谢

- The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217.
- The 100STYLE Dataset - Ian Mason. Mason, Starke, Komura (2022), doi:10.1145/3522618, CC BY 4.0.
