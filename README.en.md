# h--d

[中文](README.md) · **English**

An open learning project: train a small neural network (GRU, 3.59 million parameters, 3.6 MB after 8-bit quantization) on about three hours of public motion capture data (plus 52 jumps), on one laptop GPU, so that it walks, runs, steps backward and sideways, and jumps on command, then run it live in the browser in plain JavaScript. Since 0.3, position, jump timing and standing still are handled by code and the model only does the body; a 3D character (VRM) can be put on top.

[![Live demo recording: a stick figure walks, turns right, runs, turns left, slows down and stops; the current speed is shown top left](docs/demo.gif)](https://h--d.com/play.html?lang=en)

The recording above is from the [live demo page](https://h--d.com/play.html?lang=en): walk, turn right, break into a run, turn left, slow down, stop, about 10 seconds. There is no pre-recorded animation. Every frame is computed by the neural network in the browser. Click the image to control it yourself. (The speed label in the recording is in Chinese: 走 = walk, 跑 = run, 站 = stand.)

Website: <https://h--d.com/en/> — demo, how it works, an archive of every experiment (including the ones that did not hold), how the character was made, data processing, and instructions for having your own AI coding agent rebuild it.

## Layout

| Directory | Contents |
|---|---|
| `motion/data/` | Reads CMU (ASF/AMC), 100STYLE and ACCAD (BVH), maps both onto one 22-joint skeleton, builds the training set |
| `motion/model/` | Features, training, generation, foot locking, evaluation, 8-bit quantization, export for the browser |
| `motion/viewer/` | Local viewer and the browser runtime `runtime.js` (the network's matrix products use WASM SIMD by default, source `matvec.wat`, embedded by `wasm_embed.py`; falls back to plain JS) |
| `deploy/pages/` | Page bodies for the website (Chinese; English in `deploy/pages/en/`), plus `reproduce.md` and `llms.txt` written for AI agents |
| `deploy/build_site.py`, `build_data.py` | Assemble page bodies, chart data and the model into `site/` |
| `site/` | The built static website (including the live model). three.js, three-vrm and the reduced character files used by the site are copied or generated at build time and are not in the repo (the 大肥鱼 originals are in `characters/`) |

The repository does not contain the raw datasets, the processed training set or intermediate training outputs. Get the data from the official sources; the steps are in [`deploy/pages/en/reproduce.md`](deploy/pages/en/reproduce.md).

Code comments and the experiment tooling are in Chinese. The Chinese pages are the originals; the English pages are translations.

## Download the model

The trained model is in [Releases](https://github.com/kk8o/h--d/releases/latest):

- `model.07e0861c1c.bin` + `model.json`: the 8-bit quantized version for the browser (3.6 MB), the one running on the website; use it with `site/runtime.js` (jumping and standing need the 0.3 runtime). The same files are in `site/` in the repo.
- `model.pt`: the PyTorch checkpoint (14.4 MB) for generation, evaluation, further training or fine-tuning. Put it at `motion/runs/<name>/model.pt` and the scripts will find it.

The checkpoint is a pickle file, which can run code when loaded. Verify it against the checksums in the release.

## Status

In progress and rough: at 2.6–2.9 m/s it barely leaves the ground (code skips that speed range), running foot sliding got worse after adding jumps, it cannot yet jump up onto something, and it cannot walk diagonally. The code was written alongside the experiments and has not been tidied into a library.

## Discussion

Questions, reproduction results that differ, and doubts about anything the pages claim are all welcome in [Issues](https://github.com/kk8o/h--d/issues).

## License

Code and website text are under the [MIT License](LICENSE). Character files in `characters/` are not covered by MIT; see each folder (Dafeiyu, maid and chibi child versions, Claude, short skirt version, and GPT dragon girl: CC BY-NC-SA 4.0). The demo clips in `site/clips.json` and the model weights are derived from the three datasets below; when using them, follow those datasets' own terms as well.

## Data credits

- The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217.
- The 100STYLE Dataset - Ian Mason. Mason, Starke, Komura (2022), doi:10.1145/3522618, CC BY 4.0.
- ACCAD Motion Capture Library - Advanced Computing Center for the Arts and Design, The Ohio State University, CC BY 3.0.

Characters on the website: 大肥鱼, maid and chibi child versions (original design 「溟月」 © 上善无形, maid design © ZipZipPipe, CC BY-NC-SA 4.0; the 3D version under the same license), Claude, short skirt version, and GPT dragon girl (original character art by an unknown author, CC BY-NC-SA 4.0; the 3D version under the same license) and VRM1_Constraint_Twist_Sample (© 2022 pixiv Inc., VRM Public License 1.0).
