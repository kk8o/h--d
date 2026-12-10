# h--d

[中文](README.md) · **English**

An open learning project: train a small neural network (GRU, 3.59 million parameters, 3.6 MB after 8-bit quantization) on about two hours of public motion capture data, on one laptop GPU, so that it walks and runs on command, then run it live in the browser in plain JavaScript.

[![Live demo recording: a stick figure walks, turns right, runs, turns left, slows down and stops; the current speed is shown top left](docs/demo.gif)](https://h--d.com/play.html?lang=en)

The recording above is from the [live demo page](https://h--d.com/play.html?lang=en): walk, turn right, break into a run, turn left, slow down, stop, about 10 seconds. There is no pre-recorded animation. Every frame is computed by the neural network in the browser. Click the image to control it yourself. (The speed label in the recording is in Chinese: 走 = walk, 跑 = run, 站 = stand.)

Website: <https://h--d.com/en/> — demo, how it works, the full training log (including failed experiments and wrong guesses), evaluation numbers, data processing, and instructions for having your own AI coding agent rebuild it.

## Layout

| Directory | Contents |
|---|---|
| `motion/data/` | Reads CMU (ASF/AMC) and 100STYLE (BVH), maps both onto one 22-joint skeleton, builds the training set |
| `motion/model/` | Features, training, generation, foot locking, evaluation, 8-bit quantization, export for the browser |
| `motion/viewer/` | Local viewer and the browser runtime `runtime.js` |
| `deploy/pages/` | Page bodies for the website (Chinese; English in `deploy/pages/en/`), plus `reproduce.md` and `llms.txt` written for AI agents |
| `deploy/build_site.py`, `build_data.py` | Assemble page bodies, chart data and the model into `site/` |
| `site/` | The built static website (including the live model and demo clips) |

The repository does not contain the raw datasets, the processed training set or intermediate training outputs. Get the data from the official sources; the steps are in [`deploy/pages/en/reproduce.md`](deploy/pages/en/reproduce.md).

Code comments and the experiment tooling are in Chinese. The Chinese pages are the originals; the English pages are translations.

## Download the model

The trained model is in [Releases](https://github.com/kk8o/h--d/releases/latest):

- `model.c1439843aa.bin` + `model.json`: the 8-bit quantized version for the browser (3.6 MB), the one running on the website; use it with `site/runtime.js`. The same files are in `site/` in the repo.
- `model.pt`: the PyTorch checkpoint (14.4 MB) for generation, evaluation, further training or fine-tuning. Put it at `motion/runs/<name>/model.pt` and the scripts will find it.

The checkpoint is a pickle file, which can run code when loaded. Verify it against the checksums in the release.

## Status

In progress and rough: feet slide when running, it only moves forward, and standing still is held in place by a rule. Most numbers come from a single random seed. The code was written alongside the experiments and has not been tidied into a library.

## Discussion

Questions, reproduction results that differ, and doubts about anything the pages claim are all welcome in [Issues](https://github.com/kk8o/h--d/issues).

## License

Code and website text are under the [MIT License](LICENSE). The demo clips in `site/clips.json` and the model weights are derived from the two datasets below; when using them, follow those datasets' own terms as well.

## Data credits

- The data used in this project was obtained from mocap.cs.cmu.edu. The database was created with funding from NSF EIA-0196217.
- The 100STYLE Dataset - Ian Mason. Mason, Starke, Komura (2022), doi:10.1145/3522618, CC BY 4.0.
