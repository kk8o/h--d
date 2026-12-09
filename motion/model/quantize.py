"""训练后 8 位量化：权重矩阵按行（每个输出通道一个比例）量化成 int8 再还原，存成普通检查点，方便用同一套评测比较。
偏置保持 float32（很小）。用法: python model/quantize.py runs/z_h256 [--bits 8]  → runs/z_h256_q8/model.pt
"""
import argparse, os, torch

ap = argparse.ArgumentParser()
ap.add_argument("run"); ap.add_argument("--bits", type=int, default=8)
a = ap.parse_args()
ck = torch.load(os.path.join(a.run, "model.pt"), map_location="cpu", weights_only=False)
q = 2 ** (a.bits - 1) - 1
nbytes = 0
for k, w in ck["state"].items():
    if w.dim() == 2:
        s = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-12) / q
        ck["state"][k] = torch.round(w / s).clamp(-q, q) * s
        nbytes += w.numel() * a.bits / 8 + w.shape[0] * 4
    else:
        nbytes += w.numel() * 4
out = f"{a.run.rstrip('/')}_q{a.bits}"
os.makedirs(out, exist_ok=True)
torch.save(ck, os.path.join(out, "model.pt"))
print(f"{out}: {nbytes / 1e6:.2f} MB")
