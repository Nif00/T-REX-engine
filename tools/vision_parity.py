"""Check t-rex-engine's image embeddings against a float32 run of the same (quantized) weights.

    python vision_parity.py <t-rex-engine.exe> <model.trex> <fork_dir> <image> [<image> ...]

The ExLlamaV3 fork is used to decode the weights. Each image is first resized (by this script) to
a multiple of 28 pixels with the longest side at most 560, so both sides see the same pixels. Run
it with the fork's Python; the engine must not be serving at the same time (both need the GPU).

The encoder is very sensitive for some images: changing the float32 input by 0.1% can move single
tokens a lot, so the pass mark is on the mean similarity over tokens, not the worst one.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

exe, model_path, fork = sys.argv[1], sys.argv[2], sys.argv[3]
sys.path.insert(0, fork)

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from exllamav3 import Config, Model

work = Path(tempfile.mkdtemp(prefix="vision_parity_"))
inputs = []
for i, source in enumerate(sys.argv[4:]):
    image = Image.open(source).convert("RGB")
    scale = min(1.0, 560 / max(image.size))
    size = tuple(max(1, round(d * scale / 28)) * 28 for d in image.size)
    path = work / f"input{i}.png"
    image.resize(size, Image.Resampling.BICUBIC).save(path)
    inputs.append((Path(source).name, path))

outputs = [work / (path.stem + ".bin") for _, path in inputs]
command = [exe, "-m", model_path]
for (_, path), out in zip(inputs, outputs):
    command += ["--embed-image", str(path), str(out)]
run = subprocess.run(command, capture_output=True, text=True, encoding="utf-8", errors="replace")
if run.returncode:
    print(run.stdout[-2000:], run.stderr[-2000:])
    sys.exit(1)
print(*[line for line in run.stdout.splitlines() if line.startswith("[vision]")], sep="\n")
ours = [np.frombuffer(out.read_bytes(), dtype=np.uint16).copy() for out in outputs]

config = Config.from_directory(model_path)
vision = Model.from_config(config, component="vision")
vision.load()
device = torch.device("cuda")
mods = vision.modules
blocks = mods[2:-3]


def dense(linear):
    """The [out, in] matrix a fork Linear layer applies."""
    eye = torch.eye(linear.in_features, dtype=torch.half, device=device)
    return linear.forward(eye, {}).float().T.contiguous()


def rmsnorm(x, weight):
    return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-5) * weight


with torch.inference_mode():
    weights = [[dense(layer) for layer in (b.attn.q_proj, b.attn.k_proj, b.attn.v_proj, b.attn.o_proj,
                                           b.mlp.gates[0], b.mlp.ups[0], b.mlp.downs[0])] for b in blocks]
    merger = dense(mods[-2].merging_layer)
    projector = mods[-1]
    w_in = dense(projector.ups[0] if hasattr(projector, "ups") else projector.up_proj)
    w_out = dense(projector.downs[0] if hasattr(projector, "downs") else projector.down_proj)


@torch.inference_mode()
def reference(path):
    pixels, size = vision.preprocess(Image.open(path))
    width, height = size[0] // 14, size[1] // 14
    n = width * height
    freqs = 1.0 / (10000.0 ** (torch.arange(0, 128, 2).float() / 128))
    rows = torch.arange(height).repeat_interleave(width).float()
    cols = torch.arange(width).repeat(height).float()
    angles = torch.cat([torch.outer(rows, freqs[::2]), torch.outer(cols, freqs[1::2])], dim=-1).to(device)
    cos, sin = angles.cos().repeat_interleave(2, -1), angles.sin().repeat_interleave(2, -1)

    def rope(t):
        t = t.view(n, 16, 128)
        rotated = torch.stack((-t[..., 1::2], t[..., ::2]), -1).flatten(-2)
        return t * cos[:, None] + rotated * sin[:, None]

    x = F.conv2d(pixels.float().to(device), mods[0].weight.float(), stride=14).flatten(2).transpose(1, 2)[0]
    x = rmsnorm(x, mods[1].weight.float())
    for block, (q_w, k_w, v_w, o_w, gate_w, up_w, down_w) in zip(blocks, weights):
        h = rmsnorm(x, block.attn_norm.weight.float())
        q, k, v = rope(h @ q_w.T), rope(h @ k_w.T), (h @ v_w.T).view(n, 16, 128)
        o = F.scaled_dot_product_attention(q.transpose(0, 1), k.transpose(0, 1), v.transpose(0, 1))
        x = x + o.transpose(0, 1).reshape(n, 2048) @ o_w.T
        h = rmsnorm(x, block.mlp_norm.weight.float())
        x = x + (F.silu(h @ gate_w.T) * (h @ up_w.T)) @ down_w.T
    h = rmsnorm(x, mods[-3].weight.float())
    merged = F.unfold(h.view(height, width, 2048).permute(2, 0, 1)[None], 2, stride=2)[0].T
    return (F.gelu(merged @ merger.T @ w_in.T) @ w_out.T).cpu()


worst = 1.0
for (name, path), raw in zip(inputs, ours):
    truth = reference(path)
    engine = torch.from_numpy(raw.view(np.int16)).view(torch.bfloat16).float().view(-1, truth.shape[-1])
    if engine.shape != truth.shape:
        print(f"{name}: shape {tuple(engine.shape)} != {tuple(truth.shape)}")
        worst = 0.0
        continue
    cosine = F.cosine_similarity(engine, truth, dim=-1)
    error = ((engine - truth).norm() / truth.norm()).item()
    worst = min(worst, cosine.mean().item())
    print(f"{name}: {truth.shape[0]} tokens, cosine mean {cosine.mean():.5f} min {cosine.min():.5f}, "
          f"relative error {error:.4f}")

print("PASS" if worst > 0.98 else "FAIL", f"(lowest mean cosine {worst:.5f})")
sys.exit(0 if worst > 0.98 else 1)
