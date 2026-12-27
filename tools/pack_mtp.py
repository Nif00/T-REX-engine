"""Pack the model's MTP drafter for t-rex-engine's --draft option.

    python pack_mtp.py <fork_dir> <exl3_model_with_mtp> <out.trexmtp>

The drafter's weights are taken from an EXL3 quant of the model (the T-REX release does not carry
them), decoded with the ExLlamaV3 fork and stored as int8 with one scale per output row. A drafter
only proposes tokens that the main model then checks, so this rounding cannot change any output.
Run it with the fork's Python.

File: "TRXMTP01", uint64 header length, JSON header, then the data at the next multiple of 4096.
Header: {"tensors": {name: {"type", "shape", "offset"}}, ...}; offsets count from the data start.
"""
import json
import struct
import sys

fork, source, target = sys.argv[1:4]
sys.path.insert(0, fork)

import numpy as np
import torch
from safetensors import safe_open
from exllamav3 import Config
from exllamav3.modules import Linear

device = torch.device("cuda")
config = Config.from_directory(source)
index = json.load(open(f"{source}/model.safetensors.index.json"))["weight_map"]


def raw(key):
    with safe_open(f"{source}/{index[key]}", framework="pt") as f:
        return f.get_tensor(key)


@torch.inference_mode()
def matrix(key, n_in, n_out):
    """The [out, in] float32 weights of a layer, quantized or not."""
    if key + ".weight" in index:
        w = raw(key + ".weight").float().to(device)
        assert tuple(w.shape) == (n_out, n_in), (key, tuple(w.shape))
        return w
    layer = Linear(config=config, key=key, in_features=n_in, out_features=n_out,
                   qbits_key="mtp_bits", out_dtype=torch.float)
    layer.load(device)
    eye = torch.eye(n_in, dtype=torch.half, device=device)
    w = layer.forward(eye, {}).float().T.contiguous()
    layer.unload()
    return w


tensors, blobs, offset = {}, [], 0


def add(name, kind, shape, data):
    global offset
    tensors[name] = {"type": kind, "shape": list(shape), "offset": offset}
    pad = -len(data) % 64
    blobs.append(data + b"\0" * pad)
    offset += len(data) + pad


def int8_rows(w):
    scale = (w.abs().amax(-1, keepdim=True) / 127).clamp_min(1e-12)
    q = (w / scale).round().clamp(-127, 127).to(torch.int8)
    return q.cpu().numpy(), scale[..., 0].cpu().numpy().astype(np.float32)


def add_int8(name, w):
    q, scale = int8_rows(w)
    add(name, "i8", q.shape, q.tobytes())
    add(name + ".scale", "f32", scale.shape, scale.tobytes())


def add_bf16(name, key):
    w = raw(key).to(torch.bfloat16)
    add(name, "bf16", w.shape, w.view(torch.int16).numpy().tobytes())


layer = "mtp.layers.0"
ffn = layer + ".ffn"
mixer = layer + ".mixer"
for name, key in [("norm_hidden", "mtp.pre_fc_norm_hidden.weight"), ("norm_embed", "mtp.pre_fc_norm_embedding.weight"),
                  ("attn_norm", layer + ".attention_norm.weight"), ("ffn_norm", layer + ".ffn_norm.weight"),
                  ("moe_norm", ffn + ".shortcut_moe_pre_norm.weight"), ("latent_norm", ffn + ".routed_expert_norm.weight"),
                  ("final_norm", "mtp.norm.weight"), ("idx_q_norm_w", mixer + ".indexer_q_input_norm.weight"),
                  ("idx_q_norm_b", mixer + ".indexer_q_input_norm.bias"), ("idx_k_norm_w", mixer + ".indexer_k_norm.weight"),
                  ("idx_k_norm_b", mixer + ".indexer_k_norm.bias"), ("idx_wk", mixer + ".indexer_wk.weight"),
                  ("idx_weights", mixer + ".indexer_weights_proj.weight"), ("gate", ffn + ".gate.weight")]:
    add_bf16(name, key)
biases = raw(ffn + ".router_biases").float().numpy()
add("router_biases", "f32", biases.shape, biases.tobytes())

for name, key, n_in, n_out in [("fc", "mtp.fc", 6144, 3072), ("q", mixer + ".q_proj", 3072, 4096),
                               ("k", mixer + ".k_proj", 3072, 256), ("v", mixer + ".v_proj", 3072, 256),
                               ("o", mixer + ".o_proj", 4096, 3072), ("idx_wq", mixer + ".indexer_wq_b", 3072, 512),
                               ("shared_w1", ffn + ".shared_w1", 3072, 4096), ("shared_w2", ffn + ".shared_w2", 4096, 3072),
                               ("down", ffn + ".routed_expert_down_proj", 3072, 768),
                               ("up", ffn + ".routed_expert_up_proj", 768, 3072)]:
    add_int8(name, matrix(key, n_in, n_out))
    print("packed", name, flush=True)

# One block per expert (w1, its scales, w2, its scales), so the engine can fetch one expert at a time.
experts = []
for e in range(512):
    w1 = int8_rows(matrix(f"{ffn}.experts.{e}.w1", 768, 4096))
    w2 = int8_rows(matrix(f"{ffn}.experts.{e}.w2", 4096, 768))
    data = w1[0].tobytes() + w2[0].tobytes() + w1[1].tobytes() + w2[1].tobytes()
    experts.append(data)
    if e % 64 == 63:
        print("packed experts", e + 1, flush=True)
add("experts", "expert", [512, len(experts[0])], b"".join(experts))

header = json.dumps({"format": "t-rex-mtp", "depth": 3, "experts": 512, "latent": 768, "hidden": 4096,
                     "expert_bytes": len(experts[0]), "tensors": tensors}).encode()
with open(target, "wb") as out:
    out.write(b"TRXMTP01" + struct.pack("<Q", len(header)) + header)
    out.write(b"\0" * (-(16 + len(header)) % 4096))
    for blob in blobs:
        out.write(blob)
print(f"wrote {target}: {(16 + len(header) + offset) / 1e9:.2f} GB")
