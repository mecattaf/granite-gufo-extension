#!/usr/bin/env python3
"""Capture the first suspect Granite RMSNorm on actual teacher residuals."""
from pathlib import Path
import sys
import numpy as np
import torch
from safetensors import safe_open
from transformers.models.granite_docling.modeling_granite_docling import GraniteDoclingTextRMSNorm

trace, root = map(Path, sys.argv[1:])
case = root / "rms-real-block2-9-2048"
case.mkdir(parents=True, exist_ok=True)
bits = np.fromfile(trace / "expected-text.block.1.bin", dtype=np.uint16).copy()
x = torch.from_numpy(bits).view(torch.bfloat16).reshape(1, -1, 2048).cuda()
with safe_open("/var/lib/local-models/granite-docling-v2-2b-bf16/model.safetensors", framework="pt", device="cpu") as file:
    weight = file.get_tensor("model.text_model.layers.2.input_layernorm.weight").cuda()
norm = GraniteDoclingTextRMSNorm(2048, eps=1e-5).to("cuda", dtype=torch.bfloat16)
with torch.inference_mode():
    norm.weight.copy_(weight)
    result = norm(x)
    for name, value in (("input", x), ("weight", weight), ("expected", result)):
        value.detach().contiguous().view(torch.uint16).cpu().numpy().tofile(case / f"{name}.bin")
(root / "cases.txt").write_text(f"{case.name} rms {x.shape[1]} 2048 1e-5\n")
print("saved", case, flush=True)
