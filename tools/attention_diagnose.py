#!/usr/bin/env python3
"""Identify the pinned teacher's attention arithmetic, without changing goldens."""
import json
from pathlib import Path
import sys
import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel

root = Path(sys.argv[1])
print("BLAS", torch.backends.cuda.preferred_blas_library(), "reduced_bf16", torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction, flush=True)
for specification in (root / "cases.txt").read_text().splitlines():
    name, op, *args = specification.split()
    if op != "attention":
        continue
    rows, keys, heads, key_heads, dim = map(int, args[:5])
    scale, causal, start = float(args[5]), bool(int(args[6])), int(args[7])
    def load(filename, shape):
        bits = np.fromfile(root / name / filename, dtype=np.uint16).copy()
        return torch.from_numpy(bits).view(torch.bfloat16).reshape(shape).cuda()
    q = load("input.bin", (rows, heads, dim)).transpose(0, 1)[None]
    k = load("key.bin", (keys, key_heads, dim)).repeat_interleave(heads // key_heads, dim=1).transpose(0, 1)[None]
    v = load("value.bin", (keys, key_heads, dim)).repeat_interleave(heads // key_heads, dim=1).transpose(0, 1)[None]
    golden = load("expected.bin", (rows, heads, dim)).transpose(0, 1)[None]
    native = load("actual.bin", (rows, heads, dim)).transpose(0, 1)[None]
    mask = torch.arange(keys, device="cuda")[None, :] <= (start + torch.arange(rows, device="cuda")[:, None]) if causal else None
    with torch.inference_mode():
        variants = {}
        with sdpa_kernel(SDPBackend.MATH):
            variants["forced_math"] = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=scale)
        scores = q.float() @ k.float().transpose(-1, -2) * scale
        if mask is not None:
            scores = scores.masked_fill(~mask, -torch.inf)
        p = scores.softmax(-1)
        variants["manual_float"] = (p @ v.float()).bfloat16()
        variants["rounded_probability"] = (p.bfloat16() @ v).bfloat16()
        for variant, result in variants.items():
            report = {"case": name, "variant": variant,
                      "vs_default_different": int((golden != result).sum()),
                      "vs_native_different": int((native != result).sum()),
                      "vs_default_maxabs": float((golden.float()-result.float()).abs().max()),
                      "vs_native_maxabs": float((native.float()-result.float()).abs().max())}
            print(json.dumps(report), flush=True)
        if name == "attention-1-17-128":
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA]) as prof:
                F.scaled_dot_product_attention(q,k,v,attn_mask=mask,scale=scale)
                torch.cuda.synchronize()
            print(prof.key_averages().table(sort_by="self_device_time_total", row_limit=12), flush=True)
