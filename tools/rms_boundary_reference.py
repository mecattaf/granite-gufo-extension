#!/usr/bin/env python3
"""Replay the actual p5 RMS boundary row and expose its FP32 primitives."""
import json
import math
from pathlib import Path
import sys
import numpy as np
import torch
import transformers
from safetensors import safe_open

trace, root = map(Path, sys.argv[1:])
if root.exists(): raise RuntimeError("refusing existing boundary fixture")
root.mkdir(parents=True)
if torch.__version__.split("+")[0] != "2.13.0" or transformers.__version__ != "5.23.0": raise RuntimeError("wrong oracle")
row = 1181
bits = np.fromfile(trace / "expected-step0-text.block.1.mid.bin", dtype=np.uint16).reshape(-1,2048)[row].copy()
x = torch.from_numpy(bits).view(torch.bfloat16).reshape(1,1,2048).repeat(1,17,1).cuda()
with safe_open("/var/lib/local-models/granite-docling-v2-2b-bf16/model.safetensors",framework="pt",device="cpu") as f:
    weight = f.get_tensor("model.text_model.layers.1.post_attention_layernorm.weight").cuda()
with torch.inference_mode():
    variance = x.float().pow(2).mean(-1,keepdim=True)
    stabilized = variance + 1e-5
    inverse = torch.rsqrt(stabilized)
    expected = weight * (x.float()*inverse).to(torch.bfloat16)
    for name,value in (("variance",variance),("stabilized",stabilized),("inverse",inverse)):
        value.cpu().numpy().tofile(root/f"{name}.f32")
    case=root/"rms-p5-boundary-17-2048";case.mkdir()
    for name,value in (("input",x),("weight",weight),("expected",expected)):
        value.contiguous().view(torch.uint16).cpu().numpy().tofile(case/f"{name}.bin")
    captured=np.fromfile(trace/"expected-step0-text.block.1.norm2.bin",dtype=np.uint16).reshape(-1,2048)[row]
    agrees=np.array_equal(expected[0,0].view(torch.uint16).cpu().numpy(),captured)
    if not agrees: raise RuntimeError("independent replay does not equal original captured teacher row")
(root/"cases.txt").write_text(f"{case.name} rms 17 2048 1e-5\n")
# Independently emulate the documented vector4+warp32 MeanOps tree on CPU.
values=(bits.astype(np.uint32)<<16).view(np.float32)
partial=np.zeros((32,4),dtype=np.float32)
for i in range(16):
    chunk=values[i*128:(i+1)*128].reshape(32,4)
    partial=np.float32(partial+np.float32(chunk*chunk))
sums=partial[:,0].copy()
for i in range(1,4): sums=np.float32(sums+partial[:,i])
for offset in (1,2,4,8,16):
    old=sums.copy();sums[:32-offset]=np.float32(old[:32-offset]+old[offset:])
cpu_variance=np.float32(sums[0]*np.float32(1/2048))
gpu_variance=np.fromfile(root/"variance.f32",dtype=np.float32)[0]
report={"torch":torch.__version__,"transformers":transformers.__version__,"input_row":row,"captured_oracle_agrees":agrees,"cpu_tree_variance_hex":hex(int(cpu_variance.view(np.uint32))),"torch_variance_hex":hex(int(gpu_variance.view(np.uint32))),"tree_variance_equal":bool(cpu_variance==gpu_variance)}
(root/"provenance.json").write_text(json.dumps(report,indent=2)+"\n")
print(json.dumps(report),flush=True)
