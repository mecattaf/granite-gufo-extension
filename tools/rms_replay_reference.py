#!/usr/bin/env python3
"""Independent pinned RMS fixtures on actual Docling/Vision residual values."""
import argparse
import json
from pathlib import Path
import numpy as np
import torch
import transformers
from safetensors import safe_open
from transformers import AutoModelForImageTextToText
from transformers.models.granite_docling.modeling_granite_docling import GraniteDoclingTextRMSNorm

p = argparse.ArgumentParser()
p.add_argument("trace", type=Path)
p.add_argument("output", type=Path)
args = p.parse_args()
if torch.__version__.split("+")[0] != "2.13.0" or transformers.__version__ != "5.23.0":
    raise RuntimeError("reference is not the pinned teacher")
if args.output.exists():
    raise RuntimeError("refusing existing reference directory")
args.output.mkdir(parents=True)
records = []

def dump(path, values):
    values.detach().contiguous().view(torch.uint16).cpu().numpy().tofile(path)

def cases(label, values, norm):
    width = values.shape[-1]
    dump(args.output / f"{label}-real-input.bin", values)
    dump(args.output / f"{label}-real-weight.bin", norm.weight)
    single_expected = torch.cat([norm(values[:, i:i+1]) for i in range(values.shape[1])], dim=1)
    for rows in (1, 2, 3, 4, 9, 17, 1819, 3368):
        x = values.repeat(1, (rows + values.shape[1] - 1) // values.shape[1], 1)[:, :rows].contiguous()
        for single in (False, True):
            name = f"{label}-{rows}-{width}-{'single' if single else 'full'}"
            case = args.output / name
            case.mkdir()
            expected = single_expected.repeat(1, (rows + values.shape[1] - 1) // values.shape[1], 1)[:, :rows].contiguous() if single else norm(x)
            for key, tensor in (("input", x), ("weight", norm.weight), ("expected", expected)):
                dump(case / f"{key}.bin", tensor)
            records.append(f"{name} {'rms_single' if single else 'rms'} {rows} {width} {norm.variance_epsilon}\n")

with torch.inference_mode():
    x = torch.from_numpy(np.fromfile(args.trace / "expected-text.block.12.bin", dtype=np.uint16).copy()).view(torch.bfloat16).reshape(1, 9, 2048).cuda()
    norm = GraniteDoclingTextRMSNorm(2048, eps=1e-5).to("cuda", dtype=torch.bfloat16)
    with safe_open("/var/lib/local-models/granite-docling-v2-2b-bf16/model.safetensors", framework="pt", device="cpu") as f:
        norm.weight.copy_(f.get_tensor("model.text_model.layers.13.input_layernorm.weight"))
    cases("docling-block13", x, norm)
    model = AutoModelForImageTextToText.from_pretrained("/var/lib/local-models/granite-vision-5.0-4b-bf16", dtype=torch.bfloat16, attn_implementation="sdpa", local_files_only=True).cuda().eval()
    norm = model.model.language_model.layers[13].input_layernorm
    captured = []
    hook = norm.register_forward_pre_hook(lambda module, inputs: captured.append(inputs[0].detach().clone()))
    model(input_ids=torch.arange(1, 10, device="cuda").unsqueeze(0), use_cache=False)
    hook.remove()
    cases("vision-block13", captured[0], norm)
torch.cuda.synchronize()
(args.output / "cases.txt").write_text("".join(records))
(args.output / "versions.json").write_text(json.dumps({"torch": torch.__version__, "transformers": transformers.__version__, "hip": torch.version.hip, "docling_trace": str(args.trace), "vision_capture": "layer13 input RMS; actual IDs1..9, batch1, original40-layer model"}, indent=2)+"\n")
print("saved", len(records), "real-input replay cases", flush=True)
