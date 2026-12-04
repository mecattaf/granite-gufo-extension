#!/usr/bin/env python3
"""Pinned teacher fixtures on the actual Docling checkpoint, without images."""
import argparse
import json
from pathlib import Path
import struct
import torch
import transformers
from transformers import AutoModelForImageTextToText, AutoProcessor

parser = argparse.ArgumentParser()
parser.add_argument("model", type=Path)
parser.add_argument("directory", type=Path)
args = parser.parse_args()
root = args.directory
root.mkdir(parents=True, exist_ok=True)
versions = {"torch": torch.__version__, "transformers": transformers.__version__, "hip": torch.version.hip}
if not torch.__version__.startswith("2.13.") or transformers.__version__ != "5.23.0":
    raise RuntimeError("reference is not the pinned teacher")
print(json.dumps(versions), flush=True)
(root / "versions.json").write_text(json.dumps(versions, indent=2) + "\n")
with (args.model / "model.safetensors").open("rb") as file:
    length = struct.unpack("<Q", file.read(8))[0]
    header = json.loads(file.read(length))
    records = []
    for name, info in header.items():
        if name == "__metadata__":
            continue
        if info["dtype"] != "BF16":
            raise RuntimeError("unhandled checkpoint tensor dtype")
        begin, end = info["data_offsets"]
        records.append(f"{name} {length + 8 + begin} {end - begin} {len(info['shape'])} " + " ".join(map(str, info["shape"])))
    (root / "tensors.txt").write_text("\n".join(records) + "\n")

processor = AutoProcessor.from_pretrained(args.model, local_files_only=True)
model = AutoModelForImageTextToText.from_pretrained(args.model, dtype=torch.bfloat16,
                                                 attn_implementation="sdpa", local_files_only=True).cuda().eval()
prompt = "<|start_of_role|>user<|end_of_role|><doclang><|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>"
inputs = processor.tokenizer(prompt, add_special_tokens=False, return_tensors="pt").to("cuda")
ids = inputs["input_ids"]
ids[0].to(torch.int32).cpu().numpy().tofile(root / "tokens.bin")
def dump(path, values):
    values.detach().contiguous().view(torch.uint16).cpu().numpy().tofile(path)

with torch.inference_mode():
    for layers in (1, 2, 24):
        model.config.text_config.num_hidden_layers = layers
        unnormalized = []
        hook = model.model.text_model.layers[layers - 1].register_forward_hook(lambda m, i, out: unnormalized.append(out.detach()))
        output = model(input_ids=ids, use_cache=False)
        hook.remove()
        dump(root / f"expected-unnormalized-{layers}.bin", unnormalized[0])
        # The final norm is not part of a decoder block; compute it from the
        # teacher's saved final residual to expose the first divergent stage.
        normalized = model.model.text_model.norm(unnormalized[0])
        dump(root / f"expected-normalized-{layers}.bin", normalized)
        output.logits.float().cpu().numpy().tofile(root / f"expected-logits-{layers}.bin")
        print("saved forward", layers, "top1", int(output.logits[0, -1].argmax()), flush=True)
    model.config.text_config.num_hidden_layers = 24
    output = model.generate(input_ids=ids, max_new_tokens=16, do_sample=False)
    ar = output[0, ids.shape[1]:].tolist()
    (root / "expected-ar.json").write_text(json.dumps(ar) + "\n")
    print("teacher AR", ar, flush=True)
    output = model.generate(input_ids=ids, max_new_tokens=16, do_sample=False, use_mtp=True)
    mtp = output[0, ids.shape[1]:].tolist()
    (root / "expected-mtp.json").write_text(json.dumps(mtp) + "\n")
    print("teacher MTP", mtp, "equal", ar == mtp, flush=True)
torch.cuda.synchronize()
