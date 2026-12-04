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
        stage_hooks = []
        if layers == 24:
            for index, layer in enumerate(model.model.text_model.layers):
                stage_hooks.append(layer.register_forward_hook(
                    lambda m, i, out, index=index: dump(root / f"expected-text.block.{index}.bin", out)))
                if index in (2, 13):
                    modules = {"norm1": layer.input_layernorm,
                               "query": layer.self_attn.q_proj, "key": layer.self_attn.k_proj,
                               "value": layer.self_attn.v_proj, "attention.out": layer.self_attn.o_proj,
                               "norm2": layer.post_attention_layernorm,
                               "gate": layer.mlp.gate_proj, "up": layer.mlp.up_proj,
                               "down": layer.mlp.down_proj}
                    for stage, module in modules.items():
                        stage_hooks.append(module.register_forward_hook(
                            lambda m, i, out, stage=stage, index=index: dump(root / f"expected-text.block.{index}.{stage}.bin", out)))
                    for stage, module in (("attention", layer.self_attn.o_proj),
                                          ("mid", layer.post_attention_layernorm),
                                          ("activation", layer.mlp.down_proj)):
                        stage_hooks.append(module.register_forward_pre_hook(
                            lambda m, args, stage=stage, index=index: dump(root / f"expected-text.block.{index}.{stage}.bin", args[0])))
        unnormalized = []
        hook = model.model.text_model.layers[layers - 1].register_forward_hook(lambda m, i, out: unnormalized.append(out.detach()))
        output = model(input_ids=ids, use_cache=False)
        hook.remove()
        for stage_hook in stage_hooks:
            stage_hook.remove()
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
