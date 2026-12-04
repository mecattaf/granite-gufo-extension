#!/usr/bin/env python3
"""Capture actual Docling page prefill and forced-prefix decode, unchanged math."""
import argparse
import json
import struct
from pathlib import Path
import torch
import transformers
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

p = argparse.ArgumentParser()
p.add_argument("model", type=Path)
p.add_argument("reference", type=Path)
p.add_argument("output", type=Path)
p.add_argument("--steps", type=int, default=2)
p.add_argument("--layer", type=int, default=-1)
a = p.parse_args()
if torch.__version__.split("+")[0] != "2.13.0" or transformers.__version__ != "5.23.0":
    raise RuntimeError("reference is not pinned")
if a.output.exists():
    raise RuntimeError("refusing existing trace directory")
a.output.mkdir(parents=True)
original = json.loads(a.reference.read_text())
processor = AutoProcessor.from_pretrained(a.model, local_files_only=True)
images = [Image.open(x["path"]).convert("RGB") for x in original["image_inputs"]]
inputs = processor(text=[original["rendered_chat"]], images=[images], return_tensors="pt", padding=True)
if inputs["input_ids"][0].tolist() != original["input_ids"]:
    raise RuntimeError("original teacher input IDs changed")
inputs["input_ids"][0].to(torch.int32).numpy().tofile(a.output / "tokens.bin")
torch.tensor(original["generated_ids"], dtype=torch.int32).numpy().tofile(a.output / "forced-tokens.bin")
with (a.model / "model.safetensors").open("rb") as f:
    length = struct.unpack("<Q", f.read(8))[0]
    header = json.loads(f.read(length))
records = []
for name, info in header.items():
    if name == "__metadata__": continue
    begin, end = info["data_offsets"]
    records.append(f"{name} {length+8+begin} {end-begin} {len(info['shape'])} " + " ".join(map(str, info["shape"])))
(a.output / "tensors.txt").write_text("\n".join(records)+"\n")
model = AutoModelForImageTextToText.from_pretrained(a.model, local_files_only=True, dtype=torch.bfloat16, attn_implementation="sdpa").cuda().eval()
inputs = inputs.to("cuda", dtype=torch.bfloat16)
state = {"step": 0}

def dump(name, tensor):
    tensor.detach().contiguous().view(torch.uint16).cpu().numpy().tofile(a.output / f"{name}.bin")

def initial(module, args, kwargs):
    if state["step"]: return
    dump("inputs-embeds", kwargs["inputs_embeds"])
    mask = kwargs["visual_pos_masks"]
    for i, features in enumerate(kwargs["deepstack_visual_embeds"]):
        aligned = torch.zeros_like(kwargs["inputs_embeds"])
        aligned[mask] = features
        dump(f"addition-{i}", aligned)

model.model.text_model.register_forward_pre_hook(initial, with_kwargs=True)
original_sdpa = torch.nn.functional.scaled_dot_product_attention
def observed_sdpa(query, key, value, *args, **kwargs):
    if state.get("attention_layer", -1) == a.layer and a.layer >= 0:
        dump(f"expected-step{state['step']}-text.block.{a.layer}.query.rope", query.transpose(1, 2))
        if state["step"] == 0:
            dump(f"expected-step0-text.block.{a.layer}.key.rope", key.transpose(1, 2))
        geometry = {"query_shape": list(query.shape), "query_stride": list(query.stride()), "key_shape": list(key.shape), "key_stride": list(key.stride()), "value_stride": list(value.stride()), "kwargs": {k: v for k,v in kwargs.items() if not isinstance(v, torch.Tensor)}}
        (a.output / f"step{state['step']}-sdpa.json").write_text(json.dumps(geometry, indent=2)+"\n")
    return original_sdpa(query, key, value, *args, **kwargs)
torch.nn.functional.scaled_dot_product_attention = observed_sdpa
for index, layer in enumerate(model.model.text_model.layers):
    layer.self_attn.register_forward_pre_hook(lambda module, args, index=index: state.update(attention_layer=index))
    if index:
        layer.register_forward_pre_hook(lambda module, args, index=index: dump(f"expected-step{state['step']}-text.block.{index-1}", args[0]))
    if index == 23:
        layer.register_forward_hook(lambda module, args, output: dump(f"expected-step{state['step']}-text.block.23", output))
    if index == a.layer:
        modules = {"norm1": layer.input_layernorm, "query": layer.self_attn.q_proj, "key": layer.self_attn.k_proj,
                   "value": layer.self_attn.v_proj, "attention.out": layer.self_attn.o_proj,
                   "norm2": layer.post_attention_layernorm, "gate": layer.mlp.gate_proj,
                   "up": layer.mlp.up_proj, "down": layer.mlp.down_proj}
        for label, module in modules.items():
            module.register_forward_hook(lambda module, args, output, label=label, index=index: dump(f"expected-step{state['step']}-text.block.{index}.{label}", output))
        for label, module in (("attention", layer.self_attn.o_proj), ("mid", layer.post_attention_layernorm), ("activation", layer.mlp.down_proj)):
            module.register_forward_pre_hook(lambda module, args, label=label, index=index: dump(f"expected-step{state['step']}-text.block.{index}.{label}", args[0]))
model.model.text_model.norm.register_forward_hook(lambda module, args, output: dump(f"expected-step{state['step']}-normalized", output))
report = {"versions": {"torch": torch.__version__, "transformers": transformers.__version__}, "source_reference": str(a.reference), "steps": []}
with torch.inference_mode():
    cache = None
    for step in range(a.steps + 1):
        state["step"] = step
        state["attention_layer"] = -1
        if step == 0:
            output = model(**inputs, use_cache=True, logits_to_keep=1)
        else:
            token = torch.tensor([[original["generated_ids"][step-1]]], device="cuda")
            mask = torch.ones((1, len(original["input_ids"])+step), dtype=torch.long, device="cuda")
            output = model(input_ids=token, attention_mask=mask, past_key_values=cache, use_cache=True, logits_to_keep=1)
        cache = output.past_key_values
        output.logits[:, -1].float().cpu().numpy().tofile(a.output / f"expected-step{step}-logits.bin")
        entry = {"step": step, "selected": int(output.logits[0, -1].argmax()), "original_selected": original["generated_ids"][step], "cache": []}
        for i, layer in enumerate(cache.layers):
            entry["cache"].append({"layer": i, "key_shape": list(layer.keys.shape), "key_stride": list(layer.keys.stride()), "value_stride": list(layer.values.stride())})
            dump(f"expected-step{step}-key.{i}", layer.keys.transpose(1, 2))
            dump(f"expected-step{step}-value.{i}", layer.values.transpose(1, 2))
        report["steps"].append(entry)
        print("captured", step, "selected", entry["selected"], "original", entry["original_selected"], flush=True)
torch.cuda.synchronize()
(a.output / "trace.json").write_text(json.dumps(report, indent=2)+"\n")
