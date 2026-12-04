#!/usr/bin/env python3
"""Independent pinned Transformers vision-stage oracle, local weights only.

Requires an explicitly acquired GPU lease before --device cuda. The model's
vision submodule is moved to the GPU; the language trunk stays on CPU.
"""
import argparse
import json
from pathlib import Path
import struct
import time

import numpy as np
from PIL import Image
import torch
import transformers


def inventory(root, destination):
    with destination.open("w") as output:
        for filename in sorted(root.glob("*.safetensors")):
            with filename.open("rb") as handle:
                size = struct.unpack("<Q", handle.read(8))[0]
                header = json.loads(handle.read(size))
            for name, tensor in header.items():
                if name == "__metadata__":
                    continue
                begin, end = tensor["data_offsets"]
                shape = ",".join(map(str, tensor["shape"]))
                output.write(f"{name}\t{tensor['dtype']}\t{shape}\t{filename.resolve()}\t{8+size+begin}\t{end-begin}\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=("docling", "vision"), required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", choices=("cpu", "cuda"), required=True)
    parser.add_argument("--attention", default="sdpa", choices=("sdpa", "eager"))
    parser.add_argument("--backend", default="torchvision", choices=("torchvision", "pil"))
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--image", type=Path)
    parser.add_argument("--inventory-only", action="store_true")
    parser.add_argument("--debug-conv", action="store_true")
    parser.add_argument("--final-only", action="store_true")
    args = parser.parse_args()
    if transformers.__version__ != "5.23.0" or torch.__version__.split("+")[0] != "2.13.0":
        raise SystemExit(f"wrong reference versions: torch={torch.__version__}, transformers={transformers.__version__}")
    args.output.mkdir(parents=True, exist_ok=True)
    inventory(args.model_dir,args.output / "tensors.tsv")
    if args.inventory_only:
        return
    if args.image:
        rgb = np.asarray(Image.open(args.image).convert("RGB"))
    else:
        y, x = np.indices((args.height, args.width), dtype=np.uint32)
        rgb = np.stack(((x * 29 + y * 17) & 255, ((x ^ y) * 47 + x // 3) & 255,
                        (x * x + 3 * y * y) & 255), axis=-1).astype(np.uint8)
        rgb[args.height // 2, :] = [255, 0, 255]
    rgb.tofile(args.output / "input.rgb8")
    Image.fromarray(rgb).save(args.output / "input.png")
    processor = transformers.AutoProcessor.from_pretrained(args.model_dir,local_files_only=True,backend=args.backend)
    if processor.image_processor.backend != args.backend:
        raise SystemExit(f"backend request ignored: got {processor.image_processor.backend}")
    batch = processor.image_processor(images=Image.fromarray(rgb),return_tensors="pt")
    batch["pixel_values"].numpy().tofile(args.output / "pixels.f32")
    started = time.monotonic()
    model = transformers.AutoModelForImageTextToText.from_pretrained(
        args.model_dir,local_files_only=True,dtype=torch.bfloat16,attn_implementation=args.attention).eval()
    root = model.model
    tower = root.vision_model if args.model == "docling" else root.vision_tower
    tower.to(args.device)
    actual_tower = getattr(tower,"vision_model",tower)
    if args.model == "vision":
        root.layerwise_projectors.to(args.device)
        root.spatial_projectors.to(args.device)
        root.image_newline.data = root.image_newline.data.to(args.device)
    stages = (args.output / "stages.tsv").open("w")

    def save(label, value):
        if args.final_only and label.startswith("vision."): return
        if isinstance(value, tuple): value = value[0]
        if value.ndim > 2: value = value.flatten(0,-2)
        if value.dtype != torch.bfloat16:
            raise RuntimeError(f"{label}: expected BF16, got {value.dtype}")
        values = value.detach().contiguous().view(torch.uint16).cpu().numpy()
        filename = f"{label}.bf16"
        values.tofile(args.output / filename)
        stages.write(f"{label}\t{value.shape[0]}\t{value.shape[1]}\t{filename}\n")
        stages.flush()

    handles = [actual_tower.embeddings.register_forward_hook(lambda m,i,o: save("vision.embeddings",o))]
    def patch_conv(module, inputs, output):
        value = output.flatten(2).transpose(1,2)
        save("vision.patch_conv",value)
        if args.debug_conv:
            patches = torch.nn.functional.unfold(inputs[0],kernel_size=16,stride=16).transpose(1,2).reshape(-1,768)
            target = value.reshape(-1,1152)
            weight = module.weight.flatten(1)
            fused = torch.nn.functional.linear(patches,weight,module.bias)
            separate = torch.nn.functional.linear(patches,weight) + module.bias
            per_tile = torch.cat([torch.nn.functional.linear(part,weight) + module.bias
                for part in patches.reshape(inputs[0].shape[0],-1,768)],dim=0)
            for name, result in (("linear-fused",fused),("linear-separate",separate),("linear-tile",per_tile)):
                result.contiguous().view(torch.uint16).cpu().numpy().tofile(args.output / f"patch-{name}.bf16")
                print(json.dumps(dict(debug=name,conv_mismatches=int((result!=target).sum()),max_absolute_error=float((result-target).abs().max()))),flush=True)
    handles.append(actual_tower.embeddings.patch_embedding.register_forward_hook(patch_conv))
    selected = (0,8,14,16,20,24,26)
    for index in selected:
        handles.append(actual_tower.encoder.layers[index].register_forward_hook(
            lambda m,i,o,index=index: save(f"vision.block.{index}",o)))
    first = actual_tower.encoder.layers[0]
    for label, module in (("norm1",first.layer_norm1), ("query",first.self_attn.q_proj),
                          ("key",first.self_attn.k_proj), ("value",first.self_attn.v_proj),
                          ("out_proj",first.self_attn.out_proj), ("norm2",first.layer_norm2),
                          ("fc1",first.mlp.fc1), ("fc2",first.mlp.fc2)):
        handles.append(module.register_forward_hook(lambda m,i,o,label=label: save(f"vision.block.0.{label}",o)))
    for label, module in (("attn_raw",first.self_attn.out_proj),
                          ("attn_residual",first.layer_norm2), ("gelu",first.mlp.fc2)):
        handles.append(module.register_forward_pre_hook(lambda m,i,label=label: save(f"vision.block.0.{label}",i[0])))
    if args.model == "docling":
        handles.append(actual_tower.post_layernorm.register_forward_hook(lambda m,i,o: save("vision.post_layernorm",o)))
    values = batch["pixel_values"].to(args.device,dtype=torch.bfloat16)
    with torch.inference_mode():
        if args.model == "docling":
            values = values[0]
            output = tower(values)
            save("image.initial",output.pooler_output)
            for index, value in enumerate(output.deepstack_features):
                save(f"image.after.{index}",value)
        else:
            output = root.get_image_features(values,batch["image_sizes"].to(args.device),output_hidden_states=True)
            for index, value in output.deepstack_features:
                save(f"image.before.{index}",torch.cat(value,dim=0))
    for handle in handles: handle.remove()
    stages.close()
    report = dict(model=args.model,width=int(rgb.shape[1]),height=int(rgb.shape[0]),
                  backend=processor.image_processor.backend,attention=args.attention,
                  torch=torch.__version__,transformers=transformers.__version__,
                  vision_dtype=str(next(tower.parameters()).dtype),elapsed=time.monotonic()-started)
    (args.output / "reference.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report),flush=True)


if __name__ == "__main__": main()
