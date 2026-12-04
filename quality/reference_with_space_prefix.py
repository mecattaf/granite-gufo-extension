#!/usr/bin/env python3
"""Capture an independent pinned Transformers batch-1 reference (local files).

GPU use is explicit: --device cuda. The default CPU path is for tiny tests,
not an instruction to run a full model on the NAS. This script never imports
the native extension and never downloads models. MTP failure is fatal; it is
never replaced silently by ordinary autoregressive decoding.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import re
import sys
import time
from pathlib import Path


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--revision", required=True, help="expected immutable IBM source revision; recorded with metadata hashes")
    parser.add_argument("--image", type=Path, action="append", default=[])
    parser.add_argument("--prompt", default="<doclang>")
    parser.add_argument("--messages", type=Path, help="JSON HF messages; image parts correspond in order to --image")
    parser.add_argument("--prefix-reference", type=Path, required=True, help="original immutable p3 reference; explicit token260 insertion control only")
    parser.add_argument("--out", type=Path, required=True, help="new, absent capture directory")
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
    parser.add_argument("--attention", choices=("sdpa", "eager"), default="sdpa")
    parser.add_argument("--max-new-tokens", type=int, default=16384)
    parser.add_argument("--mtp", action="store_true", help="pass use_mtp=True; fail if unsupported")
    parser.add_argument("--stages", action="store_true", help="capture prefill tensors and selected intermediate modules before generation")
    parser.add_argument("--capture-regex", action="append", default=[], help="module names matched for --stages (first call only)")
    args = parser.parse_args()
    if args.out.exists():
        raise SystemExit(f"Refusing existing output directory: {args.out}")
    if not re.fullmatch(r"[0-9a-f]{40}", args.revision):
        raise SystemExit("--revision must be an immutable 40-character source revision")
    import os
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    import numpy as np
    import torch
    import transformers
    import tokenizers
    from PIL import Image, __version__ as pillow_version
    from transformers import AutoModelForImageTextToText, AutoProcessor
    if transformers.__version__ != "5.23.0" or tokenizers.__version__ != "0.23.1":
        raise SystemExit(f"Requires Transformers 5.23.0 + tokenizers 0.23.1; got {transformers.__version__}, {tokenizers.__version__}")
    if args.device == "cuda" and not torch.cuda.is_available():
        raise SystemExit("Requested GPU reference but torch sees no GPU")
    root = args.model_dir.resolve()
    images = [Image.open(path).convert("RGB") for path in args.image]
    messages = json.loads(args.messages.read_text()) if args.messages else [{"role": "user", "content": [*({"type": "image"} for _ in images), {"type": "text", "text": args.prompt}]}]
    if not isinstance(messages, list):
        raise SystemExit("--messages must contain one conversation, not a batch")
    processor = AutoProcessor.from_pretrained(root, local_files_only=True)
    processor.tokenizer.padding_side = "left"
    rendered = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    kwargs = {"text": [rendered], "return_tensors": "pt", "padding": True}
    if images:
        kwargs["images"] = [images]
    inputs = processor(**kwargs)
    if inputs["input_ids"].shape[0] != 1:
        raise SystemExit("Reference requires batch size exactly one")
    original_reference = json.loads(args.prefix_reference.read_text())
    if original_reference["model_revision"] != args.revision or original_reference["finish"] != "eos":
        raise SystemExit("source teacher is not the pinned complete reference")
    original_ids = original_reference["input_ids"]
    if inputs["input_ids"][0].tolist() != original_ids or rendered != original_reference["rendered_chat"]:
        raise SystemExit("current unmodified preprocessing differs from the original teacher")
    image_id = processor.tokenizer.convert_tokens_to_ids("<image>")
    image_at = original_ids.index(image_id)
    prefix_ids = processor.tokenizer.encode("        ", add_special_tokens=False)
    if prefix_ids != [260]:
        raise SystemExit("eight-space token is not260 in this tokenizer")
    inputs["input_ids"] = torch.cat((inputs["input_ids"][:, :image_at], torch.tensor([[260]], dtype=inputs["input_ids"].dtype), inputs["input_ids"][:, image_at:]), dim=1)
    inputs["attention_mask"] = torch.cat((inputs["attention_mask"][:, :image_at], torch.ones((1, 1), dtype=inputs["attention_mask"].dtype), inputs["attention_mask"][:, image_at:]), dim=1)
    expected_ids = original_ids[:image_at] + [260] + original_ids[image_at:]
    if inputs["input_ids"][0].tolist() != expected_ids:
        raise SystemExit("explicit input token insertion failed")
    rendered = rendered.replace("<image>", "        <image>", 1)
    args.out.mkdir(parents=True)
    metadata = {"schema": 1, "status": "capturing", "model_revision": args.revision, "model_dir": str(root),
                "messages": messages, "rendered_chat": rendered, "image_inputs": [{"path": str(p), "sha256": digest(p), "size": list(i.size)} for p, i in zip(args.image, images)],
                "versions": {"python": platform.python_version(), "transformers": transformers.__version__, "tokenizers": tokenizers.__version__, "torch": torch.__version__, "hip": torch.version.hip, "pillow": pillow_version, "numpy": np.__version__},
                "settings": {"batch": 1, "dtype": args.dtype, "device": args.device, "attention": args.attention, "greedy": True, "use_mtp": args.mtp, "max_new_tokens": args.max_new_tokens},
                "files": {}, "tensors": {}, "stages": {}}
    metadata["settings"]["prompt_control"] = "Exactly token260 (eight spaces) inserted before the first image placeholder; attention mask extended by one; all pixel tensors and every other input token unchanged"
    metadata["source_reference"] = {"path": str(args.prefix_reference), "sha256": digest(args.prefix_reference), "input_tokens": len(original_ids), "inserted_at": image_at, "inserted_ids": [260]}
    metadata["control_generator"] = {"original_generator": str(Path(__file__)), "sha256": digest(Path(__file__))}
    for name in ("config.json", "generation_config.json", "processor_config.json", "preprocessor_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja", "model.safetensors.index.json"):
        path = root / name
        if path.exists():
            metadata["files"][name] = {"bytes": path.stat().st_size, "sha256": digest(path)}
    def save_tensor(name, value, destination):
        if isinstance(value, torch.Tensor):
            cpu = value.detach().cpu().contiguous()
            array = cpu.float().numpy() if cpu.dtype == torch.bfloat16 else cpu.numpy()
            filename = re.sub(r"[^a-zA-Z0-9._-]", "_", name) + ".npy"
            np.save(args.out / filename, array, allow_pickle=False)
            destination[name] = {"file": filename, "shape": list(cpu.shape), "dtype": str(cpu.dtype), "stored_dtype": str(array.dtype), "sha256": digest(args.out / filename)}
        elif isinstance(value, (tuple, list)):
            for index, item in enumerate(value):
                save_tensor(f"{name}.{index}", item, destination)
        elif isinstance(value, dict):
            for key, item in value.items():
                save_tensor(f"{name}.{key}", item, destination)
    for key, value in inputs.items():
        save_tensor(f"preprocess.{key}", value, metadata["tensors"])
    metadata["preprocess_metadata"] = {key: value for key, value in inputs.items() if not isinstance(value, torch.Tensor)}
    # Some processor metadata nests tensors; keep it in tensor files and JSON
    # convert the remaining lightweight structure rather than losing it.
    def serializable(value):
        if isinstance(value, torch.Tensor): return value.detach().cpu().tolist()
        if isinstance(value, np.ndarray): return value.tolist()
        if isinstance(value, dict): return {str(k): serializable(v) for k, v in value.items()}
        if isinstance(value, (tuple, list)): return [serializable(v) for v in value]
        return value
    metadata["preprocess_metadata"] = serializable(metadata["preprocess_metadata"])
    metadata["input_ids"] = inputs["input_ids"][0].tolist()
    metadata["attention_mask"] = inputs["attention_mask"][0].tolist()
    image_id = getattr(processor, "image_token_id", None)
    if image_id is None:
        image_id = processor.tokenizer.convert_tokens_to_ids("<image>")
    metadata["image_token_id"] = image_id
    metadata["image_token_count"] = sum(token == image_id for token in metadata["input_ids"])
    if metadata["versions"] != original_reference["versions"]:
        raise SystemExit("reference package versions differ from original teacher")
    for key, original_tensor in original_reference["tensors"].items():
        if key not in ("preprocess.input_ids", "preprocess.attention_mask") and metadata["tensors"][key]["sha256"] != original_tensor["sha256"]:
            raise SystemExit("non-token preprocessing tensor differs: " + key)
    def write():
        (args.out / "reference.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n")
    write()
    torch.manual_seed(0)
    dtype = getattr(torch, args.dtype)
    model = AutoModelForImageTextToText.from_pretrained(root, local_files_only=True, dtype=dtype, attn_implementation=args.attention).to(args.device).eval()
    inputs = inputs.to(args.device, dtype=dtype)
    hooks = []
    seen = set()
    if args.stages:
        patterns = [re.compile(p) for p in (args.capture_regex or [
            r"^model\.vision_model\.embeddings$", r"^model\.vision_model\.connector$",
            r"^model\.text_model\.(embed_tokens|norm)$", r"^model\.text_model\.layers\.(0|23)$",
            r"^(model\.)?vision_tower\.vision_model\.embeddings$", r"^(model\.)?multi_modal_projector$",
            r"^(model\.)?language_model\.(model\.)?(embed_tokens|norm)$", r"(^|\.)lm_head$",
        ])]
        def capture(name):
            def hook(module, inputs, output):
                if name not in seen:
                    seen.add(name)
                    save_tensor("stage." + name, output, metadata["stages"])
            return hook
        for name, module in model.named_modules():
            if any(pattern.search(name) for pattern in patterns):
                hooks.append(module.register_forward_hook(capture(name)))
        if not hooks:
            raise SystemExit("--stages patterns matched no model modules")
    try:
        with torch.inference_mode():
            if args.stages:
                capture_start = time.perf_counter()
                prefill = model(**inputs, return_dict=True, use_cache=False)
                save_tensor("prefill.last_logits", prefill.logits[:, -1:, :], metadata["stages"])
                del prefill
                for hook in hooks:
                    hook.remove()
                hooks.clear()
                if args.device == "cuda": torch.cuda.synchronize()
                metadata["seconds_stage_capture"] = time.perf_counter() - capture_start
            if args.device == "cuda": torch.cuda.synchronize()
            started = time.perf_counter()
            output = model.generate(**inputs, do_sample=False, use_mtp=args.mtp, max_new_tokens=args.max_new_tokens,
                                    return_dict_in_generate=True)
        if args.device == "cuda": torch.cuda.synchronize()
        sequence = output.sequences[0].tolist()
        generated = sequence[len(metadata["input_ids"]):]
        metadata["generated_ids"] = generated  # includes the actual terminating EOS
        metadata["sequence_ids"] = sequence
        metadata["eos_token_id"] = model.generation_config.eos_token_id
        eos = model.generation_config.eos_token_id
        ends = {eos} if isinstance(eos, int) else set(eos or [])
        metadata["finish"] = "eos" if generated and generated[-1] in ends else "length"
        metadata["decoded_with_special_tokens"] = processor.tokenizer.decode(generated, skip_special_tokens=False, clean_up_tokenization_spaces=False)
        # The HTTP API omits only its terminating EOS. Keep DocLang/task
        # markup and every whitespace byte when creating a serving oracle.
        serving_ids = generated[:-1] if metadata["finish"] == "eos" else generated
        serving_text = processor.tokenizer.decode(serving_ids, skip_special_tokens=False,
                                                   clean_up_tokenization_spaces=False)
        metadata["serving_output_sha256"] = hashlib.sha256(serving_text.encode("utf-8")).hexdigest()
        (args.out / "serving-output.txt").write_text(serving_text)
        metadata["seconds_generate"] = time.perf_counter() - started
        metadata["status"] = "complete"
        (args.out / "output.txt").write_text(metadata["decoded_with_special_tokens"])
        write()
    except Exception as error:
        metadata["status"] = "failed"
        metadata["error"] = f"{type(error).__name__}: {error}"
        write()
        raise
    finally:
        for hook in hooks:
            hook.remove()


if __name__ == "__main__":
    main()
