#!/usr/bin/env python3
"""Prepare private image corpora and time the installed legacy Docling runner.

Run inference on compute with tools/reference_python.py and runtime-test. This
adapter calls the original load_model/generate_batch functions. It starts no
server, downloads no model and never writes an input image or old OCR output.
For Loom HTTP measurements use benchmark_pages.py --endpoint-profile openai.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib
import importlib.util
import inspect
import json
import platform
import shutil
import struct
import subprocess
import sys
import time
from pathlib import Path


def sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def ids_sha256(values: list[int]) -> str:
    return sha256(b"".join(struct.pack("<I", value) for value in values))


def write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def read_cases(path: Path) -> list[dict]:
    cases = json.loads(path.read_text())
    if not isinstance(cases, list) or not cases:
        raise ValueError("a nonempty JSON case array is required")
    seen = set()
    for case in cases:
        if not isinstance(case.get("id"), str) or case["id"] in seen:
            raise ValueError("case IDs must be unique strings")
        if not case["id"] or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_." for c in case["id"]):
            raise ValueError("case IDs must be safe file names")
        seen.add(case["id"])
        image = Path(case["image"])
        case["image"] = image if image.is_absolute() else path.parent / image
        if case.get("reference_json"):
            reference = Path(case["reference_json"])
            case["reference_json"] = str(reference if reference.is_absolute() else path.parent / reference)
    return cases


def task_prompts(path: Path) -> dict[str, str]:
    # Read literal constants from the official Jinja AST. Do not copy prompts
    # by hand or render the surrounding conversation with a second formatter.
    from jinja2 import Environment, nodes

    result = {}
    tree = Environment().parse(path.read_text())
    for node in tree.body:
        if (isinstance(node, nodes.Assign) and isinstance(node.target, nodes.Name)
                and isinstance(node.node, nodes.Const)
                and node.target.name.endswith("_prompt") and isinstance(node.node.value, str)):
            result["<" + node.target.name.removesuffix("_prompt") + ">"] = node.node.value
    if set(result) != {"<chart2csv>", "<chart2summary>", "<chart2code>", "<tables_html>", "<tables_otsl>"}:
        raise ValueError("unexpected Vision task-prompt constants")
    return result


def corpus(args) -> None:
    from PIL import Image

    cases = read_cases(args.definitions)
    prompts = task_prompts(args.vision_template) if args.vision_template else {}
    args.out.mkdir(parents=True, exist_ok=False)
    images = args.out / "images"
    images.mkdir()
    manifest, provenance = [], []
    for case in cases:
        source = case["image"]
        data = source.read_bytes()
        digest = sha256(data)
        if case.get("image_sha256") not in (None, digest):
            raise ValueError(f"input checksum mismatch: {case['id']}")
        prompt = case.get("prompt", "<doclang>")
        if "task" in case:
            prompt = prompts[case["task"]]
        crop = case.get("crop")
        rotation = case.get("rotation_degrees", 0)
        if rotation not in (0, 90, 180, 270):
            raise ValueError("only explicit right-angle rotations are supported")
        target = images / (case["id"] + (".png" if crop or rotation else source.suffix.lower()))
        with Image.open(source) as image:
            source_size = list(image.size)
            if crop:
                if (len(crop) != 4 or any(not isinstance(value, int) for value in crop)
                        or not (0 <= crop[0] < crop[2] <= image.width)
                        or not (0 <= crop[1] < crop[3] <= image.height)):
                    raise ValueError(f"invalid crop: {case['id']}")
                image = image.crop(crop)
            if rotation:
                image = image.rotate(rotation, expand=True)
            if crop or rotation:
                image.convert("RGB").save(target)
            else:
                shutil.copyfile(source, target)
            size = list(image.size)
        row = {"id": case["id"], "image": str(target.relative_to(args.out)),
               "image_sha256": sha256(target.read_bytes()), "prompt": prompt,
               "category": case.get("category", "document")}
        if "task" in case:
            row["task_tag"] = case["task"]
        for key in ("expected_output_sha256", "expected_finish", "reference_json"):
            if key in case:
                row[key] = case[key]
        manifest.append(row)
        provenance.append({"id": case["id"], "source_sha256": digest,
                           "source_size": source_size, "crop": crop,
                           "rotation_degrees_counterclockwise": rotation, "output_size": size,
                           "image_sha256": row["image_sha256"], "prompt_sha256": sha256(prompt.encode())})
    write_json(args.out / "manifest.json", manifest)
    write_json(args.out / "provenance.json", {
        "schema": "granite.private-corpus.v1", "cases": provenance,
        "vision_template_sha256": sha256(args.vision_template.read_bytes()) if args.vision_template else None,
        "note": "Input files are copied or explicitly cropped; originals are untouched. Keep private paper artifacts out of public evidence.",
    })
    print(args.out / "manifest.json")


def legacy_module(path: Path | None):
    if path is None:
        return importlib.import_module("granite_docling")
    spec = importlib.util.spec_from_file_location("granite_docling_benchmark_baseline", path)
    if spec is None or spec.loader is None:
        raise ValueError("cannot load the explicit legacy module")
    module = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    spec.loader.exec_module(module)
    return module


def prompts(args) -> None:
    """Independent HF captures checked by the existing native C++ test."""
    import torch
    from PIL import Image
    from transformers import AutoProcessor

    cases = read_cases(args.manifest)
    args.out.mkdir(parents=True, exist_ok=False)
    processor = AutoProcessor.from_pretrained(args.model_dir, local_files_only=True)
    torch.set_num_threads(4)
    fixture = {"inputs": {name: sha256((args.model_dir / name).read_bytes())
                          for name in ("chat_template.jinja", "tokenizer.json")},
               "encode": [], "chat": []}
    report = {"schema": "granite.vision-task-equivalence.v1", "cases": [],
              "template_sha256": fixture["inputs"]["chat_template.jinja"],
              "processor_config_sha256": sha256((args.model_dir / "processor_config.json").read_bytes())}
    for case in cases:
        captures = []
        with Image.open(case["image"]) as source:
            image = source.convert("RGB")
        for variant, prompt in (("tag", case["task_tag"]), ("canonical", case["prompt"])):
            messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": prompt}]}]
            rendered = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
            inputs = processor(images=image, text=rendered, return_tensors="pt")
            ids = inputs["input_ids"][0].tolist()
            captures.append((rendered, ids))
            fixture["chat"].append({
                "name": case["id"] + "-" + variant,
                "context": {"messages": messages, "add_generation_prompt": True,
                            **processor.tokenizer.special_tokens_map},
                "rendered": rendered,
                "ids": processor.tokenizer.encode(rendered, add_special_tokens=False)})
            expanded = processor.tokenizer.decode(ids, skip_special_tokens=False, clean_up_tokenization_spaces=False)
            fixture["encode"].append({"text": expanded, "special": False, "ids": ids,
                                      "decoded": expanded,
                                      "decoded_skip_special": processor.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)})
        image.close()
        report["cases"].append({
            "id": case["id"], "image_sha256": sha256(case["image"].read_bytes()),
            "rendered_text_equal": captures[0][0] == captures[1][0],
            "input_ids_equal": captures[0][1] == captures[1][1],
            "prompt_tokens": len(captures[0][1]),
            "tag_rendered_sha256": sha256(captures[0][0].encode()),
            "canonical_rendered_sha256": sha256(captures[1][0].encode()),
            "tag_ids_sha256_le_u32": ids_sha256(captures[0][1]),
            "canonical_ids_sha256_le_u32": ids_sha256(captures[1][1])})
    fixture_path = args.out / "native-fixture.json"
    write_json(fixture_path, fixture)
    native = subprocess.run([str(args.native_tokenizer_test), str(args.model_dir), str(fixture_path)],
                            capture_output=True, text=True, check=False)
    report["native_test"] = {"binary_sha256": sha256(args.native_tokenizer_test.read_bytes()),
                             "exit_code": native.returncode, "stdout": native.stdout, "stderr": native.stderr}
    report["all_equal"] = all(row["rendered_text_equal"] and row["input_ids_equal"] for row in report["cases"]) and native.returncode == 0
    write_json(args.out / "comparison.json", report)
    if not report["all_equal"]:
        raise ValueError(f"task prompt equivalence failed; inspect {args.out}")
    print(json.dumps({"cases": len(cases), "all_equal": True, "native": native.stdout.strip()}))


def docling(args) -> None:
    if args.out.exists():
        raise ValueError(f"refusing existing evidence file: {args.out}")
    if args.batch < 1 or args.batch > 32 or args.repetitions < 1 or args.warmup < 0 or args.max_tokens < 1:
        raise ValueError("invalid benchmark dimensions")
    config = json.loads((args.model_dir / "config.json").read_text())
    text = config.get("text_config", {})
    if config.get("model_type") != "granite_docling" or (text.get("hidden_size"), text.get("num_hidden_layers")) != (2048, 24):
        raise ValueError("this benchmark is for the original Docling V2 2B only")
    cases = read_cases(args.manifest)
    if any(case.get("prompt") != "<doclang>" for case in cases):
        raise ValueError("legacy Docling comparison requires the bare <doclang> prompt")
    inputs = []
    for case in cases:
        image_hash = sha256(case["image"].read_bytes())
        if case.get("image_sha256") not in (None, image_hash):
            raise ValueError(f"input checksum mismatch: {case['id']}")
        inputs.append({"id": case["id"], "image_sha256": image_hash,
                       "prompt_sha256": sha256(case["prompt"].encode()),
                       "expected_output_sha256": case.get("expected_output_sha256"),
                       "expected_finish": case.get("expected_finish")})
    import torch
    import transformers
    import tokenizers
    from PIL import Image

    if (transformers.__version__ != "5.23.0" or tokenizers.__version__ != "0.23.1"
            or torch.__version__ != "2.13.0+rocm10.1.0"):
        raise ValueError("use the exact installed legacy Python closure (tools/reference_python.py)")
    if not torch.cuda.is_available():
        raise ValueError("GPU unavailable; this tool never falls back to CPU inference")
    baseline = legacy_module(args.legacy_module)
    source = Path(baseline.__file__)
    groups = [cases[start:start + args.batch] for start in range(0, len(cases), args.batch)]
    if args.pad_final_batch and len(groups[-1]) < args.batch:
        groups[-1] += [cases[index % len(cases)] for index in range(args.batch - len(groups[-1]))]
    report = {
        "schema": "granite.legacy-docling-benchmark.v1", "status": "loading",
        "precision": "BF16", "mtp": False,
        "model": {"directory": str(args.model_dir),
                  "config_sha256": sha256((args.model_dir / "config.json").read_bytes()),
                  "expected_ibm_revision": "1a542535d21bf6cc423f9b0fa96e94641b65217a"},
        "runtime": {"python": sys.executable, "python_version": platform.python_version(),
                    "torch": torch.__version__, "transformers": transformers.__version__,
                    "tokenizers": tokenizers.__version__, "module_path": str(source),
                    "module_sha256": sha256(source.read_bytes()), "module_version": getattr(baseline, "VERSION", None)},
        "settings": {"batch": args.batch, "max_tokens": args.max_tokens, "warmup": args.warmup,
                     "repetitions": args.repetitions, "pad_final_batch": args.pad_final_batch,
                     "prompt": "<doclang>", "attention": "sdpa", "do_sample": False},
        "fingerprint": json.loads(args.fingerprint.read_text()) if args.fingerprint else None,
        "input_manifest_sha256": sha256(args.manifest.read_bytes()),
        "inputs": inputs,
        "batches": [], "summary": None,
        "notes": ["Legacy native timers are retained verbatim; total call time also includes input image decoding and legacy postprocessing.",
                  "Token IDs are copied after native phase timers stop; every true terminating EOS is retained.",
                  "Static batches above one can differ from batch-1 reference; reference equality is reported, not assumed."],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    save = lambda: write_json(args.out, report)
    save()
    started = time.perf_counter()
    try:
        processor, model = baseline.load_model(str(args.model_dir), "cuda", "sdpa")
    except Exception as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        save()
        raise
    torch.cuda.synchronize()
    report["seconds_load"] = time.perf_counter() - started
    if getattr(model.generation_config, "use_mtp", False):
        report["status"] = "failed"
        report["error"] = "legacy generation defaults unexpectedly enable MTP"
        save()
        raise ValueError(report["error"])
    # Keep borrowed tensors only. Copying IDs here would perturb the original
    # generate_batch's t_done/TTFT/decode timing boundaries.
    captured = {}
    original_generate = model.generate

    def observe(*positional, **kwargs):
        captured["input_ids"] = kwargs["input_ids"]
        captured["attention_mask"] = kwargs["attention_mask"]
        output = original_generate(*positional, **kwargs)
        captured["output"] = output
        return output

    model.generate = observe
    parameters = inspect.signature(baseline.generate_batch).parameters
    call_options = {"fine_route": None} if "fine_route" in parameters else {}
    if "drop_ids" in parameters:
        call_options["drop_ids"] = baseline.location_token_ids(processor.tokenizer)
    eos = model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos)
    try:
        report["status"] = "running"
        for warmup, repetition, group_index, group in (
            [(True, repetition, index, group) for repetition in range(args.warmup) for index, group in enumerate(groups)]
            + [(False, repetition, index, group) for repetition in range(args.repetitions) for index, group in enumerate(groups)]
        ):
            captured.clear()
            torch.cuda.reset_peak_memory_stats()
            images = []
            began = time.perf_counter()
            for case in group:
                with Image.open(case["image"]) as image:
                    images.append(image.convert("RGB"))
            decoded_at = time.perf_counter()
            results, native = baseline.generate_batch(processor, model, images, "<doclang>", args.max_tokens, **call_options)
            finished_at = time.perf_counter()
            rows = []
            width = captured["input_ids"].shape[1]
            output_ids = captured["output"].detach().cpu().tolist()
            input_ids = captured["input_ids"].detach().cpu()
            masks = captured["attention_mask"].detach().cpu()
            for index, (case, result) in enumerate(zip(group, results, strict=True)):
                generated = output_ids[index][width:]
                stop = next((position for position, token in enumerate(generated) if token in eos_ids), None)
                if stop is not None:
                    generated = generated[:stop + 1]
                else:
                    while generated and generated[-1] == processor.tokenizer.pad_token_id:
                        generated.pop()
                if len(generated) != result["output_tokens"]:
                    raise ValueError("captured token count disagrees with the legacy result")
                ids = input_ids[index][masks[index].bool()].tolist()
                output_hash = sha256(result["text"].encode("utf-8"))
                expected_hash = case.get("expected_output_sha256")
                reference = None
                if case.get("reference_json"):
                    path = Path(case["reference_json"])
                    reference = json.loads((path if path.is_absolute() else args.manifest.parent / path).read_text())
                id_match = None if reference is None else ids == reference["input_ids"] and generated == reference["generated_ids"]
                hash_match = None if expected_hash is None else output_hash == expected_hash
                verified = bool(stop is not None and result["finish"] == "eos"
                                and case.get("expected_finish") == "eos" and hash_match is True
                                and id_match is not False and len(generated) < args.max_tokens)
                rows.append({key: value for key, value in result.items() if key != "text"} | {
                    "case_id": case["id"], "image_sha256": sha256(case["image"].read_bytes()),
                    "output_sha256": output_hash, "generated_ids": generated, "input_ids": ids,
                    "generated_ids_sha256_le_u32": ids_sha256(generated),
                    "reference_ids_match": id_match, "reference_output_match": hash_match,
                    "actual_eos_token_id": generated[-1] if stop is not None else None,
                    "verified_complete_page": verified})
            report["batches"].append({
                "warmup": warmup, "repetition": repetition, "group": group_index,
                "native_timing": native, "seconds_input_decode": decoded_at - began,
                "seconds_end_to_end": finished_at - began,
                "torch_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                "torch_peak_reserved_bytes": torch.cuda.max_memory_reserved(), "requests": rows,
            })
            for image in images:
                image.close()
            save()
        batches = [batch for batch in report["batches"] if not batch["warmup"]]
        rows = [row for batch in batches for row in batch["requests"]]
        span = sum(batch["seconds_end_to_end"] for batch in batches)
        decode_span = sum(batch["native_timing"]["seconds_decode"] for batch in batches)
        output_tokens = sum(row["output_tokens"] for row in rows)
        # Native FirstToken timestamps a batch's first generation step, one
        # emitted token per row; the remaining batch span is decode.
        decode_tokens = sum(max(row["output_tokens"] - 1, 0) for row in rows)
        report["summary"] = {
            "requests": len(rows), "seconds_end_to_end": span,
            "requests_per_hour": len(rows) * 3600 / span,
            "eos_completed_pages_per_hour": len(rows) * 3600 / span if all(row["finish"] == "eos" for row in rows) else None,
            "verified_pages_per_hour": len(rows) * 3600 / span if all(row["verified_complete_page"] for row in rows) else None,
            "aggregate_output_tokens_per_second": output_tokens / span,
            "aggregate_decode_tokens_per_second": decode_tokens / decode_span if decode_span else None,
            "reference_ids_matches": sum(row["reference_ids_match"] is True for row in rows),
            "reference_output_matches": sum(row["reference_output_match"] is True for row in rows),
            "torch_peak_allocated_bytes": max(batch["torch_peak_allocated_bytes"] for batch in batches),
            "torch_peak_reserved_bytes": max(batch["torch_peak_reserved_bytes"] for batch in batches),
        }
        report["status"] = "complete"
    except Exception as error:
        report["status"] = "failed"
        report["error"] = f"{type(error).__name__}: {error}"
        raise
    finally:
        model.generate = original_generate
        save()
    print(json.dumps(report["summary"], indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prepare = commands.add_parser("corpus", help="copy/crop a private fixed image set into a new directory")
    prepare.add_argument("--definitions", type=Path, required=True)
    prepare.add_argument("--vision-template", type=Path)
    prepare.add_argument("--out", type=Path, required=True)
    prepare.set_defaults(run=corpus)
    equivalence = commands.add_parser("prompts", help="compare tag/canonical task prompts through HF and the native tokenizer")
    equivalence.add_argument("--manifest", type=Path, required=True)
    equivalence.add_argument("--model-dir", type=Path, required=True)
    equivalence.add_argument("--native-tokenizer-test", type=Path, required=True)
    equivalence.add_argument("--out", type=Path, required=True)
    equivalence.set_defaults(run=prompts)
    benchmark = commands.add_parser("docling", help="time the installed legacy Docling functions")
    benchmark.add_argument("--manifest", type=Path, required=True)
    benchmark.add_argument("--model-dir", type=Path, required=True)
    benchmark.add_argument("--legacy-module", type=Path)
    benchmark.add_argument("--fingerprint", type=Path)
    benchmark.add_argument("--batch", type=int, default=1)
    benchmark.add_argument("--repetitions", type=int, default=3)
    benchmark.add_argument("--warmup", type=int, default=1)
    benchmark.add_argument("--max-tokens", type=int, default=16384)
    benchmark.add_argument("--pad-final-batch", action="store_true", help="explicitly repeat leading cases to fill the final batch; every repeat is retained")
    benchmark.add_argument("--out", type=Path, required=True)
    benchmark.set_defaults(run=docling)
    args = parser.parse_args()
    args.run(args)


if __name__ == "__main__":
    main()
