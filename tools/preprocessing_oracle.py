#!/usr/bin/env python3
"""Compare native pixel tensors/grid/prompt with pinned Transformers on CPU.

Run the separately compiled image_probe executable; never loads model weights.
All processor metadata is local. Results and binary tensors stay in --output.
"""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np
from PIL import Image
import transformers


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--probe", type=Path, required=True)
    parser.add_argument("--docling-config", type=Path, required=True)
    parser.add_argument("--vision-config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--large", action="store_true", help="include the 54-tile dense-page rule")
    parser.add_argument("--backend", choices=("pil", "torchvision"), default="pil")
    args = parser.parse_args()
    if transformers.__version__ != "5.23.0":
        raise SystemExit(f"reference version must be 5.23.0, got {transformers.__version__}")
    from transformers.models.granite_docling.image_processing_pil_granite_docling import GraniteDoclingImageProcessorPil
    from transformers.models.granite_docling.processing_granite_docling import GraniteDoclingProcessor
    from transformers.models.llava_next.image_processing_pil_llava_next import LlavaNextImageProcessorPil
    from transformers.models.granite4_vision.processing_granite4_vision import Granite4VisionProcessor
    from transformers.models.granite_docling.image_processing_granite_docling import GraniteDoclingImageProcessor
    from transformers.models.llava_next.image_processing_llava_next import LlavaNextImageProcessor

    docling_config = json.loads(args.docling_config.read_text())
    vision_config = json.loads(args.vision_config.read_text())
    processors = {
        "docling": (GraniteDoclingImageProcessorPil if args.backend == "pil" else GraniteDoclingImageProcessor)(**docling_config["image_processor"]),
        "vision": (LlavaNextImageProcessorPil if args.backend == "pil" else LlavaNextImageProcessor)(**vision_config["image_processor"]),
    }
    dp = GraniteDoclingProcessor.__new__(GraniteDoclingProcessor)
    dp.image_seq_len = 256
    dp.image_token = "<image>"
    dp.fake_image_token = "<fake_token_around_image>"
    dp.global_image_tag = "<global-img>"
    vp = Granite4VisionProcessor.__new__(Granite4VisionProcessor)
    vp.image_processor = processors["vision"]
    vp.patch_size = 16
    vp.downsample_rate = "4/8"
    vp.num_additional_image_tokens = 0
    vp.vision_feature_select_strategy = "full"
    args.output.mkdir(parents=True, exist_ok=True)
    dimensions = [(31, 47), (384, 384), (385, 383), (513, 777),
                  (777, 513), (129, 3073), (3073, 129), (2049, 1537)]
    if args.large:
        dimensions += [(3001, 4501), (2501, 7001)]
    reports = []
    for height, width in dimensions:
        # Nontrivial channels, isolated bright edges, high frequencies and ramps.
        y, x = np.indices((height, width), dtype=np.uint32)
        rgb = np.stack(((x * 29 + y * 17) & 255,
                        ((x ^ y) * 47 + x // 3) & 255,
                        (x * x + 3 * y * y) & 255), axis=-1).astype(np.uint8)
        rgb[height // 2, :] = [255, 0, 255]
        source = args.output / f"input-{width}x{height}.rgb8"
        rgb.tofile(source)
        for model, processor in processors.items():
            prefix = args.output / f"{model}-{width}x{height}"
            subprocess.run([str(args.probe), model, str(width), str(height), str(source), str(prefix), args.backend], check=True)
            metadata = json.loads(prefix.with_suffix(".json").read_text())
            batch = processor(images=Image.fromarray(rgb), return_tensors="np")
            expected = np.asarray(batch["pixel_values"], dtype=np.float32)[0]
            actual = np.fromfile(str(prefix) + ".pixels.f32", dtype=np.float32).reshape(expected.shape)
            if model == "docling":
                rows, columns = processor.get_tile_grid(height, width)
                expected_prompt = dp.replace_image_token({"rows": [[rows]], "cols": [[columns]]}, 0)
                assert (metadata["rows"], metadata["columns"]) == (rows, columns)
            else:
                count = vp._get_number_of_features(height, width, 384, 384)
                expected_prompt = "<image>" * count
            actual_prompt = Path(str(prefix) + ".prompt.txt").read_text()
            mismatches = int(np.count_nonzero(actual.view(np.uint32) != expected.view(np.uint32)))
            report = dict(model=model, backend=args.backend, width=width, height=height, shape=list(expected.shape),
                          pixel_mismatches=mismatches, max_absolute_error=float(np.max(np.abs(actual - expected))),
                          prompt_matches=actual_prompt == expected_prompt,
                          token_count_matches=metadata["image_tokens"] == expected_prompt.count("<image>"))
            reports.append(report)
            print(json.dumps(report), flush=True)
            if mismatches or not report["prompt_matches"] or not report["token_count_matches"]:
                expected.tofile(str(prefix) + ".reference.f32")
                Path(str(prefix) + ".reference-prompt.txt").write_text(expected_prompt)
                Path(args.output / "preprocessing.json").write_text(json.dumps(reports, indent=2) + "\n")
                raise SystemExit("preprocessing oracle mismatch; binary evidence retained")
    Path(args.output / "preprocessing.json").write_text(json.dumps(reports, indent=2) + "\n")


if __name__ == "__main__":
    main()
