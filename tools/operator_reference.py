#!/usr/bin/env python3
"""Independent pinned Torch/Transformers operator fixtures and byte comparisons."""
import argparse
import json
from pathlib import Path
import platform

import numpy as np


def generate(root):
    import torch
    import torch.nn.functional as F
    import transformers
    from transformers.models.granite_docling.configuration_granite_docling import GraniteDoclingTextConfig
    from transformers.models.granite_docling.modeling_granite_docling import (
        GraniteDoclingTextRMSNorm, GraniteDoclingTextRotaryEmbedding, apply_rotary_pos_emb,
    )

    root.mkdir(parents=True, exist_ok=True)
    versions = {"python": platform.python_version(), "torch": torch.__version__,
                "transformers": transformers.__version__, "hip": torch.version.hip,
                "gpu": torch.cuda.get_device_name(0)}
    print(json.dumps(versions), flush=True)
    if not torch.__version__.startswith("2.13.") or transformers.__version__ != "5.23.0":
        raise RuntimeError("reference closure differs from the qualified 2.13 / 5.23.0 baseline")
    (root / "versions.json").write_text(json.dumps(versions, indent=2) + "\n")
    torch.manual_seed(20261204)
    cases = []

    def random(*shape, scale=1):
        return (torch.randn(shape, dtype=torch.float32, device="cuda") * scale).to(torch.bfloat16)

    def dump(path, values):
        values.detach().contiguous().view(torch.uint16).cpu().numpy().tofile(path)

    def case(name, operation, arguments, inputs, output, key_output=None):
        directory = root / name
        directory.mkdir(exist_ok=True)
        for key, tensor in inputs.items():
            dump(directory / (key + ".bin"), tensor)
        dump(directory / "expected.bin", output)
        if key_output is not None:
            dump(directory / "expected_key.bin", key_output)
        cases.append(name + " " + operation + " " + " ".join(map(str, arguments)))

    with torch.inference_mode():
        for rows, width, out in [(1, 64, 80), (3, 64, 80), (8, 2048, 512),
                                  (9, 2048, 2048), (33, 1152, 4304)]:
            x, weight = random(rows, width), random(out, width, scale=.02)
            case(f"linear-{rows}-{width}-{out}", "linear", [rows, out, width],
                 {"input": x, "weight": weight}, F.linear(x, weight))
            bias = random(out, scale=.1)
            case(f"linear-bias-{rows}-{width}-{out}", "linear_bias", [rows, out, width],
                 {"input": x, "weight": weight, "bias": bias}, F.linear(x, weight, bias))
        for rows, width in [(1, 64), (3, 72), (9, 1152), (33, 2048)]:
            x, weight, bias = random(rows, width, scale=.2), random(width, scale=.1) + 1, random(width, scale=.1)
            norm = GraniteDoclingTextRMSNorm(width, eps=1e-5).to("cuda", dtype=torch.bfloat16)
            norm.weight.copy_(weight)
            case(f"rms-{rows}-{width}", "rms", [rows, width, 1e-5],
                 {"input": x, "weight": weight}, norm(x))
            case(f"norm-{rows}-{width}", "norm", [rows, width, 1e-6],
                 {"input": x, "weight": weight, "bias": bias}, F.layer_norm(x, (width,), weight, bias, 1e-6))
        all_bf16 = torch.arange(65536, dtype=torch.int32).to(torch.uint16).view(torch.bfloat16).cuda()
        for approximation in (False, True):
            case(f"gelu-exhaustive-{int(approximation)}", "gelu", [65536, int(approximation)],
                 {"input": all_bf16}, F.gelu(all_bf16, approximate="tanh" if approximation else "none"))
        gate, up = random(65536, scale=2), random(65536, scale=.2)
        case("swiglu-65536", "swiglu", [65536], {"input": gate, "up": up}, F.silu(gate) * up)
        for rows, keys, heads, key_heads, dim, start, causal in [
            (1, 17, 16, 4, 128, 16, True), (3, 17, 16, 4, 128, 14, True),
            (9, 17, 40, 8, 64, 8, True), (129, 129, 16, 4, 128, 0, True),
            (17, 1024, 16, 16, 72, 0, False),
        ]:
            q, k, v = random(rows, heads, dim), random(keys, key_heads, dim), random(keys, key_heads, dim)
            qt = q.transpose(0, 1).unsqueeze(0)
            kt = k.repeat_interleave(heads // key_heads, dim=1).transpose(0, 1).unsqueeze(0)
            vt = v.repeat_interleave(heads // key_heads, dim=1).transpose(0, 1).unsqueeze(0)
            mask = torch.arange(keys, device="cuda")[None, :] <= (start + torch.arange(rows, device="cuda")[:, None]) if causal else None
            scale = 1 / dim if causal else dim ** -.5
            result = F.scaled_dot_product_attention(qt, kt, vt, attn_mask=mask, scale=scale).squeeze(0).transpose(0, 1)
            case(f"attention-{rows}-{keys}-{dim}", "attention", [rows, keys, heads, key_heads, dim, scale, int(causal), start],
                 {"input": q, "key": k, "value": v}, result)
        for rows, heads, key_heads, dim, start in [(3, 16, 4, 128, 0), (9, 40, 8, 64, 513), (3, 16, 4, 128, 131000)]:
            q, k = random(rows, heads, dim), random(rows, key_heads, dim)
            config = GraniteDoclingTextConfig(hidden_size=heads * dim, num_attention_heads=heads,
                                               num_key_value_heads=key_heads,
                                               rope_parameters={"rope_type": "default", "rope_theta": 10000000})
            rotary = GraniteDoclingTextRotaryEmbedding(config).cuda()
            position_ids = torch.arange(start, start + rows, device="cuda")[None, :]
            cos, sin = rotary(q, position_ids)
            qr, kr = apply_rotary_pos_emb(q.transpose(0, 1)[None], k.transpose(0, 1)[None], cos, sin)
            case(f"rope-{rows}-{dim}-{start}", "rope", [rows, heads, key_heads, dim, start, 10000000],
                 {"input": q, "key": k}, qr[0].transpose(0, 1), kr[0].transpose(0, 1))
    torch.cuda.synchronize()
    (root / "cases.txt").write_text("\n".join(cases) + "\n")
    print(f"wrote {len(cases)} independent fixtures", flush=True)


def compare(root):
    results = []
    for specification in (root / "cases.txt").read_text().splitlines():
        name, operation, *_ = specification.split()
        for suffix in ("", "_key") if operation == "rope" else ("",):
            expected = np.fromfile(root / name / ("expected" + suffix + ".bin"), dtype=np.uint16)
            actual = np.fromfile(root / name / ("actual" + suffix + ".bin"), dtype=np.uint16)
            if expected.shape != actual.shape:
                raise RuntimeError(f"shape mismatch {name}: {expected.shape} != {actual.shape}")
            ef = (expected.astype(np.uint32) << 16).view(np.float32)
            af = (actual.astype(np.uint32) << 16).view(np.float32)
            finite = np.isfinite(ef) & np.isfinite(af)
            same = (expected == actual) | (np.isnan(ef) & np.isnan(af)) | ((ef == 0) & (af == 0))
            error = np.abs(ef[finite].astype(np.float64) - af[finite].astype(np.float64))
            ordered_expected = np.where(expected & 0x8000, 65535 - expected.astype(np.int64), expected.astype(np.int64) + 32768)
            ordered_actual = np.where(actual & 0x8000, 65535 - actual.astype(np.int64), actual.astype(np.int64) + 32768)
            ulp = np.abs(ordered_expected - ordered_actual)
            ulp[same] = 0
            row = {"case": name + suffix, "elements": len(expected), "different": int((~same).sum()),
                   "nonfinite_disagreement": int((np.isfinite(ef) != np.isfinite(af)).sum()),
                   "max_abs": float(error.max(initial=0)), "max_ulp": int(ulp[finite].max(initial=0)),
                   "rmse": float(np.sqrt(np.mean(error**2))) if error.size else 0}
            results.append(row)
            print(json.dumps(row), flush=True)
    (root / "comparison.json").write_text(json.dumps(results, indent=2) + "\n")
    exact = all(row["different"] == 0 for row in results)
    print("all_exact", exact)
    if not exact:
        raise SystemExit(1)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("mode", choices=("generate", "compare"))
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    (generate if args.mode == "generate" else compare)(args.directory)
