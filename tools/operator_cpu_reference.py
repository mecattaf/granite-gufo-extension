#!/usr/bin/env python3
"""Replay frozen native GPU operator fixtures with pinned independent CPU ops.

Run with tools/reference_python.py and runtime-test without GPU device access.
The saved GPU fixtures are read-only. CPU outputs and the report go to a new
directory. The original GPU exactness rule remains a separate required check;
the CPU comparison uses the documented PyTorch BF16 assert_close tolerances.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import platform


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixtures", type=Path)
    parser.add_argument("--policy", type=Path, required=True)
    parser.add_argument("--contract-policy", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    fixtures = args.fixtures.resolve(strict=True)
    policy = json.loads(args.policy.read_text())
    contract_policy = json.loads(args.contract_policy.read_text()) if args.contract_policy else None
    if (policy.get("rtol"), policy.get("atol")) != (0.016, 1e-5):
        raise ValueError("requires the predetermined public BF16 comparison policy")
    if args.out.resolve().is_relative_to(fixtures):
        raise ValueError("outputs must be outside the frozen fixture tree")
    args.out.mkdir(parents=True, exist_ok=False)

    import numpy as np
    import torch
    import torch.nn.functional as F
    import transformers
    from torch.nn.attention import SDPBackend, sdpa_kernel

    if torch.__version__ != "2.13.0+rocm10.1.0" or transformers.__version__ != "5.23.0":
        raise RuntimeError("requires the exact pinned Torch/HF reference closure")
    if Path("/dev/kfd").exists() or Path("/dev/dri/renderD128").exists():
        raise RuntimeError("CPU replay requires runtime-test without GPU devices")
    if torch.cuda.is_initialized():
        raise RuntimeError("CUDA/HIP was already initialized")

    def forbid_gpu(*_args, **_kwargs):
        raise RuntimeError("CUDA/HIP initialization is forbidden in CPU replay")

    torch.cuda._lazy_init = forbid_gpu
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    torch.set_default_device("cpu")
    from transformers.models.granite_docling.configuration_granite_docling import (
        GraniteDoclingTextConfig,
    )
    from transformers.models.granite_docling.modeling_granite_docling import (
        GraniteDoclingTextRMSNorm,
        GraniteDoclingTextRotaryEmbedding,
        apply_rotary_pos_emb,
    )

    original_files = sorted(p for p in fixtures.rglob("*") if p.is_file())
    before = {str(p.relative_to(fixtures)): sha(p) for p in original_files}
    report = {
        "schema": "granite.cpu-arithmetic-replay.v1",
        "status": "running",
        "policy": policy,
        "policy_sha256": sha(args.policy),
        "reference": "source-derived-gpu-contract-on-cpu" if contract_policy else "pinned-cpu-operators",
        "contract_policy": contract_policy,
        "contract_policy_sha256": sha(args.contract_policy) if args.contract_policy else None,
        "tool_sha256": sha(Path(__file__)),
        "fixtures": str(fixtures),
        "original_files_sha256": before,
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "transformers": transformers.__version__},
        "device": "cpu",
        "threads": torch.get_num_threads(),
        "gpu_device_nodes_present": False,
        "visibility": {name: os.environ.get(name) for name in
                       ("HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES")},
        "comparisons": [],
    }

    def save():
        (args.out / "report.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")

    def load(directory, name, shape):
        bits = np.fromfile(directory / (name + ".bin"), dtype=np.uint16)
        return torch.from_numpy(bits.copy()).view(torch.bfloat16).reshape(shape)

    def values(bits):
        return (bits.astype(np.uint32) << 16).view(np.float32)

    def equivalent(left, right):
        lf, rf = values(left), values(right)
        return (left == right) | (np.isnan(lf) & np.isnan(rf)) | ((lf == 0) & (rf == 0))

    def nonfinite_counts(data):
        return {"finite": int(np.isfinite(data).sum()), "nan": int(np.isnan(data).sum()),
                "positive_infinity": int(np.isposinf(data).sum()),
                "negative_infinity": int(np.isneginf(data).sum()),
                "positive_zero": int(((data == 0) & ~np.signbit(data)).sum()),
                "negative_zero": int(((data == 0) & np.signbit(data)).sum())}

    def compare(name, suffix, cpu, directory, variant=""):
        if cpu.device.type != "cpu" or cpu.dtype != torch.bfloat16:
            raise RuntimeError("CPU reference returned the wrong device/dtype")
        actual_bits = np.fromfile(directory / ("actual" + suffix + ".bin"), dtype=np.uint16)
        original_bits = np.fromfile(directory / ("expected" + suffix + ".bin"), dtype=np.uint16)
        cpu_bits = cpu.detach().contiguous().view(torch.uint16).numpy().reshape(-1)
        if actual_bits.shape != cpu_bits.shape or actual_bits.shape != original_bits.shape:
            raise ValueError("saved/reference output shapes differ: " + name + suffix)
        cpu_path = args.out / (name + suffix + variant + ".cpu.bin")
        cpu_bits.tofile(cpu_path)
        actual = torch.from_numpy(actual_bits.copy()).view(torch.bfloat16)
        expected = cpu.detach().contiguous().reshape(-1)
        actual_float, cpu_float = values(actual_bits), values(cpu_bits)
        finite = np.isfinite(actual_float) & np.isfinite(cpu_float)
        exact = equivalent(actual_bits, cpu_bits)
        error = np.abs(actual_float[finite].astype(np.float64) - cpu_float[finite].astype(np.float64))
        limit = policy["atol"] + policy["rtol"] * np.abs(cpu_float[finite].astype(np.float64))
        both_nan = np.isnan(actual_float) & np.isnan(cpu_float)
        nonfinite_same = (actual_float == cpu_float) | both_nan
        nonfinite_disagreement = int(((~finite) & ~nonfinite_same).sum())
        ordered_actual = np.where(actual_bits & 0x8000, 65535 - actual_bits.astype(np.int64),
                                  actual_bits.astype(np.int64) + 32768)
        ordered_cpu = np.where(cpu_bits & 0x8000, 65535 - cpu_bits.astype(np.int64),
                               cpu_bits.astype(np.int64) + 32768)
        ulp = np.abs(ordered_actual - ordered_cpu)
        ulp[exact] = 0
        close_error = None
        try:
            torch.testing.assert_close(actual, expected, rtol=policy["rtol"], atol=policy["atol"],
                                       equal_nan=True)
        except AssertionError as error_message:
            close_error = str(error_message)
        row = {
            "case": name + suffix + variant, "source_case": name + suffix,
            "elements": len(cpu_bits),
            "original_gpu_golden_semantic_differences": int((~equivalent(actual_bits, original_bits)).sum()),
            "cpu_native_bit_differences": int((actual_bits != cpu_bits).sum()),
            "cpu_native_semantic_differences": int((~exact).sum()),
            "nonfinite_disagreement": nonfinite_disagreement,
            "signed_zero_differences": int(((actual_float == 0) & (cpu_float == 0) & (actual_bits != cpu_bits)).sum()),
            "nan_payload_differences": int((both_nan & (actual_bits != cpu_bits)).sum()),
            "max_abs_finite": float(error.max(initial=0)),
            "rmse_finite": float(np.sqrt(np.mean(error**2))) if error.size else 0,
            "max_bf16_ulp_finite": int(ulp[finite].max(initial=0)),
            "finite_tolerance_violations": int((error > limit).sum()),
            "near_zero_cpu_finite_count": int((finite & (np.abs(cpu_float) <= policy["atol"])).sum()),
            "cpu_nonfinite": nonfinite_counts(cpu_float),
            "native_nonfinite": nonfinite_counts(actual_float),
            "cpu_output_sha256": sha(cpu_path),
            "native_output_sha256": sha(directory / ("actual" + suffix + ".bin")),
            "original_gpu_golden_sha256": sha(directory / ("expected" + suffix + ".bin")),
            "torch_assert_close": "pass" if close_error is None else "fail",
            "torch_assert_close_error": close_error,
        }
        row["pass"] = (close_error is None and nonfinite_disagreement == 0 and
                       row["original_gpu_golden_semantic_differences"] == 0)
        report["comparisons"].append(row)
        save()
        print(json.dumps({key: row[key] for key in
                         ("case", "elements", "cpu_native_semantic_differences", "max_abs_finite",
                          "max_bf16_ulp_finite", "finite_tolerance_violations", "nonfinite_disagreement", "pass")} ),
              flush=True)

    def online_attention(query, key, value, scale, mask, block_n, dimension):
        """Independent CPU arithmetic for AOTriton's published online-softmax graph.

        fwd_kernel_inner.py casts unnormalized exp2 probabilities to V's dtype
        before PV and normalizes only at the end. Both wave32 BLOCK_N choices
        are reported; CPU BLAS/reductions need not follow GPU instruction order.
        """
        scale_log2 = np.float32(np.float32(scale) * 1.44269504089)
        # AOTriton composes NPOT D72 as64+16, with its final8lanes zero-padded.
        splits = (64, dimension - 64) if dimension == 72 else (dimension,)
        running_max = torch.full(query.shape[:-1], -float("inf"), dtype=torch.float32)
        denominator = torch.ones_like(running_max)
        accumulator = torch.zeros_like(query, dtype=torch.float32)
        for offset in range(0, key.shape[-2], block_n):
            current_key = key[..., offset:offset + block_n, :]
            score = torch.zeros((*query.shape[:-1], current_key.shape[-2]), dtype=torch.float32)
            channel = 0
            for width in splits:
                partial_dot = torch.matmul(query[..., channel:channel + width].float(),
                                           current_key[..., channel:channel + width].float().transpose(-1, -2))
                # The source's qk += Qk_scale * dot uses the default compiler's
                # fused FP32 multiply-add. Float64 represents an exact product
                # of two FP32 operands plus this FP32 accumulator before its
                # single FP32 rounding; separate CPU mul/add rounds twice.
                score = (score.double() + partial_dot.double() * float(scale_log2)).float()
                channel += width
            if mask is not None:
                score = score.masked_fill(~mask[:, offset:offset + block_n], -float("inf"))
            block_max = torch.maximum(running_max, score.amax(dim=-1))
            probability = torch.exp2(score - block_max[..., None])
            alpha = torch.exp2(running_max - block_max)
            accumulator = accumulator * alpha[..., None]
            denominator = denominator * alpha + probability.sum(dim=-1)
            running_max = block_max
            rounded_probability = probability.to(torch.bfloat16).float()
            accumulator = accumulator + torch.matmul(rounded_probability,
                                                       value[..., offset:offset + block_n, :].float())
        return (accumulator * denominator.reciprocal()[..., None]).to(torch.bfloat16)

    save()
    with torch.inference_mode():
        for line in (fixtures / "cases.txt").read_text().splitlines():
            if not line.strip():
                continue
            name, operation, *arguments = line.split()
            directory = fixtures / name
            outputs = []
            if operation in ("linear", "linear_bias"):
                rows, out, width = map(int, arguments)
                inputs = load(directory, "input", (rows, width))
                weight = load(directory, "weight", (out, width))
                bias = load(directory, "bias", (out,)) if operation == "linear_bias" else None
                outputs = [("", F.linear(inputs, weight, bias))]
            elif operation in ("rms", "norm"):
                rows, width = map(int, arguments[:2]); epsilon = float(arguments[2])
                inputs = load(directory, "input", (rows, width))
                weight = load(directory, "weight", (width,))
                if operation == "norm":
                    result = F.layer_norm(inputs, (width,), weight,
                                          load(directory, "bias", (width,)), epsilon)
                else:
                    norm = GraniteDoclingTextRMSNorm(width, eps=epsilon).to(device="cpu", dtype=torch.bfloat16)
                    norm.weight.copy_(weight)
                    result = norm(inputs)
                outputs = [("", result)]
            elif operation == "gelu":
                count, approximate = map(int, arguments)
                inputs = load(directory, "input", (count,))
                if contract_policy:
                    # Float64 uses the independent CPU mathematical implementation,
                    # avoiding the default CPU BF16 oneDNN overflow/special-value path.
                    result = F.gelu(inputs.double(), approximate="tanh" if approximate else "none").to(torch.bfloat16)
                else:
                    result = F.gelu(inputs, approximate="tanh" if approximate else "none")
                outputs = [("", result)]
            elif operation == "swiglu":
                count = int(arguments[0])
                outputs = [("", F.silu(load(directory, "input", (count,))) *
                            load(directory, "up", (count,)))]
            elif operation == "attention":
                queries, keys, heads, key_heads, dimension = map(int, arguments[:5])
                scale = float(arguments[5]); causal, start = map(int, arguments[6:])
                query = load(directory, "input", (queries, heads, dimension)).transpose(0, 1).unsqueeze(0)
                key = load(directory, "key", (keys, key_heads, dimension)).repeat_interleave(
                    heads // key_heads, dim=1).transpose(0, 1).unsqueeze(0)
                value = load(directory, "value", (keys, key_heads, dimension)).repeat_interleave(
                    heads // key_heads, dim=1).transpose(0, 1).unsqueeze(0)
                mask = (torch.arange(keys)[None, :] <= start + torch.arange(queries)[:, None]) if causal else None
                if contract_policy:
                    for block_n in (16, 32):
                        result = online_attention(query, key, value, scale, mask, block_n, dimension)
                        compare(name, "", result.squeeze(0).transpose(0, 1), directory,
                                variant="_online_bf16_block" + str(block_n))
                else:
                    with sdpa_kernel(SDPBackend.MATH):
                        result = F.scaled_dot_product_attention(query, key, value, attn_mask=mask, scale=scale)
                    outputs = [("", result.squeeze(0).transpose(0, 1))]
            elif operation == "rope":
                rows, heads, key_heads, dimension, start = map(int, arguments[:5])
                theta = float(arguments[5])
                query = load(directory, "input", (rows, heads, dimension))
                key = load(directory, "key", (rows, key_heads, dimension))
                config = GraniteDoclingTextConfig(hidden_size=heads * dimension, num_attention_heads=heads,
                                                 num_key_value_heads=key_heads,
                                                 rope_parameters={"rope_type": "default", "rope_theta": theta})
                rotary = GraniteDoclingTextRotaryEmbedding(config).to(device="cpu")
                cosine, sine = rotary(query, torch.arange(start, start + rows)[None, :])
                qr, kr = apply_rotary_pos_emb(query.transpose(0, 1)[None], key.transpose(0, 1)[None], cosine, sine)
                outputs = [("", qr[0].transpose(0, 1)), ("_key", kr[0].transpose(0, 1))]
            else:
                raise ValueError("unsupported frozen operation: " + operation)
            for suffix, result in outputs:
                compare(name, suffix, result, directory)

    after = {str(p.relative_to(fixtures)): sha(p) for p in original_files}
    report["original_files_unchanged"] = before == after
    report["gpu_initialized"] = torch.cuda.is_initialized()
    report["total_comparisons"] = len(report["comparisons"])
    report["total_elements"] = sum(row["elements"] for row in report["comparisons"])
    report["status"] = ("pass" if before == after and not report["gpu_initialized"] and
                        all(row["pass"] for row in report["comparisons"]) else "fail")
    save()
    print(json.dumps({key: report[key] for key in
                      ("status", "total_comparisons", "total_elements", "original_files_unchanged", "gpu_initialized")}))
    return 0 if report["status"] == "pass" else 1


if __name__ == "__main__":
    raise SystemExit(main())
