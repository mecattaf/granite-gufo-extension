# Independent CPU arithmetic comparison

A real CPU replay of the saved native GPU operator fixtures was completed on
2026-12-04 with pinned Torch 2.13.0+ROCm10.1 and Transformers 5.23.0. All inputs,
original GPU teacher outputs and native outputs remained unchanged. The replay
runs inside runtime-test without GPU devices, uses CPU tensors and two threads,
and verifies CUDA/HIP was never initialized. It does not rerun inference on GPU.

The comparison policy was fixed before results: PyTorch's documented BF16
`torch.testing.assert_close` defaults, rtol 0.016 / atol 1e-5, equal NaNs and signed
zeros, matching signed infinities. Bit differences, finite error/ULPs and
nonfinite/zero counts are retained. The original deployment-target GPU 32-case
comparison remains exact under its unchanged NaN/signed-zero rules.

The default CPU replay is **not all-close**:26 of 32 comparisons pass over
1,040,848 values. All linears, norms, RMS, SwiGLU, RoPE and tanh-GELU pass. Five
CPU MATH SDPA cases and exhaustive default CPU erf-GELU fail that fixed policy.

For erf-GELU, CPU oneDNN returns positive infinity on 128 finite huge-positive
BF16 values (bits 0x7f00 through 0x7f7f), where the native/GPU function returns the
finite input. Positive infinity itself becomes NaN on that CPU path. These 129
nonfinite disagreements are retained; they are not described as only NaN/Inf
input differences. An independent stable CPU FP64 analytic replay of both GELU
formulas passes the same policy across all 65,536 BF16 patterns, including the
nonfinite masks. It still has small negative-tail bit differences.

A separately named CPU diagnostic implements AOTriton's published online
softmax graph: FP32 scores/state, unnormalized exponentials rounded to BF16
before PV, then FP32 normalization. Both source wave32 key tile choices 16/32
are reported; changing tile partition changes quantization. The N32 variant
passes four attention cases, including two bit-exact results. D72/N16 still
has two finite-policy violations in one row (query 6 / head 11):

| Native GPU | Independent CPU | Absolute difference |
| --- | --- | --- |
| 0.00004076957702636719 | 0.000023484230041503906 | 0.00001728534698486328 |
| 0.0014801025390625 | 0.00152587890625 | 0.0000457763671875 |

Those failures remain visible. A bounded diagnostic did not support the simple
exact-exp2-midpoint explanation for that row. The exact remaining dot/exp2
rounding cause and actual selected GPU tile/reduction sequence are not claimed
as established. The comparison is not used to weaken the original GPU goldens,
change production math, or claim CPU/GPU bit equality. Deployment fidelity is
still measured against the unchanged GPU 32-case and full HF model teachers.

The compact proof is
[tests/fixtures/numeric-qualification/cpu-operators.json](../tests/fixtures/numeric-qualification/cpu-operators.json).
It includes policy/source/tool/result hashes, all default result rows, both
attention tile variants, stable GELU results and retained raw evidence paths.
The original failed CPU report and initial CPU reference source remain intact.

Reproduce against the frozen operator fixture directory (the same raw inputs,
expected GPU teacher outputs and actual native outputs used by the native
operator proof), with outputs outside it:

```sh
runtime-test -- env HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= \
  python3 tools/reference_python.py tools/operator_cpu_reference.py FIXTURES \
  --policy tests/fixtures/numeric-qualification/cpu-operator-policy.json \
  --out /tmp/NEW-cpu-default
runtime-test -- env HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= CUDA_VISIBLE_DEVICES= \
  python3 tools/reference_python.py tools/operator_cpu_reference.py FIXTURES \
  --policy tests/fixtures/numeric-qualification/cpu-operator-policy.json \
  --contract-policy tests/fixtures/numeric-qualification/cpu-attention-contract-policy.json \
  --out /tmp/NEW-cpu-contract
```

Both commands return nonzero when their retained comparisons fail; output
folders must be new. No GPU device permission is passed. The pinned reference
closure and exact saved fixtures are prerequisites. This is operator arithmetic
evidence, not a CPU full-model EOS test or a speed measurement.
