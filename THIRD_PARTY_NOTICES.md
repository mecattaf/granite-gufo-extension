# Third-party code and runtime dependencies

The extension source is Apache-2.0. Model weights are acquired separately and
retain IBM's Apache-2.0 license. No model weights or compiled libraries are
vendored in this repository.

- **IBM Granite / Hugging Face Transformers:** the pinned model configuration,
  preprocessing, chat templates and numerical operator contracts are the
  independent reference. The two unmodified template fixtures identify their
  exact IBM source revisions in `tests/fixtures/PROVENANCE.json`. Transformers
  5.23.0 is a development oracle; production performs inference in native code.
- **Hugging Face tokenizers 0.23.1:** Apache-2.0. Used as its native Rust library,
  with normalizer, pretokenizer, BPE, added-token and decoder behavior read from
  the model's `tokenizer.json`. https://github.com/huggingface/tokenizers/tree/v0.23.1
- **MiniJinja and MiniJinja-contrib 2.12.0:** Apache-2.0. Native execution of the
  model's installed Jinja template, including Python-compatible string methods.
  https://github.com/mitsuhiko/minijinja/tree/2.12.0
- **Rust dependencies:** direct dependencies are pinned in
  `src/granite/tokenizer-rs/Cargo.toml`; every transitive revision and source
  checksum is pinned in the adjacent Cargo.lock. Explicit preparation or Nix's
  Cargo vendor derivation retains each dependency's own license files.
- **AOTriton 0.14.50:** MIT, copyright 2024-2025 Advanced Micro Devices, Inc.
  Git revision `7a6963a7265d2cf0fc48c6a63464386134d32483`. The standalone C++
  library comes from the hash-pinned AMD Torch 2.13.0+ROCm10.1 wheel; forward
  gfx115x images come from its separately pinned AMD device wheel. Both are
  declared in `nix/aotriton.nix`. Its full license is in
  `licenses/aotriton-MIT.txt`. The Nix package also retains the wheel's supplied
  notices. Production links neither Torch nor Python.
- **HIP / hipBLASLt:** supplied by the exact Gufo SDK's ROCm 10.1 toolchain and
  runtime. Native matrix execution uses the SDK's `roc::hipblaslt` target.
- **MIOpen 3.6.1:** native C API for Vision's patch convolution, matching the
  pinned Torch reference's MIOpen operation and solver selection. Source:
  ROCm/rocm-libraries `39d8d60365d2272a5366f76ccb3bfba24b219eaf`.
  `nix/miopen.nix` hash-pins the original ROCm 10.1 library, gfx1151 device,
  core and devel wheels. It retains the matching C headers, convolution
  kernels, databases, native support libraries and supplied license. The full
  MIOpen license is also in `licenses/miopen-LICENSE.md`. No Torch or Python
  runtime is linked.
- **PyTorch numerical kernels:** the native LayerNorm follows the pinned
  PyTorch vectorized Welford reduction tree to preserve BF16 rounding. Source
  attribution is beside the kernel; `third_party/pytorch-LICENSE` retains the
  supplied full license. This is native kernel code, with no Torch linkage.
- **MLX-VLM:** MIT, copyright 2025 Prince Canuma. Verified-prefix MTP chain
  bookkeeping follows revision `bb224121`; attribution is beside the native
  implementation and `third_party/mlx-vlm-LICENSE` retains its license.

Configure and build do not download dependencies. Cargo builds with `--frozen`;
the Nix package declares all fetches by hash and provides an offline Cargo
source directory. AOTriton's library and images remain together in their native
dependency package, which is retained in the Nix wrapper's closure. Gufo's
module installer copies only the extension shared library, so this dependency
must also remain installed for manual module installations.
