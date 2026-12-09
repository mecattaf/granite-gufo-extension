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
- **Rust toolchain:** a build tool, declared as the pkg-config module
  `granite-rust-toolchain`. The flake pins it to the Gufo release's own
  `rust-toolchain.toml` (Rust 1.88.0 for Gufo 0.40.0) through Gufo's locked
  rust-overlay input. Rust's standard library (MIT OR Apache-2.0) is
  statically linked into the tokenizer archive and therefore the module.
- **AOTriton 0.14.50:** MIT, copyright 2024-2025 Advanced Micro Devices, Inc.
  The standalone C++ library is built from Git revision
  `7a6963a7265d2cf0fc48c6a63464386134d32483`; its matching reference kernel
  images and tuning tables are built from revision
  `c11b5b886a10a00f925f74133d38b3505e67ccd9`. Both immutable sources and
  content hashes are declared in `nix/aotriton-source.nix`. Its full license
  is in `licenses/aotriton-MIT.txt` and the installed dependency package.
  Production links neither Torch nor Python.
- **AOTriton build compiler:** Triton revision
  `aa3cf1a1601f19ac254946bf891a7c002803b30a` (MIT) and LLVM/MLIR/Clang/LLD
  revision `4611156032e1ebac68b2b8f6107b1475a7c60800`
  (Apache-2.0 with LLVM exceptions) are built from hash-pinned source.
  Bundled opaque device bitcode is removed; declared source-built ROCm
  OCML/OCKL device libraries supply the AMD math/runtime routines. The
  common compiler's NVIDIA dialect headers are a source build dependency;
  no NVIDIA inference runtime is introduced. Python, Triton and this LLVM
  compiler are build tools, with no inference calls into them.
- **HIP / hipBLASLt:** supplied by the exact Gufo SDK's ROCm 10.1 toolchain and
  runtime. Native matrix execution uses the SDK's `roc::hipblaslt` target.
- **MIOpen 3.6.1:** native C API for Vision's patch convolution, matching the
  pinned Torch reference's MIOpen operation and solver selection. Source:
  ROCm/rocm-libraries `39d8d60365d2272a5366f76ccb3bfba24b219eaf`.
  `nix/miopen-source.nix` reuses Gufo's exact native ROCm 10.1 recipe and
  toolchain with the source commit and content hash pinned. It builds the C
  API library and gfx1151 CK convolution library from source and retains the
  matching headers and readable system performance databases. It is built
  with `MIOPEN_DISABLE_USERDB=ON`, so it keeps no user database or kernel
  cache under `$HOME`. `nix/miopen-disable-userdb.patch` changes two MIOpen
  headers (`src/include/miopen/db.hpp`, `src/include/miopen/find_db.hpp`) so
  that option compiles at this commit. No precompiled KDB or kpack is
  installed. Runtime compilation uses the declared native HIPRTC/COMGR
  libraries and readable kernel sources. The full MIOpen license is in
  `licenses/miopen-LICENSE.md` and the installed dependency package. No Torch
  or Python runtime is linked.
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
