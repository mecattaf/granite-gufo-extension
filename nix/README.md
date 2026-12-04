# Native dependency source builds

The `*-source.nix` recipes are being qualified against the frozen operator and
vision fixtures. They are separate from the wheel-derived local controls;
passing a source build alone is not numerical qualification. The flake must
switch to source recipes only after the same zero-difference checks pass.

| Component | Immutable upstream source |
| --- | --- |
| AOTriton 0.14.50 native library | `ROCm/aotriton` `7a6963a7265d2cf0fc48c6a63464386134d32483` |
| AOTriton reference kernel images and tuning tables | `ROCm/aotriton` `c11b5b886a10a00f925f74133d38b3505e67ccd9` |
| Triton compiler | `ROCmSoftwarePlatform/triton` `aa3cf1a1601f19ac254946bf891a7c002803b30a` |
| Triton's LLVM/MLIR/Clang/LLD compiler | `llvm/llvm-project` `4611156032e1ebac68b2b8f6107b1475a7c60800` |
| MIOpen 3.6.1 | `ROCm/rocm-libraries` `39d8d60365d2272a5366f76ccb3bfba24b219eaf` |

The AOTriton library and images deliberately use different revisions: that is
what the reference header and the images' `__signature__` actually record.
Using the library revision for both would silently change the reference inputs.
All source fetches have fixed NAR hashes. The ordinary Gufo v0.39.0 native ROCm
derivations provide MIOpen's matching toolchain and native dependencies.

`aotriton-source.nix` builds the C++ library without images, separately builds
the images with the exact source compiler, and assembles both source-built
outputs. The final library and images share one directory because upstream
locates the images relative to the loaded native library. Python, Triton and
LLVM are build inputs; inference does not call Torch, Python or a compiler.
LLVM's native `distribution` target builds the declared compiler, headers and
libraries; `LLVM_INCLUDE_BENCHMARKS=OFF` excludes its unrelated benchmark suite.

The image derivation selects upstream's exact `attn_fwd.zip` Ninja output and
`__signature__.json` generator. Its two dependency-edge corrections replace
global training-kernel barriers with the HSACO and AKS2 input lists those same
upstream rules already contain. This avoids compiling backward images or a
second unused C++ library. The native `AOTRITON_FLASH_BLOCK_DMODEL=64,80,128`
option selects the image heads needed by these exact model configurations: the
unchanged reference shim maps the actual head sizes 64/72/128 to 64/80/128.
The generated Ninja closure must contain no backward compiler commands.

For all 108 retained forward functionals, the metadata proof checks their exact
ZIP entry names, HSACO names/files, compiler signatures and tuning settings
against the corresponding full original manifest. All 1784 applicable compiler
commands are retained, versus 6010 forward or 20147 total commands in the full
build. The native library retains its original full head-size axis. BF16 and
F16 stay enabled; collapsing a type axis to one choice can change the persisted
signature grammar and is not an equivalent configuration.

The target is `gfx1151_mod0`, with BF16/F16 image support and no FP32 image
support. The pinned source predicates exclude FlyDSL kernels on this target
(they serve gfx950/gfx1201) and AITER kernels (gfx942/gfx950). The packaging
patch gates their otherwise unconditional compiler/download setup and asserts
that the resulting image build has no rules for an omitted backend. It does not
use the debug flag that skips Triton kernels, relax kernel compilation failures,
or change attention arithmetic or tuning data. The FlyDSL LLVM correctness
tripwire remains active for FlyDSL targets. In particular, substituting a
regular FlyDSL wheel for its required LLVM78302f03 source build is unsafe:
upstream documents a register-spill miscompilation.

Triton's source archive itself contains precompiled AMD and NVIDIA bitcode.
The recipe removes it, selects only the AMD compiler backend, and supplies
Gufo's declared source-built OCML/OCKL device libraries. The compiler is used
without AddressSanitizer. These packaging changes still require numerical
qualification; the existing goldens must not be changed to accommodate drift.

`miopen-source.nix` derives from Gufo's native MIOpen recipe, pins the underlying
source commit, and uses the reference's `MIOPEN_USE_MLIR=OFF`. CK, rocBLAS,
hipBLASLt, HIPRTC, COMGR and RNE bfloat16 remain enabled. The native gfx1151
recipe fetches no precompiled KDB and the source output must receive no old
wheel KDB or kpack. Runtime compilation uses its readable kernel sources.

For the first source MIOpen qualification, set its documented
`MIOPEN_CUSTOM_CACHE_DIR` and `MIOPEN_USER_DB_PATH` to fresh evidence directories.
This avoids accidentally validating a kernel or Find record cached by a local
wheel control. Keep the package's system performance data enabled. Do not delete
or change the live user's cache.

Source builds run on `strix-coordinator`, with one build job and up to twelve
compiler jobs after a RAM/disk check, leaving room for GPU model tests. Check
free space on `/nix` before each Nix build. Numeric GPU
checks additionally require an idle Gufo `/running` response, the team GPU
lease, and the target's `runtime-test --allow-gpu /dev/dri/renderD128` isolation.
