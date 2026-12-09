# Native dependency source builds

The current width8 source pins Gufo 0.40.0 and uses the qualified
`*-source.nix` recipes. Its fresh SDK/module build, 63 released-host HTTP
checks and full-eight AR/MTP measurements are complete; see the
[0.40 build proof](../tests/fixtures/numeric-qualification/gufo040-build.json)
and [HTTP proof](../tests/fixtures/serving-qualification/gufo040.json). The tested
module has SHA-256 `2076ca58…`. Four separate memory diagnostics pass with
unchanged native HIP sampling; see [their device-global scope](../docs/BENCHMARKS.md#separate-memory-diagnostics).
Final Git-URL installation and two installed-artifact image smokes are bound
to the exact tagged commit by release-attached `installation-verification.json`;
this source snapshot does not claim those checks have run. The source-built
dependency outputs are identical
to those in the retained Gufo 0.39 qualification, whose numerical proof remains
versioned separately. Release 0.1.1 changes the MIOpen derivation (below), so
its MIOpen output is not the one these proofs record. The 0.1.1 output,
`/nix/store/j53k3myg0s3kx5lql5vv54hpwhg0rznc-granite-miopen-source-3.6.1`, has
its own [build proof](../tests/fixtures/numeric-qualification/gufo040-build-0.1.1.json)
and [source-MIOpen Vision proof](../tests/fixtures/vision-qualification/source-miopen-0.1.1.json);
see [status](../docs/STATUS.md#release-011-re-verification).

Against the unchanged operator and vision fixtures, the retained source
libraries pass 32 operator checks
and 81 encoder/connector stages, including 199,659,520 BF16 vision values with
zero bit differences. Operator comparisons preserve their original NaN and
signed-zero equivalence rules. The complete proof and dependency hashes are in
`tests/fixtures/vision-qualification/source-dependencies.json`. The separate
0.40 build and serving proofs above qualify that tested module; final
distribution checks remain separate. Earlier wheel-derived controls
are retained outside the release tree; their extraction recipes were removed.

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
All source fetches have fixed NAR hashes. The current Gufo 0.40 pin retains the
same native ROCm toolchain inputs and dependency derivations used by the
versioned 0.39 source-library proof. See
[`gufo040-migration-plan.json`](../reports/gufo040-migration-plan.json) for the
source/output equality and the final installation procedure. Its outcomes
are recorded separately in the release-attached installation receipt.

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

`tools/aotriton_inventory.py` checks the compiled ZIP/AKS2 inventory against
the generated `attn_fwd.nsv` manifest. The original archive contains all 1784
required gfx1151 images with nonempty ELF payloads; the other gfx115x hardware
variants are separate entries. Its `--reference` check compares the final
source package's complete key set with that control archive and records
binary and launch-resource differences. Numerical fixture checks remain
required for source-library qualification.

The target is `gfx1151_mod0`, with BF16/F16 inputs used by these models and
the native shim's FP32-input option disabled. The pinned image generator still
retains FP32 entries in its signature axis; the complete 108-functional inventory
and all corresponding variants are preserved. The pinned source predicates
exclude FlyDSL kernels on this target
(they serve gfx950/gfx1201) and AITER kernels (gfx942/gfx950). The packaging
patch gates their otherwise unconditional compiler/download setup and asserts
that the resulting image build has no rules for an omitted backend. It does not
use the debug flag that skips Triton kernels, relax kernel compilation failures,
or change attention arithmetic or tuning data. The FlyDSL LLVM correctness
tripwire remains active for FlyDSL targets. In particular, substituting a
regular FlyDSL wheel for its required LLVM78302f03 source build is unsafe:
upstream documents a register-spill miscompilation.

Triton's source archive itself contains precompiled AMD and NVIDIA bitcode.
The recipe removes it and supplies Gufo's declared source-built OCML/OCKL
device libraries. Upstream's common GPU passes require both source dialect
backends; native offline mode skips CUDA-tool downloads, and source-built LLVM
generates the freestanding GSan IR. Kernel compilation targets gfx1151 without
AddressSanitizer. These packaging changes passed the unchanged numerical gates;
the existing goldens were not changed to accommodate drift.

The Python compiler distribution keeps upstream's actual name, `triton`, and
the exact version `3.8.0+gitaa3cf1a1.aotriton0.14`. Native metadata, runtime
dependency and import checks remain enabled. The native zlib build input
satisfies Triton's explicit `-lz` link dependency; LLVM's exported system
libraries are `rt`, `dl` and `m`. NVIDIA dialect headers are a source compiler
dependency and do not introduce a NVIDIA inference runtime.

`miopen-source.nix` derives from Gufo's native MIOpen recipe, pins the underlying
source commit, and uses the reference's `MIOPEN_USE_MLIR=OFF`. CK, rocBLAS,
hipBLASLt, HIPRTC, COMGR and RNE bfloat16 remain enabled. The native gfx1151
recipe fetches no precompiled KDB and the source output must receive no old
wheel KDB or kpack. Runtime compilation uses its readable kernel sources.

Since 0.1.1 the recipe also sets `MIOPEN_DISABLE_USERDB=ON`. MIOpen then keeps
no user Find or performance database and no kernel cache under `$HOME`
(`~/.config/miopen`, `~/.cache/miopen`); every user database skips file I/O.
It still reads its system database from `share/miopen/db` beside the library.
The installed `miopen/config.h` records `MIOPEN_DISABLE_USERDB 1`, and the
extension's configure step requires it. Each process therefore starts as the
qualification did, with an empty user database and cache. The patch
convolution keeps MIOpen's Find result per tile count for the life of its
handle, so Find runs once per tile count. The flag changes the MIOpen store
path, which requires a full MIOpen/CK rebuild and new qualification evidence.
That evidence was recorded for 0.1.1: with MIOpen logging on, one process ran
Find once for each of 2, 11 and 7 tiles across eight convolutions, and the 52
source-MIOpen Vision stages match the unchanged references bit for bit. No
run wrote under `$HOME/.config/miopen` or `$HOME/.cache/miopen`. MIOpen still
creates empty lock files in `$TMPDIR/miopen-lockfiles` (`/tmp` by default).

At the pinned commit (and upstream develop) `MIOPEN_DISABLE_USERDB=ON` does not
compile: `MultiFileDb` drops its `_user` member but still calls it, and the user
Find-db record constructs a `RamDb` from a `DbKinds` alone.
`miopen-disable-userdb.patch` keeps `_user`, whose databases latch MIOpen's own
`IsUserDbDisabled()` switch (true under this option) and skip all file I/O, and
gives the user Find-db record no database, so each Find regenerates.

When qualifying another MIOpen build that keeps user databases, such as the
Torch reference's, set its documented `MIOPEN_CUSTOM_CACHE_DIR` and
`MIOPEN_USER_DB_PATH` to fresh evidence directories; the 0.1.0 source MIOpen
qualification did this. It avoids accidentally validating a kernel or Find
record cached by a local wheel control. Keep the package's system performance
data enabled. Do not delete or change the live user's cache.

`flake.nix` also declares the tokenizer's Rust toolchain. Gufo's SDK records
its C/C++/HIP compilers but no Rust toolchain, so `rustToolchain` evaluates the
pinned Gufo's own `rust-toolchain.toml` (Rust 1.88.0 at 0.40.0) through Gufo's
locked rust-overlay input; `flake.lock` gains no input. A small derivation
writes `granite-rust-toolchain.pc`, whose `prefix` is that toolchain, and the
`dependencies` output joins both. The tokenizer's CMake reads the prefix the
host's `pkg_check_modules` call recorded and searches only its `bin` for Cargo
and rustc. The toolchain is also exposed as `.#rust-toolchain`.

Public CPU tests and runner probes require the full pinned Gufo 0.40 source
with `BUILD_TESTING=ON`; the installed SDK forcibly disables test targets. See
[the batch-probe build instructions](../docs/INTEGRATED-SOURCE-WIDTH8.md#build-and-test-commands).

Recorded source dependency builds ran on `strix-coordinator`, with one Nix
build job and up to twelve compiler jobs after a RAM/disk check. Final native
installation uses a shared CMake compile/link pool of three and Cargo jobs
limited to three. Schedule compilation separately from GPU measurements.
Check free space on `/nix` before each Nix build. Numeric GPU
checks additionally require an idle Gufo `/running` response, the team GPU
lease, and the target's `runtime-test --allow-gpu /dev/dri/renderD128` isolation.
