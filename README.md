# Granite native extensions for Gufo

Native BF16 inference on Linux x86-64 / AMD Strix Halo (`gfx1151`) for:

| Model | Input and output | Speculation |
| --- | --- | --- |
| IBM Granite Docling V2 2B | Page image to DocLang | Three trained checkpoint MTP heads |
| IBM Granite Vision 5.0 4B | Images, cropped tables and charts to structured text | No trained checkpoint MTP heads |

These are native Gufo text providers with image input. Gufo owns serving,
scheduling, cache retention and memory accounting. The extension owns the
model, image processing, tokenization and execution. There is no Python or
Torch inference dependency. See [current qualification](docs/STATUS.md) before
using the models: a successful build is not a correctness or speed result.

Release 0.1.5 declares extension API **0.3.111** or later, with no upper
bound, and adds benchmark results for the registry. Its production sources
are those of 0.1.3, which was built and checked against
[Gufo 1669d55c](https://github.com/gufo-org/gufo/commit/1669d55ce5bafff8d06dbdddb46647b247c36bf8)
on Linux x86-64, HIP gfx1151. See the
[installation and academic OCR checks](docs/STATUS.md#release-013).
Both providers use the same BF16 weights, tokenizer, kernels and decoding
defaults as 0.1.2. The earlier benchmarks remain measurements of their
original builds.

The provider IDs are `granite-docling-v2-2b` and `granite-vision-5-0-4b`;
the served/model ID for Vision retains its dot: `granite-vision-5.0-4b`.

Use HTTP for image inference on Gufo 0.40.0. That release predates the merged
[CLI image fix #1639](https://github.com/gufo-org/gufo/pull/1639): runner-only
`prompt --image` and the first `chat --image` turn omit the image payload.
Accepting `--image` is therefore not a valid image-inference check on 0.40.
See the [source audit](docs/UPSTREAM-AUDIT.md#runner-cli-image-requests).

## Gufo compatibility

The manifest declares API `>= 0.3.111`, with no upper bound. Later 0.3 Gufo
revisions accept it. Rebuild against the exact SDK of the Gufo executable
that will load the module. Older releases and their tested hosts are listed
below. Two experimental interfaces may change in a later Gufo. If one does,
a later release fixes the build.

The sources include no `families/` header and do not link `gufo::qwen_family`.
Image decoding uses `gufo::core::DecodeImage` from the versioned
`<gufo/ext/image.hpp>`, implemented by `gufo_ext_core`; Granite does all image
preprocessing itself. Exactly two headers without an API promise remain:

- `<gufo/ext/experimental/state_memory.hpp>`, included by
  `src/granite/session.hpp`, provides `mem::SessionState::Create`, `data`,
  `region` and `account`, `Region::Ensure` and `mem::DemandMapped()`. They
  allocate and map the session state declared with the promised
  `<gufo/ext/state.hpp>`; Gufo offers no promised allocator.
- `<gufo/ext/experimental/admission_query.hpp>`, included by
  `src/granite/runner.cpp`, provides `hip::QueryAdmissionMemory()` for the
  runner's `state_capacity_bytes`. Without it the host skips the
  state-capacity admission check.

| Gufo | Commit | Extension API | Granite status |
| --- | --- | --- | --- |
| 0.39.0 | `ca42c1761cc900cd823961e58d9c02ee9bf86133` | 0.3.65 | Historical: the production sources of 0.1.0 were built and qualified; 0.1.1 and 0.1.2 not rebuilt |
| 0.40.0 | `37f2000f4a46aea9a63e481c1fa26c7b014d4f21` | 0.3.67 | Historical. 0.1.2 built with this SDK and re-qualified on gfx1151 ([status](docs/STATUS.md#release-012-re-verification)); the C8 benchmarks and memory diagnostics are 0.1.0's |
| 0.41.0 | `06aea4c2` | 0.3.76 | 0.1.2 SDK build and [native HTTP smoke checks](#native-check-on-the-same-machine) |
| development | `1669d55c` | 0.3.111 | 0.1.3 SDK install and [academic OCR checks](docs/STATUS.md#release-013) |
| 0.46.0 | `bfb658d4` | 0.3.154 | 0.1.5 build, serving and benchmarks ([Docling](docs/docling/BENCHMARKS.md), [Vision](docs/vision/BENCHMARKS.md)); no image checks |

Later 0.3 Gufo revisions are accepted without a new release. The two
experimental headers may change; if one breaks the build, a later release
fixes it.

## Build a pinned package

```sh
nix build
./result/bin/gufo diagnose --section extensions --json
./result/bin/gufo serve llm --model /absolute/local/docling-snapshot --context 32768 --speculative mtp
```

This builds the module using Gufo's own installer and exact pinned SDK. Nix
supplies locked Cargo sources, the pinned Gufo revision's Rust toolchain and
pinned native AOTriton/MIOpen dependencies,
including headers, libraries, `gfx115x` attention images, convolution support
and their notices. The result retains the dependency closure. See
[nix/README.md](nix/README.md) for the numerical-library source pins and build
qualification. No host configuration or model weights are changed.

Both providers recommend greedy decoding; explicit server and request sampling
controls still take precedence. Docling uses MTP when you pass `--speculative
mtp`; Vision uses `--speculative off`. Whole-prompt target prefill preserves the
pinned reference's numerical dispatch. Complete unchanged prompts can be reused;
longer or edited prompts start fresh. See the qualification notes for tested
contexts, cache modes and remaining limits.

## Install into an existing Gufo

Prepare the declared dependencies explicitly before invoking the installer:

```sh
nix build .#dependencies --out-link result-dependencies
# The declared Rust toolchain; this is the explicit fetch step.
PATH="$PWD/result-dependencies/bin:$PATH" \
  cargo fetch --locked --manifest-path src/granite/tokenizer-rs/Cargo.toml
export PKG_CONFIG_LIBDIR="$PWD/result-dependencies/lib/pkgconfig"
gufo extension install "$PWD" --yes
gufo diagnose --section extensions --json
```

Configure and build use Cargo `--frozen`; they never fetch missing sources.
Configure therefore checks, by reading files only, that every crates.io
package locked in `Cargo.lock` is in `$CARGO_HOME/registry` (default
`~/.cargo`). Otherwise it stops before any compile, listing the missing crates
and the `cargo fetch --locked` command. The check is skipped when a Cargo
source replacement is configured, as in the flake's vendored build: a
`replace-with` line in a Cargo config file that Cargo reads from the tokenizer
directory or `$CARGO_HOME`, or `CARGO_SOURCE_CRATES_IO_REPLACE_WITH`.

The SDK records and checks the C/C++/HIP compilers, and the archiver comes
with them. It records no Rust toolchain. Cargo and rustc come only from the
declared pkg-config module `granite-rust-toolchain`, whose prefix must be a
Rust toolchain root containing `bin/cargo` and `bin/rustc`; configure searches
nowhere else. The flake's `dependencies` output builds that module from the
pinned Gufo's own `rust-toolchain.toml` and locked rust-overlay input (Rust
1.100.1 for Gufo 1669d55c).
`granite-aotriton`, `granite-miopen` and `granite-rust-toolchain` are the
declared pkg-config dependencies. The HIP target also links `hip::host`
and `roc::hipblaslt` from the SDK toolchain. The manifest declares their
Nix packages, `rocmPackages.clr` and `rocmPackages.hipblaslt`.
Gufo resolves those modules through pkg-config; the manifest does not install
Nix packages automatically. The flake supplies the dependencies explicitly.
Without Nix, describe a Rust 1.100.1 toolchain with a file named
`granite-rust-toolchain.pc` in a directory on `PKG_CONFIG_LIBDIR`:

```text
prefix=/absolute/path/to/rust-1.100.1
Name: granite-rust-toolchain
Description: Rust toolchain for the Granite tokenizer
Version: 1.100.1
```

Gufo itself reports a missing `.pc` file as `extension granite requires
pkg-config module ...`. Configure then verifies the declared native packages
before compiling: exactly AOTriton 0.14.50 and MIOpen 3.6.1, the headers the
extension includes, every library in the manifest's `runtime_libraries`, and
its `install_data`: the `gfx115x` attention images in `lib/aotriton.images`
and `share/miopen/db` beside the MIOpen library.

Preserve the source-built AOTriton library with `lib/aotriton.images`, and the
MIOpen libraries with `share/miopen/db`. Source MIOpen compiles kernels through
HIPRTC; this package ships no wheel-specific `.kpack` kernel bundle. An existing Gufo needs its matching SDK installed.

Files under `$HOME`: Vision's patch convolution uses the declared
`granite-miopen` with MIOpen's default databases. Besides its installed system
database in `share/miopen/db`, MIOpen keeps a user database directory,
`~/.config/miopen`, and a compiled-kernel cache, `~/.cache/miopen`. The first
Vision request with a new tile count (1 to 11) runs MIOpen's Find for the
patch convolution and compiles its kernels; MIOpen records both there, and
later processes reuse them without searching again. Measured on gfx1151 with
a fresh `HOME`, a Vision process wrote its Find database
`~/.config/miopen/gfx115128.HIP.3_6_1_.ufdb.txt` (at most 1,015 bytes, plus a
16-byte `.time` file) and the 118,784-byte kernel cache
`~/.cache/miopen/3.6.1./gfx1151_20.ukdb`. The first Vision request of a
server took 3.25 s with a fresh `HOME` and 0.30 s in a second server with the
same `HOME`, which left those files unchanged (single measurements at 2
tiles). ROCm's code-object compiler (comgr) keeps its own cache in
`~/.cache/comgr`: 524 files and about 583 MB after a Vision process, about
21 MB after Docling, which writes no MIOpen files. The extension sets no
environment variables and writes none of these files itself. To keep them
elsewhere, start Gufo with MIOpen's `MIOPEN_USER_DB_PATH` and
`MIOPEN_CUSTOM_CACHE_DIR` and comgr's `AMD_COMGR_CACHE_DIR`;
`MIOPEN_DISABLE_CACHE=1` and `AMD_COMGR_CACHE=0` turn the kernel caches off.
The qualification moved MIOpen's files with the first two; the other three
were not tested. MIOpen also creates empty lock files in
`$TMPDIR/miopen-lockfiles`: three in a Vision process with an empty database,
two with a warm one, none in Docling.
For a temporary test, set `GUFO_EXTENSIONS_DIR` to a private directory before
installation and every subsequent Gufo command. Gufo's native installer copies
the module shared library; external runtime dependencies must remain installed.

## Model files and independent checks

After installing the extension, use Gufo's native model installer:

```sh
gufo model install granite-docling-v2-2b
gufo model verify granite-docling-v2-2b
gufo serve llm --model granite-docling-v2-2b --context 32768 --speculative mtp --port 8081
```

For Vision:

```sh
gufo model install granite-vision-5.0-4b
gufo model verify granite-vision-5.0-4b
gufo serve llm --model granite-vision-5.0-4b --context 32768 --speculative off --port 8082
```

Run the serve commands in their own terminals. The model IDs select directory
snapshots containing the original safetensors, config, processor, tokenizer
and chat template. `models.lock.json` pins every downloaded file's size and
SHA-256 at the exact IBM revisions, including Docling's trained MTP weights.
The downloads are approximately 5.38 GB for Docling and 8.00 GB for Vision;
both checkpoints use Apache-2.0. The original model cards are included.
Both native model IDs have passed isolated installation and SHA-256 verification
of all 18 locked files from an existing verified cache, without a network
download or modification of the original model directories.

Gufo stores these files under `$GUFO_MODELS_DIR`, or its normal
`$XDG_DATA_HOME/gufo/models` directory. Its installer resumes interrupted
transfers and reuses matching Hugging Face cache files. The same extension
and model-store environment must be available to the serving command.
Existing local snapshot paths also work with `--model`. Inference reads local
files only; no model weights are bundled with the extension. See
[MODEL-CONTRACTS.md](docs/MODEL-CONTRACTS.md) for the architecture contracts.

## Send an image over HTTP

With the Vision server above running on port 8082, use a cropped table and its
trained task tag:

```sh
base64 -w0 /absolute/path/table-crop.png | jq -Rs '. as $png | {
  model: "granite-vision-5.0-4b",
  messages: [{role: "user", content: [
    {type: "image_url", image_url: {url: ("data:image/png;base64," + $png)}},
    {type: "text", text: "<tables_html>"}
  ]}],
  temperature: 0, max_tokens: 16384, cache_prompt: false
}' | curl -sS http://127.0.0.1:8082/v1/chat/completions \
  -H 'Content-Type: application/json' --data-binary @-
```

For Docling, send a complete page to port 8081, with model
`granite-docling-v2-2b` and text `<doclang>`. Its output is DocLang; conversion
to a document or Markdown is a separate client step. Vision's task tags also
include `<tables_otsl>`, `<chart2csv>` and `<chart2summary>`. A generic whole-page
Markdown request does not reproduce the trained cropped-table task.

For bulk Docling processing, `--sessions 8 --speculative off` uses the measured
eight-row AR path. MTP is selected with `--speculative mtp`; its single-page
latency and bulk throughput are reported separately in
[the benchmarks](docs/BENCHMARKS.md).

### Which process reported the MIOpen error?

Start with the failing operation and the process that loaded MIOpen. Granite
Vision uses [native patch convolution](src/granite/patch_convolution.cpp)
with the [MIOpen build checked by CMake](extension.cmake). A traceback in
Heron during PyTorch batch normalization comes from the Python PDF layout
pipeline. Changing `torch.backends.cudnn.enabled` in Python has no effect on
the native Gufo server.

1. Record the provider, operation, GPU architecture, first compiler error and
   the path of the library loaded by the failing process. On Linux, run
   `grep -i libmiopen /proc/<pid>/maps` with that process's PID while it runs.
2. Repeat the [native image requests](#send-an-image-over-http) with a public
   table crop for Vision and a public page for Docling. Give each server fresh
   directories for `MIOPEN_USER_DB_PATH` and `MIOPEN_CUSTOM_CACHE_DIR` before
   starting it. Keep the existing caches intact. Check the returned table
   and DocLang as well as the HTTP status. Vision may compile kernels on its
   first request.
3. If only Python fails, isolate FP32 batch normalization in the same Python
   environment with the same ROCm libraries and headers. A successful native
   request tests a different operation. Include the small reproducer and
   version information in the report and omit private pages.

On gfx1151, [issue #1](https://github.com/mecattaf/granite-gufo-extension/issues/1)
records a HIPRTC failure compiling `MIOpenBatchNormFwdInferSpatial.cpp`
after Heron's first convolution succeeded. Disabling the backend in that
Python process let one page finish. That check established neither a compiler
fix nor sustained throughput.

#### Reproduce the Python failure without a document

Run the [probe](tools/torch_batch_norm_probe.py) with the same Python,
PyTorch wheel and ROCm headers as the layout pipeline. Each invocation gets
a fresh MIOpen database and kernel cache. Only the control process disables
the PyTorch backend. The operation stays on the GPU in both cases.

```sh
work=$(mktemp -d)
MIOPEN_USER_DB_PATH="$work/control-db" MIOPEN_CUSTOM_CACHE_DIR="$work/control-cache" \
  MIOPEN_FIND_MODE=FAST python3 -u tools/torch_batch_norm_probe.py --control
MIOPEN_USER_DB_PATH="$work/default-db" MIOPEN_CUSTOM_CACHE_DIR="$work/default-cache" \
  MIOPEN_FIND_MODE=FAST python3 -u tools/torch_batch_norm_probe.py
```

On 2026-12-16, a Radeon 8060S (gfx1151), Python 3.13.14 and PyTorch
`2.13.0+rocm10.1.0` (HIP `7.16.26385`) reproduced the failure with a
single FP32 `BatchNorm2d(32)` in evaluation mode on a 1 × 32 × 320 × 320
tensor. Both processes mapped the same TheRock wheel's
`_rocm_sdk_libraries/lib/libMIOpen.so.1`.

- The control matched the CPU reference at `rtol=1e-5`, `atol=1e-6`.
- With the default backend, HIPRTC failed to compile
  `MIOpenBatchNormFwdInferSpatial.cpp`. The first error was
  `include/c++/v1/__type_traits/is_trivially_copyable.h:31:99: error:
  reference to unresolved using declaration` at `std::intmax_t`.
  PyTorch then returned `miopenStatusUnknownError`.

This reproduces the error independently of Gufo, Heron and Docling. The
test cannot distinguish a packaging issue from a compiler or library issue.

#### Keep MIOpen enabled for the affected Python process

For the specific `std::intmax_t` error above, the tested TheRock HIPRTC
accepts a process-local forced include. The [compatibility header](tools/hiprtc_intmax.hpp)
declares the two integer types from the compiler's own type macros in
HIPRTC only. Run this from the checkout using a trusted absolute path
without whitespace. First confirm that the original probe fails as above.

```sh
work=$(mktemp -d)
env MIOPEN_USER_DB_PATH="$work/db" MIOPEN_CUSTOM_CACHE_DIR="$work/cache" \
  MIOPEN_FIND_MODE=FAST HIPRTC_COMPILE_OPTIONS_APPEND="-include$PWD/tools/hiprtc_intmax.hpp" \
  python3 -u tools/torch_batch_norm_probe.py
```

On the same wheel and device, this passed the FP32 comparison with the
backend enabled. With another empty cache and the same option on the
Python layout process, Heron and TableFormer executed on the GPU and
converted one academic page with a 43 × 3 table. Its DocLang validated
and matched the CPU serialization byte for byte. That pipeline used the
PDF text layer with `do_ocr=False`. It is independent of the two native
Granite providers.

The flag affects **all** HIPRTC compilations in the process. Use it only
for an affected Python job, keep its caches separate and retest without it
after upgrades. Leave the Gufo server and global environment unchanged.
This is a workaround for the tested toolchain. It does not repair the
compiler or establish a sustained processing rate.

#### Native check on the same machine

The same day, both BF16 providers returned HTTP 200 on Gufo 0.41.0
with the local SDK rebuild of Granite 0.1.2. Each process started with
a separate empty MIOpen user database and cache. Both mapped the same
TheRock `libMIOpen.so.1` as the Python probe. The release qualification
uses a different, source-built MIOpen.

| Input | Task | Checked output |
| --- | --- | --- |
| Synthetic 640 × 300 table crop | Vision `<tables_html>` | HTML table with columns Fruit and Quantity, Apple 12 and Pear 37 |
| Synthetic 800 × 1000 page | Docling 2B `<doclang>` | DocLang with the heading Fruit inventory, both headers and both rows in order |

Both requests used temperature zero, a 512-token limit and speculative
decoding off. These checks cover one request per provider. They do not
measure throughput or exercise PyTorch batch normalization.

## Independent checks

`tools/reference.py` captures a pinned Transformers 5.23.0 / tokenizers 0.23.1
batch-1 oracle, including input and generated token IDs, EOS, preprocessing
tensors and optional intermediate stages. `--mtp` explicitly requests reference
MTP and fails if that runtime cannot implement it. It does not silently fall
back to ordinary decoding.

`tools/tokenizer_reference.py` uses official HF tokenizers and Python Jinja to
capture independent CPU fixtures; `tools/test_tokenizer.py` checks the native
bridge against them. `tools/preprocessing_oracle.py` checks image processing.
The native CTest targets `granite.tokenizer.docling` and
`granite.tokenizer.vision` also check the public C++ wrapper, including
server-authored structured-output instructions beside image parts. Set
`GUFO_GRANITE_DOCLING_MODEL` and `GUFO_GRANITE_VISION_MODEL` to the corresponding
original model directories when running them; absent model inputs skip with
code 77. `granite.model_contract` requires only the distributed config fixtures.
Tests, model parity, cache behavior and benchmark evidence are described in
[STATUS.md](docs/STATUS.md).

License: Apache-2.0, with dependency provenance in
[THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md). Maintainer: `mecattaf`.
