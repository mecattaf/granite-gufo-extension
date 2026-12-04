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

The source is pinned to Gufo **0.39.0**, commit
`ca42c1761cc900cd823961e58d9c02ee9bf86133`, extension API **0.3.65**.
Modules must be rebuilt for the exact Gufo SDK/toolchain they load into.
The provider IDs are `granite-docling-v2-2b` and `granite-vision-5-0-4b`;
the served/model ID for Vision retains its dot: `granite-vision-5.0-4b`.

## Build a pinned package

```sh
nix build
./result/bin/gufo diagnose --section extensions --json
./result/bin/gufo serve llm --model /absolute/local/docling-snapshot --context 32768 --speculative mtp
```

This builds the module using Gufo's own installer and exact release SDK. Nix
fetches pinned Cargo sources and hash-pinned AMD distribution wheels for
standalone AOTriton and MIOpen. It extracts native headers/libraries,
`gfx115x` attention images, `gfx1151` convolution kernels and their notices. The result retains the
dependency closure. No host configuration or model weights are changed.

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
# The pinned development shell supplies Cargo; this is the explicit fetch step.
nix develop --command cargo fetch --locked --manifest-path src/granite/tokenizer-rs/Cargo.toml
export PKG_CONFIG_LIBDIR="$PWD/result-dependencies/lib/pkgconfig"
gufo extension install "$PWD" --yes
gufo diagnose --section extensions --json
```

Configure and build use Cargo `--frozen`; they never fetch missing sources.
The SDK provides the exact C/C++/HIP compilers, Rust compiler and archiver.
`granite-aotriton` and `granite-miopen` are the declared pkg-config dependencies;
preserve their libraries, images and databases together. An existing Gufo needs its matching SDK installed.
For a temporary test, set `GUFO_EXTENSIONS_DIR` to a private directory before
installation and every subsequent Gufo command. Gufo's native installer copies
the module shared library; external runtime dependencies must remain installed.

## Model files and independent checks

Acquire weights separately, with the original config, processor, tokenizer and
chat template. The extension reads local files only. The pinned IBM revisions
and architecture contracts are in [MODEL-CONTRACTS.md](docs/MODEL-CONTRACTS.md).
Model weights retain their own license; no weights are bundled here.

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
