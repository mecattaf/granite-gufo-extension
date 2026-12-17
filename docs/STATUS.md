# Implementation and qualification status

## Release 0.1.3

On December 17, 2026 the Gufo `1669d55c` SDK (API 0.3.111) built and
loaded both providers offline on Linux gfx1151. Dependencies were Rust
1.100.1, AOTriton 0.14.50 and TheRock MIOpen 3.6.1, using the same
libraries as the academic page service. The flake lock and module
derivation evaluated. The independent source-MIOpen flake build and the
earlier eight-request benchmarks were not repeated.

The model contract, both tokenizer checks on real model directories and
the HIP session test passed in the corresponding in-tree build.

Each request below used the official BF16 weights, HTTP chat completions,
temperature zero, 32,768 context, 4,096 maximum completion tokens, and
`cache_prompt=false`. Each mode started a new server and empty user caches.
All five requests returned HTTP 200, finished with `stop`, and matched the
complete response text recorded for that input and mode on Gufo 0.41.0.
The academic pages and outputs remain private. This comparison checks for changes in
the output. Transcription accuracy is assessed separately below.

| Model | Input and prompt | Completion tokens |
| --- | --- | ---: |
| Docling V2 2B, AR | Page with triangular table, `<doclang>` | 1,030 |
| Docling V2 2B, MTP | Same page, `<doclang>` | 1,030 |
| Vision 5.0 4B | Academic table crop, `<tables_html>` | 855 |
| Vision 5.0 4B | Full page, `<tables_html>` | 572 |
| Vision 5.0 4B | Second table crop, `<tables_html>` | 2,115 |

[Serving checks](../tools/serving_check.py) passed for Docling AR (16),
Docling MTP (17) and Vision (16) with two sessions and 48-token prefixes.
These covered image isolation, sampled and deterministic replay, stream
cancellation, retry, disk restore after restart and server shutdown. The
MTP check exercised draft rejection. The optional conversation and
forced-width checks were not run.

### Academic crops

Six additional requests on three private academic crops returned HTTP
200 and finished with `stop`. The two table prompts ran on identical
input images. Reference grids came from an earlier review against page
images that also used Vision output, so the comparison checks known
failure cases and cannot establish general accuracy. Times are single
HTTP round trips on gfx1151, excluding server startup. The regression
table ran first in each server.

| Crop | Docling MTP `<doclang> [<table>]` | Vision `<tables_html>` |
| --- | ---: | ---: |
| Regression, 10 × 5 including headings | 50/50 cells, 8.8 s | 50/50 cells, 35.2 s |
| Binary sequences, 24 × 4 | 29/96 strings, 12.9 s | 96/96 strings, 110.9 s |

For the first crop we paired estimates with the statistics on the
following row when Vision split them. We decoded HTML entities, removed
whitespace and normalized the minus sign and superscript two. The second
comparison omitted headings and row labels and ignored whitespace. Each
string should contain ten digits. Docling emitted 1,028 digits in total
instead of 960. All 67 mismatches had the wrong length. Check field
widths and leading zeros before accepting such tables and consider
retrying a failed crop with Vision.

On a crop of six numbered equations, Docling MTP with
`<doclang> [<formula>]` returned six separate formulas and all six
numbers. Plain `<doclang>` grouped them together, dropped one equation
number and changed the case of one variable. Both requests took 11 s
and retained the two hats in a previously problematic fraction. Both
also supplied a closing parenthesis absent from the source. When exact
transcription matters, check the rendering against the image even
when generation stops normally.

## Earlier qualification

The 0.1.2 release integrates the combined engine with independent AR batching through
eight rows and targets Gufo 0.40.0. The released SDK/module build, all 63
affected HTTP checks and the completed native full-page AR/MTP measurements
pass their recorded output and lifecycle guards. These results do not make a
universal speed or semantic-accuracy claim. Four separate device-global HIP
memory diagnostics also pass. Final distribution verification is recorded
separately for the exact tagged commit, as described below; this source
snapshot is not evidence of publication. Release 0.1.2 re-ran the build,
tests, output and HTTP checks and measured the first Vision request; see
[Release 0.1.2 re-verification](#release-012-re-verification). The C8
measurements and memory diagnostics are 0.1.0's.

The isolated hybrid-MTP experiment at 8d5e2da was CPU-built only. No candidate
GPU probe or HTTP screen was launched. It is unqualified and not adopted; the
validated baseline remains the measured implementation.

The recorded Gufo 0.39.0 artifacts pass the complete Docling AR/MTP and Vision
generation checks, including the separate width-4 and width-8 serving/cache
gates below. Those historical results retain their exact versions and hashes;
they do not qualify a newly built 0.40 module.

The first local-control dependencies extracted native AMD wheel binaries. The registry's
[review policy](https://github.com/gufo-org/gufo-extension/blob/main/REVIEW.md)
requires reviewable source and prohibits prebuilt libraries and opaque
generated blobs. The release flake now uses pinned source-built replacements;
the wheel-extraction recipes have been removed from the release tree. Both
source libraries pass the unchanged operator and encoder gates in the retained
0.39 qualification. Their evaluated dependency outputs are unchanged by the
0.40 pin; fresh host qualification and matched measurements remain separate.

## Release 0.1.2 re-verification

Release 0.1.2 returns MIOpen to 0.1.0's build; see the
[release notes](RELEASE-NOTES.md#release-notes-012).
`nix/miopen-source.nix` is byte-identical to 0.1.0's (4b52335), so
`granite-miopen` is again 0.1.0's output,
`/nix/store/6vpjlldcjx819pnd4yj9dhjgh0kb5fzy-granite-miopen-source-3.6.1`.
Its `miopen/config.h` records `MIOPEN_DISABLE_USERDB 0`: MIOpen keeps its
default user databases under `$HOME`. The 0.1.1 header patch and the
configure check of `miopen/config.h` are removed. The patch convolution keeps
its per-tile-count Find memo; compared with 0.1.1, its source changes only in
comments. Everything else equals 0.1.1: the versioned image header, the
`granite-rust-toolchain` module and the other configure checks. Model
arithmetic, weights and `Cargo.lock` are unchanged.

The checks in this section ran on 2026-12-09 on strix-coordinator (gfx1151)
against source revision `01c99193f0c9cfa942efc4f3c36c8313aad830ac` and Gufo
0.40.0 (`37f2000f`, SDK build ID `2cb14fc1…`). Later commits add only
evidence files and documentation. Every run used a private `HOME` and
`TMPDIR`. Each GPU proof records what MIOpen and comgr wrote there, and that
the host user's own `~/.config/miopen`, `~/.cache/miopen` and `~/.cache/comgr`
kept the same file count, size and newest modification time through every
GPU step.

Build ([build proof](../tests/fixtures/numeric-qualification/gufo040-build-0.1.2.json)):

- `nix build .#dependencies .#modules .#default` exits 0. It built only those
  three derivations and reused the existing MIOpen and AOTriton outputs. The
  module
  `/nix/store/z56krp8w466a41nr2xav8r91vfd9kkhh-gufo-granite-modules-0.1.2/granite/modules/2cb14fc1….so`
  has SHA-256 `0728083ad81f80a63fa3294e10b04e99915583ce65276366ec5dba65c1632f7c`;
  `ldd` resolves its `libMIOpen.so.1` to the 0.1.0 MIOpen above. Its installed
  source digest,
  `sha256:cf7eb9e166a6ffcee927106df5102f6c3ac87deab39beea34d211fd9acbab7ac`,
  equals the registry tool's digest of a clean checkout of that revision.
  Configure reports Rust 1.88.0 from the same store path as 0.1.1. Granite's
  only compiler warnings are still `-Wmissing-field-initializers` in
  `provider.cpp` and `runner.cpp`.
- With the `.#default` wrapper and a private `HOME`, `gufo --version` reports
  Gufo 0.40.0, extension API 0.3.67 and granite 0.1.2, and `gufo diagnose
  --section extensions` reports both providers available.

Configure checks, each a `gufo extension install` with the 0.40.0 engine and
SDK and a private `GUFO_EXTENSIONS_DIR`, `HOME` and `TMPDIR`:

| Case | Result |
| --- | --- |
| No `granite-rust-toolchain.pc` | Exit 1: `extension granite requires pkg-config module granite-rust-toolchain` |
| Toolchain prefix without `bin/cargo` | Exit 1: `granite: no cargo in <prefix>/bin, the prefix of pkg-config module granite-rust-toolchain` |
| Empty `CARGO_HOME`, no source replacement | Exit 1 at configure, nothing compiled: `granite: 95 crates.io packages locked in Cargo.lock are not prepared ...`, with the `cargo fetch --locked` command |
| `granite-miopen.pc` naming Gufo's stock MIOpen 10.1 | Exit 1: `has version '10.1', not 3.6.1`. The stock package was not built, so only the version check ran |
| AOTriton copy without `lib/aotriton.images` | Exit 1: `missing <prefix>/lib/aotriton.images (install_data lib/aotriton.images)` |
| `granite-miopen.pc` naming the 0.1.0 MIOpen directly | Exit 0, granite 0.1.2 installed. 0.1.1 rejected this package; it is now the declared one |
| The flake's vendored `CARGO_HOME` | Exit 0, granite 0.1.2 installed |
| `CARGO_HOME` from `cargo fetch --locked` | Exit 0, granite 0.1.2 installed |

The private `HOME` stayed empty in the three installs. Their module bytes
differ from the Nix build's, while the installed source digest is the same.

Tests and model outputs, each with its proof:

- The in-tree Gufo 0.40.0 build with `BUILD_TESTING=ON` compiles all six
  granite targets. The CPU tests `granite.model_contract`,
  `granite.tokenizer.docling` and `granite.tokenizer.vision` pass, with 47
  cases per tokenizer and zero skips. The decode probe was built but not
  re-run; its source and the image code are unchanged since 0.1.1's run.
- The GPU run passes all four granite CTests, including `granite.session`
  ([proof](../tests/fixtures/numeric-qualification/gufo040-gpu-ctest-0.1.2.json)).
- Patch convolution memo
  ([proof](../tests/fixtures/vision-qualification/patch-memo-0.1.2.json)):
  as for 0.1.1, one process ran Vision on 2, 11, 2 and 7 tiles serially, then
  the same four batched at physical width 4, with MIOpen logging on. With a
  fresh `HOME`, Granite called MIOpen Find three times (2, 11 and 7 tiles) for
  eight convolutions, and MIOpen ran three searches and recorded them in its
  user Find database. A second process with the same `HOME` still called Find
  once per tile count, but MIOpen found all three records: no search, no
  `Find-db regenerating`, the same `GemmFwdRest` solver and the recorded
  timings. Its MIOpen files kept the same SHA-256. Both processes give
  identical IDs, all four cases match their teachers serially and batched,
  and the log has no `No invoker was registered` error.
- Source-MIOpen Vision stages
  ([proof](../tests/fixtures/vision-qualification/source-miopen-0.1.2.json)):
  as in 0.1.0, `MIOPEN_USER_DB_PATH` and `MIOPEN_CUSTOM_CACHE_DIR` pointed at
  fresh directories shared by the four cases. 4 cases, 52 stages and
  85,004,288 BF16 values match the unchanged references with zero mismatches.
  All four comparison reports are byte-identical to 0.1.0's, and the native
  metadata equals 0.1.0's again. That includes the portrait case's patch
  workspace, 884,736 bytes (0.1.1: 23,887,872). The value is MIOpen's
  workspace-size answer: the warm patch-memo process shows that with Find
  records present MIOpen reports 884,736 bytes for 2, 11 and 7 tiles,
  against 6,193,152 and 26,099,712 bytes cold. Outputs are bit-identical
  either way.
- Vision complete generation
  ([proof](../tests/fixtures/vision-qualification/generation-0.1.2.json)):
  all seven `generation.json` cases match the unchanged teachers, covering
  8,303 input IDs, 8,966 generated IDs and seven EOS tokens.
- Docling complete generation
  ([proof](../tests/fixtures/numeric-qualification/docling-five-pages-complete-ids-0.1.2.json)):
  all five pages match every input, generated and EOS ID in both AR and MTP.
  The MTP draft and accepted counts equal 0.1.0's.
- HTTP ([proof](../tests/fixtures/serving-qualification/gufo040-0.1.2.json)):
  all 63 checks pass, 21 each for Docling AR, Docling MTP and Vision AR, with
  the `.#default` wrapper and the modules above. All six owned server
  lifetimes exit 0, and both AR modes reach physical width 8. The cold,
  unchanged, other-image, after-cancel and disk-restored completion hashes
  equal the 0.1.0 and 0.1.1 reports.

First-request Vision latency
([proof](../tests/fixtures/serving-qualification/vision-first-request-latency-0.1.2.json)):
the same method as for 0.1.1. Each run is one `gufo serve llm` lifetime with
one session and the prompt cache off. It sends 4-token requests at 2, 7, 9, 10
and 11 tiles, each followed by an identical repeat. The second lifetime of
each release reuses the first one's `HOME`. Server time to first token, in ms
rounded to the nearest ms, single measurements; the 0.1.0 and 0.1.1 columns
are copied from the 0.1.1 proof, measured earlier the same day:

| Tiles | 0.1.2, fresh `HOME` | 0.1.2, second lifetime | 0.1.1, fresh `HOME` | 0.1.1, second lifetime | 0.1.0, fresh `HOME` | 0.1.0, second lifetime | Repeat, all runs |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 3253 | 302 | 3246 | 3269 | 3272 | 300 | 143-147 |
| 7 | 503 | 420 | 499 | 500 | 501 | 426 | 415-425 |
| 9 | 703 | 597 | 705 | 704 | 703 | 598 | 591-598 |
| 10 | 718 | 613 | 723 | 719 | 727 | 615 | 605-615 |
| 11 | 865 | 740 | 866 | 859 | 874 | 753 | 725-739 |

0.1.2 behaves like 0.1.0: the first Vision request takes about 3.25 s with a
fresh `HOME` and about 0.30 s once a previous process with the same `HOME`
has filled MIOpen's databases, and each further new tile count is about
80-125 ms faster warm. The 0.1.1 second lifetime had a warm comgr cache but
no MIOpen databases and still took 3.27 s.
Repeat timings agree within 14 ms across all six runs, and the outputs are
identical.

Files written under `$HOME` and `$TMPDIR`, as recorded in the proofs:

- A Vision process with a fresh `HOME` wrote MIOpen's user Find database,
  `.config/miopen/gfx115128.HIP.3_6_1_.ufdb.txt` (404 to 1,015 bytes,
  depending on the tile counts seen) with a 16-byte `.time` file, and its
  kernel cache, `.cache/miopen/3.6.1./gfx1151_20.ukdb` (118,784 bytes). No
  user performance database file was written. A second process with the same
  `HOME` left all three files byte-identical.
- ROCm's code-object compiler (comgr) wrote `.cache/comgr`: 524 files and
  about 583 MB (582,802,404 bytes) after a Vision process with a fresh
  `HOME`, two more files (about 0.1 MB) after a second one. Docling wrote 7
  or 8 files, about 21 MB, and no MIOpen files. The GPU CTests wrote 4 comgr
  files (139 KB).
- Nothing else appeared under `HOME`.
- MIOpen created empty lock files in `$TMPDIR/miopen-lockfiles`: three for a
  Vision process with an empty database (the user performance database, the
  user Find database and an in-memory database), two for a warm one, none
  for Docling. All 22 lock files left in the private `TMPDIR`s have 0 bytes.
- In the source-MIOpen run, `MIOPEN_USER_DB_PATH` and
  `MIOPEN_CUSTOM_CACHE_DIR` moved MIOpen's files out of `HOME`; comgr still
  wrote `HOME/.cache/comgr`. `AMD_COMGR_CACHE_DIR`, `AMD_COMGR_CACHE` and
  `MIOPEN_DISABLE_CACHE` were not exercised.

Not re-run for 0.1.2: the C8 benchmarks, the four memory diagnostics, native
model installation, the CPU operator comparison, the decode probe, and the
final Git-URL installation and installed-artifact smokes at a release commit.
The numbers in [Completed Gufo 0.40 measurements](#completed-gufo-040-measurements)
are 0.1.0's. Against Gufo 0.41.0 (`06aea4c2`), `nix build .#modules
--override-input gufo github:gufo-org/gufo/06aea4c2a05a199eb053e10a14ec6ee4b858673f`
exits 0 for 0.1.2 with that release's SDK and Rust 1.100.1. That module was
built only, never loaded or run.

## Release 0.1.1 re-verification

Superseded for MIOpen by 0.1.2, which returns to 0.1.0's MIOpen recipe and
store path without `MIOPEN_DISABLE_USERDB`, the header patch or its configure
check; see [Release 0.1.2 re-verification](#release-012-re-verification). This
section records 0.1.1 as it was tested.

Release 0.1.1 answers the registry review of 0.1.0; see the
[release notes](RELEASE-NOTES.md#release-notes-011). It builds MIOpen with
`MIOPEN_DISABLE_USERDB=ON`, plus a two-header source patch without which that
option does not compile (`nix/miopen-disable-userdb.patch`). The patch
convolution now keeps MIOpen's Find result per tile count for the life of its
handle. The runner and probes include `<gufo/ext/image.hpp>` instead of the
Qwen family header, the tokenizer builds with the declared
`granite-rust-toolchain`, and configure checks the toolchain, prepared crates
and native packages. Model arithmetic, weights and `Cargo.lock` are unchanged.

These changes alter the MIOpen store path, `patch_convolution.cpp`,
`runner.cpp` and the build inputs, so the 0.1.0 evidence below does not bind
0.1.1. The checks in this section ran on 2026-12-09 on strix-coordinator
(gfx1151) against source revision `215e968824219f94880fd04fde0e5efbab00e03b`
and Gufo 0.40.0 (`37f2000f`, SDK build ID
`2cb14fc18dfaf0d91ca4335a6be9393bf9341fc70d7993ce967b7f403a7c2172`). Later
0.1.1 commits, through `0d8dac8`, add only evidence files and documentation:
no compiled source, build file or Nix recipe changes. The flake's `modules` output depends on the
whole source tree, so its store path still differs at each commit.

Build ([build proof](../tests/fixtures/numeric-qualification/gufo040-build-0.1.1.json)):

- `nix build .#dependencies .#modules .#default` exits 0. The module
  `/nix/store/zlh4jwznn20n7amhasm9pavkcxfwvmlv-gufo-granite-modules-0.1.1/granite/modules/2cb14fc1….so`
  has SHA-256 `e80edf99f8b2453a3b91ed90cee5bdeda56560ae1b1940e4b3a855a299640c12`.
  Its installed source digest,
  `sha256:7e86afa624020e83591c0379cd1258560704f78327576c9bd9e7ee0a807a3dc9`,
  equals the registry tool's digest of a clean checkout of that revision.
  Granite's only compiler warnings are `-Wmissing-field-initializers` in
  `provider.cpp` and `runner.cpp`.
- Configure reports `granite: Rust 1.88.0` from
  `/nix/store/7n7idvsla4z9ix00yj581fy7qy3lpfyi-rust-minimal-1.88.0`, the same
  store path that Gufo 0.40.0's own release build uses.
- `granite-miopen` is
  `/nix/store/j53k3myg0s3kx5lql5vv54hpwhg0rznc-granite-miopen-source-3.6.1`.
  Its `miopen/config.h` records `MIOPEN_DISABLE_USERDB 1` and
  `MIOPEN_DISABLE_SYSDB 0`, and `share/miopen/db` holds 89 files. AOTriton is
  unchanged. Before the patch, the first build failed in MIOpen's `db.hpp`
  (`use of undeclared identifier '_user'`). Upstream develop has the same
  code.

Configure checks, each a `gufo extension install` with the 0.40.0 engine and
SDK and a private `GUFO_EXTENSIONS_DIR` and `HOME`:

| Case | Result |
| --- | --- |
| No `granite-rust-toolchain.pc` | Exit 1: `extension granite requires pkg-config module granite-rust-toolchain` |
| Toolchain prefix without `bin/cargo` | Exit 1: `granite: no cargo in <prefix>/bin, the prefix of pkg-config module granite-rust-toolchain` |
| Empty `CARGO_HOME`, no source replacement | Exit 1 at configure, nothing compiled: `granite: 95 crates.io packages locked in Cargo.lock are not prepared ...`, with the `cargo fetch --locked` command |
| `granite-miopen.pc` naming Gufo's stock MIOpen 10.1 | Exit 1: `has version '10.1', not 3.6.1`. The stock package was not built, so only the version check ran |
| `granite-miopen.pc` naming the 0.1.0 MIOpen (`MIOPEN_DISABLE_USERDB 0`) | Exit 1: `granite-miopen must be built with -DMIOPEN_DISABLE_USERDB=ON` |
| AOTriton copy without `lib/aotriton.images` | Exit 1: `missing <prefix>/lib/aotriton.images (install_data lib/aotriton.images)` |
| The flake's vendored `CARGO_HOME` | Exit 0, granite 0.1.1 installed |
| `CARGO_HOME` from `cargo fetch --locked` | Exit 0, granite 0.1.1 installed |

The private `HOME` stayed empty in the two installs. The installed module
bytes differ between the Nix build and these two installs, while the source
digest is the same.

Tests and model outputs, each with its proof:

- An in-tree Gufo 0.40.0 build with `BUILD_TESTING=ON` compiles all six
  granite targets, including the three probes that now include
  `<gufo/ext/image.hpp>`. The CPU tests `granite.model_contract`,
  `granite.tokenizer.docling` and `granite.tokenizer.vision` pass, with 47
  cases per tokenizer and zero skips. The decode probe turns the five
  qualification pages into RGB bytes whose SHA-256 values equal
  `tests/fixtures/vision-qualification/pages-decoding.json`.
- The GPU run passes all four granite CTests, including `granite.session`
  ([proof](../tests/fixtures/numeric-qualification/gufo040-gpu-ctest-0.1.1.json)).
- Patch convolution memo
  ([proof](../tests/fixtures/vision-qualification/patch-memo-0.1.1.json)):
  one process ran Vision on 2, 11, 2 and 7 tiles serially, then the same four
  batched at physical width 4, with MIOpen logging on. MIOpen Find ran three
  times (2, 11 and 7 tiles) for eight convolutions, with no
  `No invoker was registered` error. Both 2-tile runs give identical IDs.
  All four cases match their teachers serially and batched. The 2-tile and
  11-tile inputs are new, derived from IBM's example chart, with teachers
  captured by the unchanged `tools/reference.py` and the pinned Torch and
  Transformers. The 7-tile case is the chart-CSV reference bound by
  `generation.json`.
- Source-MIOpen Vision stages
  ([proof](../tests/fixtures/vision-qualification/source-miopen-0.1.1.json)),
  against the unchanged 0.1.0 references: 4 cases, 52 stages and 85,004,288
  BF16 values with zero mismatches. All four comparison reports are
  byte-identical to 0.1.0's. One native metadata value differs: the portrait
  case's patch workspace is 23,887,872 bytes, as for the wide case (also 10
  tiles), instead of 884,736. A plausible cause is that in 0.1.0 the cases
  shared one user Find database, but this was not tested.
- Vision complete generation
  ([proof](../tests/fixtures/vision-qualification/generation-0.1.1.json)):
  all seven `generation.json` cases match the unchanged teachers, covering
  8,303 input IDs, 8,966 generated IDs and seven EOS tokens.
- Docling complete generation
  ([proof](../tests/fixtures/numeric-qualification/docling-five-pages-complete-ids-0.1.1.json)):
  all five pages match every input, generated and EOS ID in both AR and MTP.
  The MTP draft and accepted counts equal 0.1.0's.
- HTTP ([proof](../tests/fixtures/serving-qualification/gufo040-0.1.1.json)):
  all 63 checks pass, 21 each for Docling AR, Docling MTP and Vision AR, with
  the `.#default` wrapper and the modules above. All six owned server
  lifetimes exit 0, and both AR modes reach physical width 8. The cold,
  unchanged, other-image, after-cancel and disk-restored completion hashes
  equal the 0.1.0 reports.

First-request Vision latency
([proof](../tests/fixtures/serving-qualification/vision-first-request-latency-0.1.1.json)):
each run is one `gufo serve llm` lifetime with one session and the prompt
cache off. It sends 4-token requests at 2, 7, 9, 10 and 11 tiles, each
followed by an identical repeat. Server time to first token, in ms rounded
to the nearest ms, single measurements:

| Tiles | 0.1.1, fresh `HOME` | 0.1.1, second lifetime | 0.1.0, fresh `HOME` | 0.1.0, warm user database | Repeat, all runs |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 2 | 3246 | 3269 | 3272 | 300 | 143-147 |
| 7 | 499 | 500 | 501 | 426 | 415-425 |
| 9 | 705 | 704 | 703 | 598 | 591-595 |
| 10 | 723 | 719 | 727 | 615 | 605-615 |
| 11 | 866 | 859 | 874 | 753 | 729-739 |

0.1.1 behaves like 0.1.0 with a cold MIOpen database in every process: the
first Vision request costs about 3 s more than 0.1.0 with a warm user
database, and each further new tile count costs about 70-115 ms more. Repeats
and outputs are identical across the runs. The 0.1.0 baseline is a Git
install of 4b52335 (module SHA-256 `619ede53…`), because the 0.1.0 Nix
modules output had been garbage-collected.

Files written outside the model and extension directories:

- MIOpen wrote nothing under `$HOME` in any 0.1.1 run. With a fresh `HOME`,
  0.1.0 wrote `.config/miopen/gfx115128.HIP.3_6_1_.ufdb.txt` (plus `.time`)
  and `.cache/miopen/3.6.1./gfx1151_20.ukdb`.
- ROCm's code-object compiler (comgr) keeps its own cache in
  `~/.cache/comgr`, in 0.1.0 and 0.1.1 alike. A Vision process left about
  525 files and 580 MB there, Docling about 8 files and 21 MB.
- MIOpen still creates empty lock files in `$TMPDIR/miopen-lockfiles`
  (`/tmp` by default). Vision runs created three, one of them for the
  patched, empty-path user database (`d41d8cd98f00b204e9800998ecf8427e_.lock`).
  Docling created none.

Not re-run for 0.1.1: the C8 benchmarks, the four memory diagnostics, native
model installation, the CPU operator comparison, and the final Git-URL
installation and installed-artifact smokes at the release commit. The
numbers in [Completed Gufo 0.40 measurements](#completed-gufo-040-measurements)
are 0.1.0's. Against Gufo 0.41.0 (`06aea4c2`), `nix build .#modules
--override-input gufo github:gufo-org/gufo/06aea4c2a05a199eb053e10a14ec6ee4b858673f`
exits 0 with that release's SDK and Rust 1.100.1. That module was built
only, never loaded or run.

In-tree test builds use Gufo's own development shell
(`nix develop github:gufo-org/gufo/<rev>`) with `PKG_CONFIG_LIBDIR` set to
the `dependencies` output. This flake's `devShells.default` cannot configure
an in-tree Gufo (`Could not find GUFO_XRT_INCLUDE_DIR`): `inputsFrom` does not
carry Gufo's shell variables, such as `XILINX_XRT`. Main 4b52335 has the same
gap.

## Fresh Gufo 0.40 host checks

The source-only package builds against the exact released SDK. Its 28 model
production files match the qualified width8 source; AOTriton, MIOpen and the
compiler profile remain unchanged. The new host passes 21 HTTP checks in each
of Docling AR, Docling MTP and Vision AR: sampled JSON/seed replay, independent
image sessions, real cancellation/retry, six-turn stop boundaries and whole
prompt RAM/disk restore. Both AR modes select physical width8; MTP keeps its
independent serial execution and real draft rejection. All six native server
lifetimes and three outer commands exit zero. The same six greedy Docling
turns match between AR and MTP in both repetitions. Semantic fact recall is
not inferred from replay fidelity.

These are prefix/serving results, not full-page quality or speed measurements.
The current proofs are [build metadata](../tests/fixtures/numeric-qualification/gufo040-build.json)
and [HTTP conformance](../tests/fixtures/serving-qualification/gufo040.json).
Historical 0.39 references below retain their original scope.

The three unchanged CPU tokenizer/model-contract tests also pass on 0.40,
with original model inputs and zero skips. Their test targets do not link the
runner; [the component proof](../tests/fixtures/numeric-qualification/gufo040-cpu-components.json)
records the executed source and 17 identical inputs. This carries component
results to the corresponding baseline source, without qualifying the hybrid
runner or claiming execution of its baseline module.

## Completed Gufo 0.40 measurements

The three native C8 runs use the same fixed eight-request corpora, one full
warmup and three measured cycles, original BF16 weights, output limit 16,384,
context 32,768 and cache off. Each mode matches all 24 measured full-reference
output hashes with actual stop below the limit; warmup outputs match too.
All three timed commands and owned model servers exit zero.

| Native mode | Median eight-request cycle | Completed requests/hour |
| --- | ---: | ---: |
| Docling AR, physical capacity 8 | 103.89 s | 277.24 |
| Docling MTP, observed serial execution | 188.59 s | 152.70 |
| Vision AR, physical capacity 8 | 132.16 s | 217.91 |

The retained Transformers Docling B8 control is about 276.37 requests/hour,
so native bulk Docling is practically tied. Its timer also includes image
decoding and legacy postprocessing, whereas the HTTP timer starts after
request preparation. This is a practical pipeline comparison, not an isolated
engine gain.

On the selected p5 C1 workload, native AR measures 44.38 s, native MTP 28.57 s
and the retained BF16 Transformers B1 control 50.13 s (medians of three calls).
MTP reduces latency by about 43% versus that legacy control, with the timer
boundary difference retained. All four warmup/measured outputs match their
full references. MTP proposals are genuinely exercised: 4,185 of 4,536
measured draft tokens are accepted. This supports MTP for this C1 latency
case; it does not make MTP the best setting for the measured C8 workload.

For Vision, Gufo 0.40 with Loom 0.3 completes the eight-request corpus in
44.62 s at 645.34 requests/hour using Q4_K_M language weights and an F16
projector. The native BF16 path is slower on this workload. At C1 on p3,
native BF16 measures 68.34 s; standalone Loom 0.3, standalone Loom 0.2 and
Gufo/Loom 0.3 measure 24.47 s, 25.22 s and 24.00 s respectively. The current
C1 Q4 hashes match the reviewed capture with 76 partial keyed-position
discrepancies, versus 1 for BF16. Both standalone C4 controls have a separate
matching capture with 77 discrepancies; their C1 score must not be reused.
These are partial selected-case findings, not accuracy percentages or
isolated quantization causality. Actual Loom physical packet width remains
unknown.

The final bound-queue index records ten passing jobs: one admission
diagnostic and nine performance jobs. The three native C8 runs above are
separate. The first memory attempt failed before server startup because the
sampler's inherited Python loader used glibc 2.42 while HIP/LLVM needs 2.44.
The retained failure is resolved for the four memory-v2 runs by using the
matching, already-realized Python 3.14.8, after a GPU-denied CDLL-load smoke.
The native 250 ms HIP helper is unchanged. All four diagnostics complete with
actual outer/native exits zero and eight complete stops, with prompt cache off.
Device-global request peaks are 25.53 GiB for Docling AR, 26.48 GiB for Docling
MTP, 32.61 GiB for Vision BF16 and 30.99 GiB for Gufo/Loom Q4_K_M/F16. Each
starts from 6.38 GiB idle. See [the ready/peak table and scope](BENCHMARKS.md#separate-memory-diagnostics).
These are device-global HIP total-minus-free samples, not weight VRAM, process
RSS or Torch allocator peaks; runtime allocators and reservations differ.

Monitoring limitations are retained. The Vision C8 run has a manual-sampling
gap during a credit interruption; its three cycles remain individually
recorded, all outputs match, and actual outer/native exits are zero, but
continuous quiet is not claimed. The MTP memory diagnostic has quiet
pre/post checks but no intervening host samples; its observation gap is
retained, with no continuous-monitoring claim. Gufo/Loom p3 C1 has only pre/post
host samples. A proof transfer ended during the excluded Docling warmup before an
observation of zero completed rounds; its exact end timestamp and a historical
raw-report checksum were not captured. The phase ordering and actual observed
bound are retained without invented evidence. These records are distinct from
the deliberately cancelled serial baseline and the older unexplained 143.

Compact working provenance: final-bound-queue-partial-v1.json, SHA256
ea5aa7dff9b8db1833a2a4c647f7ff487037096678ef97c94b70b3d732476cb8,
under /tmp/gufo-ibm-benchmark-run. It binds actual exits and output-specific
quality captures; raw paper content and token sequences remain private.
The [benchmark details](BENCHMARKS.md) retain separate current and historical
labels. See [release notes](RELEASE-NOTES.md) for the current summary.

## Fixed targets

- Current target: Gufo v0.40.0,
  `37f2000f4a46aea9a63e481c1fa26c7b014d4f21`, runtime extension API 0.3.67.
  The manifest's minimum source API remains 0.3.65. Historical host proofs use
  Gufo v0.39.0, `ca42c1761cc900cd823961e58d9c02ee9bf86133`.
- Granite Docling V2 2B, IBM revision
  `1a542535d21bf6cc423f9b0fa96e94641b65217a`, original BF16 weights and three
  trained MTP heads.
- Granite Vision 5.0 4B, IBM revision
  `3f336654d2c97e104c69039dbaa86aad50754069`, original BF16 weights. This
  checkpoint contains no MTP heads.
- Reference: Transformers 5.23.0, torch 2.13.0+ROCm10.1.0, tokenizers 0.23.1.
- Hardware: Strix Halo gfx1151. All compilation and model execution happen
  on strix-coordinator; the NAS holds source and harness sessions.

## Retained qualification evidence

Host results here belong to the recorded Gufo 0.39.0 artifacts. Independent
CPU references and numerical fixtures remain unchanged. Current 0.40 build,
conformance and timing results must be recorded separately.

- CPU tokenizer: 47 independent cases pass for each model, using its original
  tokenizer: 20 encoding/decoding cases and 27 templates. Both the native Rust
  ABI and production C++ wrapper pass.
- CPU images: 40 exact preprocessing comparisons pass against pinned
  Transformers: 20 actual-default Torchvision cases and 20 explicit Pillow
  cases, including odd dimensions, extreme aspect ratios and dense 55-tile
  Docling images. Normalized float32 bits, image markers and token counts
  match. These are CPU preprocessing results, not vision-encoder parity.
- Native operators: all 32 independent cases pass their unchanged exact
  numerical comparisons, with equivalent NaNs and signed zeros treated alike, under the
  deployed SDK's default compiler flags. These include native hipBLASLt and
  AOTriton, norms, all 65,536 BF16 activation inputs and RoPE at position
  131,000. Complete historical decoder checks are recorded below.
- Native Docling vision: one-tile and three-tile cases match at all 25 captured
  stages. Odd-size seven-tile and dense 55-tile cases match all four final
  output streams; the dense case compares 115,343,360 BF16 values. Earlier
  patch convolution and LayerNorm failures were retained and corrected.
- Native Vision: a two-tile case matches all 28 captured stages using original
  BF16 weights and the declared native MIOpen/AOTriton packages. Odd 777x601,
  wide 3073x129 and portrait 129x3073 inputs match all eight packed output
  streams exactly (936, 580 and 684 output image tokens respectively).
- Docling complete generation: all ten final gates pass. Each of five original
  pages matches every teacher ID and actual EOS in both AR and MTP: 1,391,
  1,779, 1,031, 991 and 1,900 IDs, totaling 7,092 per mode. Input IDs match too.
  The frozen binary, per-file source hashes, settings and original teacher
  hashes are retained in
  `tests/fixtures/numeric-qualification/docling-five-pages-complete-ids.json`.
  This probe enables logprobs to capture EOS; its timings are correctness
  evidence, not headline speed measurements.
- Three numerical failures were retained and corrected without changing the
  teacher: whole-prompt target prefill replaces 256-token partitions; target
  verification uses canonical Q1/no-bias attention and RMS geometry; RMS uses
  the pinned Torch vector4 reduction and global FP64 `rsqrt` overload before
  rounding the inverse to FP32. The last fix resolves the actual page-5 hard
  row. All 32 real-row RMS replays pass, a small 24-layer trace including all
  1,204,200 FP32 logits is byte-exact, and all 222 page-5 prefill/forced-decode
  artifacts match. See `MODEL-CONTRACTS.md` for the arithmetic contract.
- Vision complete generation: all seven cases pass: five academic table crops
  plus IBM's example chart as CSV and summary. All 8,303 input IDs and 8,966
  generated IDs, including seven actual EOS tokens, exactly match the pinned
  BF16 SDPA batch-1 teacher. The retained proof is
  `tests/fixtures/vision-qualification/generation.json`. These captures use the
  declared native control dependencies; the source-built candidate's separate
  complete-generation proof is recorded below.
- Source-built dependencies: AOTriton retains all 108 required functionals and
  1,784 gfx1151 images with the exact reference key set and launch resources.
  Together with source MIOpen, it passes 32 unchanged operator checks and all
  81 encoder/connector stages across six cases. All 199,659,520 BF16 vision
  values match bit for bit in fresh private MIOpen cache/DB directories.
  Original operator NaN/signed-zero equivalence rules remain unchanged.
  `tests/fixtures/vision-qualification/source-dependencies.json` records pins,
  source/library/probe hashes, cold scratch bounds and comparison hashes.
- Production runner and correctness probe compile against Gufo 0.39.0. Native
  module installation and discovery pass. The source-only Nix baseline closure
  and combined candidate modules build; each retains its own final build proof.
- Final source-built width-4 candidate: all 13 planned gates pass, with native
  and outer exit codes both zero. They cover cache isolation, complete C4 AR
  outputs for both models, all five Docling MTP pages, and the three HTTP
  AR/MTP configurations. All six owned Gufo server lifetimes exit zero.
  The qualified module SHA-256 is
  `e9576ff329f3946632d2aabc99c52fba5d7d5a938d5ddc3638c72d9912d0bd54`;
  the private proof is
  `/tmp/gufo-ibm-optimized-evidence/final-source-qualification.json`.
  This is historical candidate correctness evidence; its baseline control was
  module `4564da6c1a843afa889558890623c9682bb29d8befc60c2cd102174345d2bdb4`.
  Main now contains the width-8 source. Its separate 0.40 build, host and
  complete-output results are recorded above; the 0.39 width-8 proof below
  carries no inherited latest-host claim.
  An earlier unexplained exit 143 remains recorded; no cause or fix is claimed.
  The corresponding HTTP server logs record actual cancelled finishes after
  1 generated token for Docling AR, 5 for Docling MTP with real draft rounds,
  and 1 for Vision AR, below the requested output limits. Exact retries after
  cancellation also pass; this establishes server cancellation beyond a
  client disconnection alone.
- The separate width-8 source candidate passes all nine focused gates. All
  11,293 Docling and 10,115 Vision generated IDs, including EOS and the
  explicit repeated requests, match fresh serial controls and unchanged
  independent teachers. Cache12, C6/C5 prefix checks, p5 MTP and installed-ID
  HTTP8 controls pass. Both AR HTTP configurations actually select width8;
  all native/outer exits and all six owned server exits are zero. The compact
  proof is `tests/fixtures/numeric-qualification/batching-source-width8.json`.
  An investigated manifest-path setup failure before inference is retained.
  This does not establish a performance improvement or resolve the older 143.
- An independent CPU arithmetic comparison is complete, with disclosed
  backend differences. The default pinned CPU operations pass 26/32 checks;
  stable FP64 GELU resolves the CPU oneDNN extreme-value overflow, while two
  D72 attention comparisons still exceed the unchanged BF16 close policy.
  Neither result changes the exact GPU goldens or full-model teachers. See
  [CPU-OPERATOR-COMPARISON.md](CPU-OPERATOR-COMPARISON.md) for all failures,
  policies, source pins and the source-derived CPU diagnostics.
- Native model installation: both registered model IDs install and verify all
  18 locked files using the verified local Hugging Face cache with an
  unreachable network endpoint. No weights were downloaded or original files
  modified. The installed baseline extension and isolated model store are
  recorded in `tests/fixtures/model-install-qualification/native.json`.
- Component-cache test passes target/MTP KV bytes, hidden/frontier bytes,
  counters, piece ordering, incomplete-restore rejection, failure latch,
  repeated restore and mutation guards. The first run exposed a race in the
  test's external default-stream corruption; an explicit test barrier fixes
  that race. The recorded 0.39 Gufo HTTP host passes 17 checks for Docling MTP and
  16 each for Docling AR and Vision AR:
  image generation, exact unchanged-prompt RAM reuse, different-image and
  interleaved request isolation, sampled JSON schema, identical seeded SSE
  and nonstream output, actual draft rejection, cancellation/retry, and
  exact disk restore after a process restart. Six-turn text conversations
  repeat exactly within greedy and seeded sampled modes, with both forced
  token-limit stops and EOS. Docling's six greedy turns match between AR
  and MTP too. Semantic fact recall is not asserted. Image requests use
  64-token prefixes; complete-page serving remains a separate gate.
  Compact reports are in `tests/fixtures/serving-qualification`.
  Startup exposed our missing cache info callback; structured output exposed
  our rejection of server-authored framing suffixes. Both adapter bugs are
  fixed; no host workaround or altered reference was needed.
- CPU model metadata: both original IBM configs pass; 26 incompatible graph
  mutations are rejected explicitly instead of being silently ignored.
  The focused CTest passes in 0.06 seconds.

## Whole-prompt numerical contract

Splitting the first page into 256-token target prefill passes changed the
native output at generated token 215. Whole-prompt target prefill matches
the unchanged batch-1 teacher, so the provider uses Gufo's native
`incremental_prefill=false`, `prefill_alignment=context` and `CanContinue`
contracts. It reuses only the original complete-prompt snapshot on unchanged
retries; longer or edited requests start fresh. This avoids claiming exact
continuation from a different numerical partition.

MTP draft prefill alone uses bounded 256-row commits. Proposals are always
checked against the unchanged target distribution. All five complete-page
AR and MTP gates pass with this implementation. Request cancellation waits
for the current unsplit target pass; HTTP and cache qualification remain
required.

Raw working evidence is retained under `/tmp/gufo-ibm-evidence` on compute.
Small machine-readable CPU results and pinned fixtures are kept in `tests`.
The final evidence must include the exact tested source revision and settings.
Measurements were made on 2026-12-04. Numerical and instrumented-probe
timings remain correctness evidence; only the separately identified complete
request/cycle measurements above are performance results.

## Final distribution verification

The source is frozen before anonymous native Git-URL installation and the two
installed-artifact image smokes. Their outcomes belong in a release-attached
`installation-verification.json`, bound to the exact tagged commit, SDK,
module and dependency identities. This avoids changing the source commit to
claim verification of itself. This source snapshot does not claim those final
checks have already executed; consult the tagged release's attached receipt.

Source/model licensing, clean tree digest and registry validation remain part
of that release process. The optional hybrid-MTP experiment is not adopted;
accepting it would require its own correctness and practical speed evidence.
The completed memory-v2 diagnostics preserve the initial ABI failure and their
actual exit/hash receipts; they authorize no further GPU work.
