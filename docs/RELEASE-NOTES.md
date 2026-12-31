# Release notes 0.1.5

- Add `benchmarks.json` files for both models (`docs/docling/` and
  `docs/vision/`) measured on Gufo 0.46.0, so the registry can list the
  release. No code change since 0.1.4: the production sources and the API
  floor `>= 0.3.111` are unchanged.

# Release notes 0.1.4

- Declare only the API floor, `>= 0.3.111`, so later Gufo revisions accept
  the extension. No code change. The sources include Gufo experimental
  headers, which Gufo may change; a later release then fixes the build.

# Release notes 0.1.3

- Restrict the extension to Gufo API 0.3.111 and pin the flake and serving
  checks to `1669d55c`. Both experimental headers still provide required
  memory admission and session allocation functions.
- Declare the HIP runtime and hipBLASLt dependencies and initialize the
  additional SDK fields explicitly with their previous defaults.
- Keep the original IBM checkpoints, inference math and cache policy.
  See [verification](STATUS.md#release-013) for scope and results.

# Release notes 0.1.2

This release returns MIOpen to the build of 0.1.0 and keeps every other
change of 0.1.1. Model arithmetic, weights, model pins, the tokenizer crate
and `Cargo.lock` are unchanged.

- 0.1.1 built MIOpen with `MIOPEN_DISABLE_USERDB=ON` because the review of
  0.1.0 noted that MIOpen keeps files under `$HOME`. That note was a
  disclosure, not a request, and the option cost more than it saved. At the
  pinned MIOpen commit it needed a two-header source patch to compile. And
  every server process started with a cold MIOpen: its first Vision request
  took about 3.25 s instead of about 0.30 s with a warm user database. ROCm's
  comgr wrote `~/.cache/comgr` either way.
- `nix/miopen-source.nix` is again 0.1.0's recipe, byte for byte, so
  `granite-miopen` is 0.1.0's store path. `nix/miopen-disable-userdb.patch`
  and configure's check of `miopen/config.h` are removed. MIOpen's source is
  not patched.
- MIOpen keeps its default user databases: the Find database in
  `~/.config/miopen` and the kernel cache in `~/.cache/miopen`. The
  [README](../README.md#install-into-an-existing-gufo) documents these files,
  comgr's `~/.cache/comgr`, and the variables that move or disable them:
  `MIOPEN_USER_DB_PATH`, `MIOPEN_CUSTOM_CACHE_DIR`, `MIOPEN_DISABLE_CACHE`,
  `AMD_COMGR_CACHE_DIR` and `AMD_COMGR_CACHE`. The extension sets none of
  them.
- The patch convolution still keeps MIOpen's Find result per tile count for
  the life of its handle; its source changes only in comments.
- Unchanged from 0.1.1: the versioned `<gufo/ext/image.hpp>` and
  `gufo_ext_core` instead of the Qwen family, the `granite-rust-toolchain`
  module, and the configure checks of the toolchain, prepared crates and
  native packages.

## Verification of 0.1.2

Source revision `01c9919` was built and tested on 2026-12-09 on
strix-coordinator (gfx1151) with Gufo 0.40.0, each run with a private `HOME`
and `TMPDIR`. Later commits add only evidence files and documentation.
[Status](STATUS.md#release-012-re-verification) gives the commands, store
paths and hashes.

- Build: `nix build .#dependencies .#modules .#default` against the exact
  0.40.0 SDK exits 0 and reuses 0.1.0's MIOpen output without rebuilding it;
  its `config.h` records `MIOPEN_DISABLE_USERDB 0`. The module SHA-256 is
  `0728083a…`, the installed source digest `cf7eb9e1…`.
- Configure: five broken setups stop at configure with the intended message:
  no toolchain module, no `cargo` in its prefix, unprepared crates, MIOpen
  10.1 and AOTriton without its images. Installs with the vendored crates,
  with `cargo fetch --locked` and with the 0.1.0 MIOpen named directly
  succeed.
- Tests: the in-tree `BUILD_TESTING=ON` build passes, and so do the three CPU
  CTests (zero skips) and the four GPU CTests.
- Patch convolution: in one process with a fresh `HOME`, MIOpen searched once
  per tile count (2, 11 and 7) for eight convolutions. A second process with
  the same `HOME` found all three in its user Find database and searched
  none. Outputs are identical in both and equal their teachers.
- Source MIOpen: 4 Vision cases, 52 stages and 85,004,288 BF16 values match
  the unchanged references, with zero mismatches. The native metadata equals
  0.1.0's again, including the portrait case's patch workspace.
- Complete generation: all seven Vision cases (8,303 input IDs, 8,966
  generated IDs, seven EOS) and all five Docling pages in AR and MTP match
  their teachers. MTP draft acceptance is unchanged.
- HTTP: all 63 checks pass, and their completion hashes equal 0.1.0's and
  0.1.1's.
- First Vision request at 2 tiles: 3.25 s with a fresh `HOME`, 0.30 s in a
  second server with the same `HOME`, as for 0.1.0 (3.27 s and 0.30 s);
  0.1.1 took 3.25 s and 3.27 s. Single measurements, not a benchmark.
- Files: a Vision process with a fresh `HOME` wrote MIOpen's Find database
  (at most 1,015 bytes, plus a 16-byte `.time` file), its 118,784-byte kernel
  cache and about 583 MB of comgr cache; a second process left the MIOpen
  files byte-identical. Docling wrote only about 21 MB of comgr cache. MIOpen
  also created two or three empty lock files in `$TMPDIR/miopen-lockfiles` per
  Vision process, none for Docling.
- Gufo 0.41.0: the modules build with its SDK and Rust 1.100.1. They were
  built only, never run.
- Not re-run: the C8 benchmarks, the memory diagnostics, model installation,
  the CPU operator comparison, the decode probe and the final Git-URL
  installation at a release commit. The 0.1.0 results below keep their
  provenance.

# Release notes 0.1.1

0.1.2 reverted this release's MIOpen change (`MIOPEN_DISABLE_USERDB=ON`, the
header patch and its configure check); see above. The rest of 0.1.1 is
current.

This release answers the registry review of 0.1.0
([gufo-org/gufo-extension#48](https://github.com/gufo-org/gufo-extension/pull/48)).
Model arithmetic, weights, model pins, the tokenizer crate and `Cargo.lock`
are unchanged.

- The sources include no `families/` header and no longer link
  `gufo::qwen_family`. Image decoding uses `gufo::core::DecodeImage` from the
  versioned `<gufo/ext/image.hpp>`, implemented by `gufo_ext_core`.
- Two experimental headers remain, `state_memory.hpp` and
  `admission_query.hpp`; [Gufo compatibility](../README.md#gufo-compatibility)
  explains what each supplies. `api_version` stays `>= 0.3.65`, a floor
  ([gufo-org/gufo-extension#56](https://github.com/gufo-org/gufo-extension/issues/56)).
- The Rust toolchain is declared as the pkg-config module
  `granite-rust-toolchain`. The flake builds it from the pinned Gufo's own
  `rust-toolchain.toml` (Rust 1.88.0 for Gufo 0.40.0). Gufo's SDK provides no
  Rust toolchain, and configure searches only that module's prefix.
- Configure fails early, reading files only, when the Rust toolchain is
  missing; when crates.io packages are not prepared for `cargo --frozen` and
  no Cargo source replacement is configured; when AOTriton or MIOpen is not
  0.14.50 or 3.6.1 or lacks a header, a `runtime_libraries` entry or its
  `install_data`; and when MIOpen was built without `MIOPEN_DISABLE_USERDB`.
- MIOpen is built with `MIOPEN_DISABLE_USERDB=ON` and keeps no Find database,
  performance database or kernel cache under `$HOME`. The patch convolution
  keeps the Find result per tile count for the life of its handle, so a
  server process compiles and selects those kernels once per tile count.
- At the pinned MIOpen commit, and on upstream develop, that option does not
  compile. `nix/miopen-disable-userdb.patch` changes two MIOpen headers:
  `db.hpp` keeps the user database member, whose file I/O MIOpen's own
  `IsUserDbDisabled()` switch then skips, and `find_db.hpp` gives the user
  Find record no database, so Find regenerates.
- New reviewable surface: configure reads `CARGO_HOME`, `HOME`,
  `CARGO_SOURCE_CRATES_IO_REPLACE_WITH` and Cargo config files. Shipped C++
  gains no environment reads, process launches or network access.

## Verification of 0.1.1

Source revision `215e968` was built and tested on 2026-12-09 on
strix-coordinator (gfx1151) with Gufo 0.40.0. Later 0.1.1 commits, through
`0d8dac8`, add only evidence files and documentation.
[Status](STATUS.md#release-011-re-verification) gives the commands, store
paths and hashes.

- Build: `nix build .#dependencies .#modules .#default` against the exact
  0.40.0 SDK exits 0. The module SHA-256 is `e80edf99…`, the installed source
  digest `7e86afa6…`. Configure uses Rust 1.88.0, the same store path as
  Gufo 0.40.0's own build, and MIOpen's `config.h` records
  `MIOPEN_DISABLE_USERDB 1`.
- Configure: six broken setups stop at configure with the intended message:
  no toolchain module, no `cargo` in its prefix, unprepared crates, MIOpen
  10.1, MIOpen without `MIOPEN_DISABLE_USERDB`, and AOTriton without its
  images. Installs with the vendored crates and with `cargo fetch --locked`
  succeed.
- Tests: the in-tree `BUILD_TESTING=ON` build passes. So do the three CPU
  CTests (zero skips) and the four GPU CTests. `DecodeImage` from
  `<gufo/ext/image.hpp>` gives RGB bytes identical to the recorded ones for
  the five qualification pages.
- Patch convolution: one process ran 2, 11, 2 and 7 tiles, serially and then
  batched. MIOpen Find ran once per tile count, three times for eight
  convolutions. All outputs equal their teachers.
- Source MIOpen: 4 Vision cases, 52 stages and 85,004,288 BF16 values match
  the unchanged references, with zero mismatches.
- Complete generation: all seven Vision cases (8,303 input IDs, 8,966
  generated IDs, seven EOS) and all five Docling pages in AR and MTP match
  their teachers. MTP draft acceptance is unchanged.
- HTTP: all 63 checks pass, and their completion hashes equal 0.1.0's.
- Gufo 0.41.0: the modules build with its SDK and Rust 1.100.1. They were
  built only, never run.

Costs and limits:

- Each process now starts with a cold MIOpen. The first Vision request takes
  about 3.25 s instead of about 0.30 s with 0.1.0's warm user database, and
  each further new tile count costs about 70-115 ms more. That equals 0.1.0
  with a cold database, and repeats are unchanged. These are single
  measurements, not a benchmark.
- MIOpen wrote nothing under `$HOME`. ROCm's comgr still keeps its own cache
  in `~/.cache/comgr`, as in 0.1.0: about 580 MB after a Vision process.
  MIOpen also still creates empty lock files in `$TMPDIR/miopen-lockfiles`.
- Not re-run: the C8 benchmarks, the memory diagnostics, model installation
  and the final Git-URL installation at the release commit. The 0.1.0
  results below keep their provenance and do not bind 0.1.1.

# Release notes 0.1.0

Native Gufo extensions for **Granite Docling V2 2B** and **Granite Vision 5.0
4B**, using the original IBM BF16 checkpoints. Docling supports its three
trained MTP heads with target verification. Vision uses ordinary autoregressive
generation. Both run through Gufo's native C++/HIP extension and cache APIs.

The source targets Gufo 0.40.0. Its source-only build, all 63 affected
HTTP checks and completed native full-page AR/MTP measurements pass their
recorded output and lifecycle guards. Difficult-page C1 timings and four
separate memory diagnostics are complete. Historical 0.39 capacity controls
retain their original labels. These are prepared release notes: publication
and final distribution verification are established by the tagged release
and its attached `installation-verification.json`, not by this source text.

## Precision and the larger-memory option

BF16 is the original 16-bit bfloat16 format; these native paths apply no 4-bit
weight quantization. The retained Vision Loom control uses Q4_K_M mixed,
approximately 4-bit language weights and an F16 projector. Both Vision formats
come from the same **4B checkpoint with the same parameter count**. BF16 stores
more bits per weight and needs more weight memory. Whole-process memory also
includes the vision projector, KV state, scratch and runtime reservations, so
the measured cost must accompany the speed result.

The selected difficult p3 case supports offering BF16 when its memory cost is
acceptable. It does not establish a universal precision winner. The retained
overnight **Docling was already BF16**; its known extraction errors are not
evidence of Q4 effects.

Docling also supplies a counterexample to treating reference fidelity as
source accuracy: on p5, the legacy BF16 batch 8 output preserves square
brackets around one error vector, while the BF16 batch 1 teacher and matching
native output use round parentheses. Both score zero under the partial cell
metric, which does not grade the equation's delimiters. This is one selected
formatting difference at the same precision, not a mathematical-value gain.
[Reviewed symbol evidence](../reports/p5-delimiter-review.json).

## Difficult-page quality, with limitations retained

The current p3 comparison uses the same triangular-table crop and official
`tables_html` user task. The unchanged keyed-cell scorer, with a cell-preserving
HTML-to-GFM projection, reports:

| Vision p3 keyed positions | Loom 0.3 Q4_K_M/F16 | Original Vision BF16, matched by native Gufo |
| --- | ---: | ---: |
| Invented values in 67 source blanks | 67 | 0 |
| Discrepancies in 141 printed cells | 9 | 1 |
| Total discrepancies across 208 keyed positions | 76 | 1 |

Concrete reviewed cells show both the improvement and the remaining failure:

| p3 source location | Printed value | Q4 output | BF16 output |
| --- | --- | --- | --- |
| Variable 1, correlation column 2 | blank | `1` | blank |
| Variable 3, correlation column 1 | `0.29` | `−0.29` | `0.29` |
| Variable 12, diagonal column 12 | `1` | `0` | blank |

Both pipelines still fail that last cell. On current p1 and p4 tasks, both score
zero keyed-cell discrepancies. The historical p1 doubled digit and missing
second p4 panel are also fixed by the improved Q4 crop/task workflow; those
improvements cannot be credited to BF16 precision.

These are deliberately selected problem pages and a partial metric. It does
not grade all labels, captions, structure or omissions; raw HTML serialization
differences can change its score. Blank-cell insertions are included among
discrepancies, so dividing 76 by the 141 nonempty cells would not give an accuracy
percentage. Docling BF16 also retains two known insertions in source blanks.

The official Loom package deliberately follows llama.cpp framing: eight
user-prefix spaces contribute token `260` before the image. Runtime, image
preprocessing and projector precision also differ from HF. Adding token 260 to
BF16 preserves all 1,757 generated IDs/EOS; removing the spaces from Q4 preserves
its complete output bytes. This specific token difference explains none of the
observed p3 gap. The remaining pipeline differences prevent isolated
quantization causality. [Reviewed examples and provenance](../reports/quality-evidence.json)
retain the original evidence checksums and workflow scope.

## Completed speed and fidelity measurements

The current 0.40 native runs match every measured BF16 reference output hash
with actual stop below the 16,384-token ceiling. Earlier 0.39 proofs retain
their complete input/generated-ID comparisons through EOS on five Docling
pages in AR/MTP and seven Vision table/chart tasks. Matching a teacher preserves
its behavior; the partial source-quality findings above are a different test.

Bulk runs use the same fixed eight-request corpus per model, one excluded
full warmup and three measured cycles, context 32,768 and cache off. C4 cycle
times sum both four-request groups. Throughput divides the total completed
requests by the total measured cycle time.

| Pipeline | Format | Workload | Median cycle | Requests/hour | BF16 reference hashes |
| --- | --- | --- | ---: | ---: | ---: |
| Native Docling AR, capacity 8 | BF16 | C8 | 103.89 s | 277.24 | 24/24 |
| Native Docling MTP, serial execution | BF16 | C8 | 188.59 s | 152.70 | 24/24 |
| Retained Transformers Docling | BF16 | B8 | 104.21 s | 276.37 | 21/24 |
| Native Vision AR, capacity 8 | BF16 | C8 | 132.16 s | 217.91 | 24/24 |
| Gufo 0.40 / Loom 0.3, configured sessions 8 | Q4_K_M/F16 | C8 | 44.62 s | 645.34 | 15/24 |
| Standalone Loom 0.3, configured rows 4 | Q4_K_M/F16 | C4 | 59.82 s | 481.30 | 15/24 |
| Standalone Loom 0.2, configured rows 4 | Q4_K_M/F16 | C4 | 59.88 s | 480.86 | 15/24 |

Native and retained BF16 bulk Docling are practically tied. Legacy timing
also includes image decoding and postprocessing; native HTTP timing begins
after request preparation. The retained B8 p5 formatting difference described
above is not a numeric-cell accuracy regression. Loom is faster for Vision
on this workload, with unequal precision, pipeline and capacity details; this
is not a pure engine gain or proof of equal extraction quality. Loom's actual
physical packet width remains unknown.

The difficult-case C1 results retain complete stops and actual zero exits:

| Selected page / pipeline | Format | Median page latency | Quality scope |
| --- | --- | ---: | --- |
| Docling p5, native AR | BF16 | 44.38 s | Exact selected BF16 reference |
| Docling p5, native MTP | BF16 | 28.57 s | Exact same reference; real MTP drafts |
| Docling p5, retained Transformers B1 | BF16 | 50.13 s | Exact full reference IDs and EOS |
| Vision p3, native AR | BF16 | 68.34 s | 1 partial keyed-position discrepancy |
| Vision p3, standalone Loom 0.3 | Q4_K_M/F16 | 24.47 s | 76 partial discrepancies |
| Vision p3, standalone Loom 0.2 | Q4_K_M/F16 | 25.22 s | 76 partial discrepancies |
| Vision p3, Gufo 0.40 / Loom 0.3 | Q4_K_M/F16 | 24.00 s | 76 partial discrepancies |

For p5 C1, MTP lowers latency about 43% versus the retained legacy B1 runner,
with the different timer boundaries disclosed. It accepts 4,185 of 4,536
measured draft tokens. The C8 result is slower than AR, so this is a
workload-dependent acceleration rather than a universal MTP setting.

The current Q4 C1 p3 hashes and Gufo/Loom C8 p3 hashes equal the reviewed
76-discrepancy capture. Both standalone C4 controls have a different output:
their separately retained same-C4 captures match all three measured hashes
and score 77 discrepancies, including 67 invented values in source blanks.
Their C1 score must not be transferred. Different hashes without such scoring
are fidelity differences, not automatic semantic-error counts.

Gufo API completion counts exclude terminating EOS; standalone Loom and the
legacy generated-ID counts include it. Primary cycle/request rates avoid
mistaking that one-token-per-request convention for engine speed. These are
three repetitions on one machine, not a population-wide ranking. The
historical matched BF16 capacity A/B and unchanged primitive limitations are
in [EXPERIMENTS.md](EXPERIMENTS.md) and [BENCHMARKS.md](BENCHMARKS.md).

## Remaining release state and limitations

All reported performance commands and their owned model servers have
recorded zero exits.
The native Vision C8 run retains its credit-interruption monitoring gap;
Gufo/Loom p3 C1 has pre/post-only host samples. The excluded Docling warmup
proof-transfer boundary retains its observed bound, not an invented exact
timestamp or historical checksum. No continuous monitoring claim is made.
An earlier unexplained exit 143 remains unresolved, and the deliberately
cancelled serial baseline remains excluded. See [STATUS.md](STATUS.md).

Four separate memory-v2 diagnostics complete with actual outer/native exits
zero and eight complete stops each. Their device-global HIP request peaks are
25.53 GiB for Docling AR, 26.48 GiB for Docling MTP, 32.61 GiB for Vision BF16
and 30.99 GiB for Gufo/Loom Q4_K_M/F16; idle is 6.38 GiB in every run.
[Ready/peak samples and scope](BENCHMARKS.md#separate-memory-diagnostics) retain
the unchanged 250 ms helper, timingFalse status and MTP host-observation gap.
Runtime allocators and reservations differ, so these are not weight-VRAM
figures or an isolated quantization-memory comparison. The initial pre-startup
Python/glibc–HIP/LLVM ABI failure remains recorded; matching existing Python
3.14.8 resolves it for all four completed v2 runs.

The optional isolated hybrid-MTP source 8d5e2da is CPU-built only. No candidate
GPU probe or HTTP screen was launched; it is unqualified and not adopted.
Every result above belongs to the validated baseline. Final native Git-URL
installation and two installed-artifact image smokes are verified after the
source freeze and recorded in release-attached `installation-verification.json`
bound to the exact tagged commit and artifact identities. This source snapshot
does not claim those checks have already executed. Source/model licensing,
clean tree digest and registry validation remain part of the release process.

## Immutable inputs

- Current Gufo **0.40.0**, 37f2000f4a46aea9a63e481c1fa26c7b014d4f21,
  SDK API **0.3.67**. Historical controls remain Gufo 0.39.0 / API 0.3.65.
- IBM Docling: `1a542535d21bf6cc423f9b0fa96e94641b65217a`; IBM Vision:
  `3f336654d2c97e104c69039dbaa86aad50754069`.
- Reference: Transformers **5.23.0**, Torch **2.13.0+ROCm10.1.0**, tokenizers
  **0.23.1**. Loom **0.3.0** runtime
  `e2c41a720363911c04606ce0f4417e2d55630352`, package
  `83ee802d8f43ee5babdaed291d6781d9cc3babe1`.
- Current native module SHA256:
  2076ca58696d14b0cf38f71fff877b9a3ad6e648cb1eac57491e48ad68918d57.
  Its SDK build ID is
  2cb14fc18dfaf0d91ca4335a6be9393bf9341fc70d7993ce967b7f403a7c2172.
- Working final-bound-queue-partial-v1.json SHA256:
  ea5aa7dff9b8db1833a2a4c647f7ff487037096678ef97c94b70b3d732476cb8.
  It records ten passed jobs (one admission diagnostic and nine performance
  jobs), one preserved memory setup failure and three original unrun memory
  jobs. The four replacement memory-v2 receipts are separately bound by plan
  SHA256 `7b4f952151516e0a93fa4ba0fa433236242ed613751d39532c00927f17da1e67`.
- Original `quality-examples.json` SHA256:
  `5193574420ab62b6d21d86889071412d70725472562fe5fa6b8d1427daa404c9`.
  Original `teacher-quality.json`:
  `7fda4b22642ad81d9cb20b707b7df1d250cb31592cb7add075e1de3715ce90f6`.
  Matched Loom `report.json`:
  `b6cafb23c0ebbcd4da10f64a899d17131582ab5365d58ef5d15a3474c6e914af`.
  Framing `p3-prefix-control-results.json`:
  `1a32bae7257c9bb2a1afeed90396e487790c5e071c950e2449aab2c30f1ac5ff`.

Full images, model outputs and token sequences remain in private evidence
storage. The report exposes only reviewed example cells, aggregate observations
and provenance. Publication and final distribution verification are recorded
by the tagged release and its attached installation receipt.
