# Implementation and qualification status

Main now integrates the combined engine with independent AR batching through
eight rows and pins Gufo 0.40.0. Its exact released SDK/module build and all 63 affected
HTTP serving checks pass, with six clean owned server exits. Complete-page
timings and the remaining distributed-artifact checks are running. Per-model runtime settings
and performance acceptance remain open; no latest-release speed claim is made.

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
  Main now contains the width-8 source. Its 0.40 build and runtime acceptance
  require fresh evidence; the separate width-8 proof below carries no inherited
  performance claim.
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
Measurements above were made on 2026-12-04; they are correctness results, not
end-to-end speed claims.

## Remaining release gates

1. Build the merged source against the exact Gufo 0.40 SDK and qualify the
   released artifact, retaining its source/module identities and affected
   full-ID, HTTP, cache and AR/MTP checks separately from the 0.39 proofs.
2. Select per-model runtime settings using matched latest-release timings;
   retain both completed historical source-candidate proofs independently.
3. Clean installed module/closure and native model-install verification,
   metadata, formatting and focused upstream contract checks.
4. Matched speed/memory tests against the retained Transformers Docling BF16
   and Loom Vision Q4_K_M runners, with precision and task differences stated.
5. Optimization experiments accepted only with retained correctness and
   end-to-end improvements. Publish measured limitations as well as successes.
6. Reviewable source release, source/model licensing, clean tree digest and
   registry validation before requesting public contribution review.
