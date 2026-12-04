# Implementation and qualification status

This is an implementation in progress. It has not yet passed full-model
correctness, serving, cache or performance qualification. No speed claim is
made for the new engines.

Community-release blocker: the first local-control Nix dependencies extract
native AMD wheel binaries. The registry's
[review policy](https://github.com/gufo-org/gufo-extension/blob/main/REVIEW.md)
requires reviewable source and prohibits prebuilt libraries and opaque
generated blobs. Source-built dependency replacements are being prepared and
must be qualified before proposing this extension to the registry.

## Fixed targets

- Gufo v0.39.0, `ca42c1761cc900cd823961e58d9c02ee9bf86133`, extension API 0.3.65.
- Granite Docling V2 2B, IBM revision
  `1a542535d21bf6cc423f9b0fa96e94641b65217a`, original BF16 weights and three
  trained MTP heads.
- Granite Vision 5.0 4B, IBM revision
  `3f336654d2c97e104c69039dbaa86aad50754069`, original BF16 weights. This
  checkpoint contains no MTP heads.
- Reference: Transformers 5.23.0, torch 2.13.0+ROCm10.1.0, tokenizers 0.23.1.
- Hardware: Strix Halo gfx1151. All compilation and model execution happen
  on strix-coordinator; the NAS holds source and harness sessions.

## Evidence so far

- CPU tokenizer: 47 independent cases pass for each model, using its original
  tokenizer: 20 encoding/decoding cases and 27 templates. Both the native Rust
  ABI and production C++ wrapper pass.
- CPU images: 40 exact preprocessing comparisons pass against pinned
  Transformers: 20 actual-default Torchvision cases and 20 explicit Pillow
  cases, including odd dimensions, extreme aspect ratios and dense 55-tile
  Docling images. Normalized float32 bits, image markers and token counts
  match. These are CPU preprocessing results, not vision-encoder parity.
- Native operators: all 32 independent cases match byte for byte with the
  deployed SDK's default compiler flags. These include native hipBLASLt and
  AOTriton, norms, all 65,536 BF16 activation inputs and RoPE at position
  131,000. Full-decoder attention dispatch is still being qualified.
- Native Docling vision: one-tile and three-tile cases match at all 25 captured
  stages. Odd-size seven-tile and dense 55-tile cases match all four final
  output streams; the dense case compares 115,343,360 BF16 values. Earlier
  patch convolution and LayerNorm failures were retained and corrected.
- Native Vision: a two-tile case matches all 28 captured stages using original
  BF16 weights and the declared native MIOpen/AOTriton packages. Odd 777x601,
  wide 3073x129 and portrait 129x3073 inputs match all eight packed output
  streams exactly (936, 580 and 684 output image tokens respectively).
- Docling text: the short 14-token probe matches reference autoregressive and
  MTP output IDs; native MTP accepts 9 of 12 offered drafts. The first complete
  paper page now matches all 1,391 original teacher output IDs including EOS,
  in both native AR and MTP. MTP accepts 1,018 of 1,116 proposals. The frozen
  five-page sweep passes AR on pages 1-4 and MTP on pages 1, 3 and 4. Page 2 MTP
  differs at one bounding-box token; target-only Q1/no-bias attention corrects
  that difference against the unchanged teacher. That new variant still needs
  the other gates. Page 5 AR/MTP first diverge at token 993 and are not
  qualified. Its actual RGB, all 5,505,024 preprocessing floats and all
  14,680,064 vision output values match exactly, isolating the remaining
  difference downstream. A small text-only trace reproduces an RMSNorm
  discrepancy at block 13: 16 of 18,432 outputs differ on identical real inputs
  and weights. That reduction is being corrected; no teacher or assertion was
  changed.
- Production runner and correctness probe compile against Gufo 0.39.0. Native
  module installation and discovery pass. The Nix wrapper closure builds;
  its final rebuild after integration remains required.
- Component-cache test passes target/MTP KV bytes, hidden/frontier bytes,
  counters, piece ordering, incomplete-restore rejection, failure latch,
  repeated restore and mutation guards. The first run exposed a race in the
  test's external default-stream corruption; an explicit test barrier fixes
  that race. Actual generated continuation with MTP and checkpoint reuse is
  still unqualified.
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
checked against the unchanged target distribution. The complete first-page
AR and MTP gate passes with this implementation. Request cancellation waits
for the current unsplit target pass; HTTP and cache qualification remain
required.

Raw working evidence is retained under `/tmp/gufo-ibm-evidence` on compute.
Small machine-readable CPU results and pinned fixtures are kept in `tests`.
The final evidence must include the exact tested source revision and settings.
Measurements above were made on 2026-12-04; they are correctness results, not
end-to-end speed claims.

## Gates still required

1. Independent vision/projector/decoder and MTP checks on original weights.
2. Greedy generated token IDs, including EOS, equal the pinned batch-1
   Transformers reference on a fixed paper page/crop set, MTP on and off.
3. MTP rejection/rollback, sampled distribution correction and seeded replay.
4. Gufo HTTP streaming, structured output, cancellation, interleaving and
   isolation, plus MTP combined with RAM/disk checkpoint restore.
5. Installed module/closure and metadata checks, required formatting and
   focused upstream contract checks.
6. Matched speed/memory tests against the retained Transformers Docling BF16
   and Loom Vision Q4_K_M runners, with precision and task differences stated.
7. Optimization experiments accepted only with retained correctness and
   end-to-end improvements. Publish measured limitations as well as successes.
8. Reviewable source release, source/model licensing, clean tree digest and
   registry validation before requesting public contribution review.
