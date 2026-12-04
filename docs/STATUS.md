# Implementation and qualification status

This is an implementation in progress. It has not yet passed full-model
correctness, serving, cache or performance qualification. No speed claim is
made for the new engines.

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

- CPU tokenizer: 47 independent Docling cases pass (encoding/decoding and
  templates); 27 Vision template cases pass. Vision tokenizer ID parity still
  requires its original tokenizer directory. Native Rust ABI tests ran; the
  C++ wrapper compiled against the deployed SDK.
- CPU images: 40 exact preprocessing comparisons pass against pinned
  Transformers: 20 actual-default Torchvision cases and 20 explicit Pillow
  cases, including odd dimensions, extreme aspect ratios and dense 55-tile
  Docling images. Normalized float32 bits, image markers and token counts
  match. These are CPU preprocessing results, not vision-encoder parity.
- Native operators: compilation succeeds with the deployed SDK toolchain.
  Independent fixtures match for BF16 matrix/bias operations using native
  hipBLASLt, default SDPA cases using native AOTriton, norms and activation
  cases. Deep-position RoPE and full-model attention dispatch still need
  qualification.
- Native Docling vision: the first one-tile probe finds mismatches beginning
  at patch convolution/embeddings. Investigation is active; later stages and
  generated outputs are not qualified.
- Gufo runner, MTP verification and continuation adapter are implemented but
  await compilation and integration tests.

Raw working evidence is retained under `/tmp/gufo-ibm-evidence` on compute.
Small machine-readable CPU results and pinned fixtures are kept in `tests`.
The final evidence must include the exact tested source revision and settings.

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
