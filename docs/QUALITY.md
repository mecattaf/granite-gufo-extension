# Qualification evidence

Targets, exact pins and remaining gates are in [STATUS.md](STATUS.md).
These are fidelity and integration results, not a claim of error-free paper
extraction. The native providers retain the original IBM BF16 checkpoints.

| Gate | Retained result |
| --- | --- |
| Docling complete generation | Five original pages, AR and MTP: all 7,092 generated IDs per mode, including every EOS, exactly match the pinned batch-1 teacher. |
| Vision complete generation | Five table crops and two chart tasks: all 8,303 input IDs and 8,966 generated IDs, including seven EOS tokens, exactly match the teacher. |
| Images and encoder | 40 CPU preprocessing cases, odd/extreme/dense tiles and independent encoder/projector captures pass; see STATUS for exact scopes. |
| Numerical regressions | 32 real-row RMS replays and 222 page-5 prefill/decode artifacts pass; failure provenance and compact proofs are retained. |
| Native CPU contracts | Both tokenizer/template fixtures and incompatible-model metadata checks pass through native CTest. |
| Real Gufo serving | Docling AR/MTP and Vision AR pass RAM/disk restore, image isolation, sampled JSON, SSE/nonstream replay, cancellation and repeated six-turn boundary checks. Docling's six greedy turns match between AR and MTP. |
| Optimization candidates | Image spans preserve two complete HTTP outputs and actual stops. Fused RMS preserves 24 primitive residual/output byte comparisons. Wider batch gates and complete candidate sweeps are pending. |

Original binary captures, images, text and generated token sequences remain in
private evidence storage. Distributed fixtures retain generators, settings,
counts, checksums and compact comparison results. A missing-model test skip is
not a quality pass.

The retained overnight Docling runner was already BF16. Its extraction errors
cannot be explained by 4-bit quantization. Matching that teacher preserves its
behavior, including any mistakes. The Loom Vision comparison changes language
weight precision to Q4_K_M and projector precision to F16, and also changes
preprocessing/runtime details. Different output hashes do not identify which
change caused an error. Historical normalized-cell scoring is partial; it does
not grade complete structure, captions, symbols or all omissions. Choose a
precision using actual task results alongside speed, not token fidelity alone.

Source-built AOTriton/MIOpen replacements require fresh-cache numerical replay
before community release. These completed results use the declared native
control libraries; they do not qualify an untested replacement dependency.
