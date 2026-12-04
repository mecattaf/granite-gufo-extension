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
| Source-built optimization candidates | Width 4 passes all 13 final generation/cache/HTTP gates; width 8 passes all 9 focused gates, including complete matched-eight teacher outputs for both models and actual HTTP width 8. Performance acceptance is separate. |
| Independent CPU arithmetic | The default CPU operator comparison passes 26/32 cases, with retained backend differences. Stable FP64 GELU resolves the CPU extreme-value overflow; two source-derived D72 attention comparisons still exceed the unchanged close policy. [Full scope and failures](CPU-OPERATOR-COMPARISON.md). |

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

Source-built AOTriton/MIOpen replacements passed the unchanged 32 operator
comparisons and all 81 encoder/connector stages, with 199,659,520 BF16 vision
values bit-identical to the control captures. Complete source-built generation
and HTTP/cache qualification are also retained in [STATUS.md](STATUS.md).

A separate visual check illustrates the limits of teacher fidelity. On p5,
printed page 28/equation (3), the lagged-error vector has square brackets. The
legacy BF16 static batch 8 output preserves that one delimiter pair as
`bmatrix`; the BF16 batch 1 teacher and matching native output use `pmatrix`
(round parentheses). This is a source-faithfulness difference, not a
mathematical-value or quantization improvement. The unchanged partial table
metric reports zero discrepancies for both because it does not grade that
equation. The nearby location-token difference remains unadjudicated. See
[the selected-symbol proof](../reports/p5-delimiter-review.json).
