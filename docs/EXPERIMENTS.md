# Optimization experiments

Follow Gufo's pinned `optimize-kernel` workflow: one mechanism at a time,
independent correctness, then matched unprofiled complete-request timing.
The combined width-8 source passes the retained numerical/serving gates and
improves matched full-page throughput over the width-4 candidate on Gufo
0.39.0. The final package is being rebuilt for the newly released 0.40.0;
historical results are not relabelled as measurements of that release.

| Mechanism | Evidence and decision |
| --- | --- |
| Whole target prefill | Retained for fidelity. A 256-token partition changed a complete-page output; native whole-prompt scheduling restores the unchanged teacher. |
| Canonical verification attention/RMS | Retained for fidelity. Independent Q1 attention and the pinned RMS geometry/reduction/global FP64 rsqrt resolve real page/bounding-box differences. |
| Tied embedding/head alias | Retained after complete byte equality of the two original Docling tensors. Avoids a redundant 548,044,800-byte device copy; no standalone page-speed gain is claimed. |
| Contiguous image-copy spans | Adapted from Loom's grouped image submission mechanism. Exact existing bytes, fewer submissions. All final source-built width-4/width-8 generation and serving gates pass. Retained in the measured combined implementation; its isolated page-speed benefit is not established. |
| Fused residual/RMS on every shape | Rejected as a universal route. All 24 byte comparisons pass, but initial alternating primitive timings under compilation load regress for wider ordinary prefill. |
| Fused residual/RMS for decode | Limited to one-row or canonical verification geometry; ordinary prefill keeps the existing operations. All final combined generation/serving gates pass with exact reference outputs. Retained without an isolated page-speed claim. |
| Independent AR request batching | Shares BF16 projections/FFN while retaining per-request Q1 attention, canonical norms, KV and sampler state. Both capacities pass complete output/EOS/cache/HTTP gates. At logical C8, capacity 8 improves completed-request throughput over capacity 4 by 20.7% for Docling and 17.7% for Vision on 0.39.0. MTP retains its separately verified proposal/target path; AR capacity does not imply MTP physical batching. |

See [completed measurements](BENCHMARKS.md) and their
[sanitized numerical record](../reports/benchmark-controls-gufo-0.39.json).
The capacity A/B keeps the other combined changes fixed, and therefore does
not establish a speed gain for each constituent change. Native Docling is
practically tied with retained Transformers B8; Loom's mixed-Q4 Vision
pipeline remains faster than BF16 on this workload. Those limits accompany
the measured native gains.

The initial primitive timing signal is provisional: background source compilation
was active. It guides dispatch experiments and is not an end-to-end speed claim.
Keep raw failed/slower observations; do not widen quality tolerances or replace
the teacher to accept an optimization. Details and immutable Loom references are
in [LOOM-COMPARISON.md](LOOM-COMPARISON.md).
