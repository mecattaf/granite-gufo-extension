# Optimization experiments

Follow Gufo's pinned `optimize-kernel` workflow: one mechanism at a time,
independent correctness, then matched unprofiled complete-request timing.
No candidate below is an accepted page-speed improvement yet.

| Mechanism | Evidence and decision |
| --- | --- |
| Whole target prefill | Retained for fidelity. A 256-token partition changed a complete-page output; native whole-prompt scheduling restores the unchanged teacher. |
| Canonical verification attention/RMS | Retained for fidelity. Independent Q1 attention and the pinned RMS geometry/reduction/global FP64 rsqrt resolve real page/bounding-box differences. |
| Tied embedding/head alias | Retained after complete byte equality of the two original Docling tensors. Avoids a redundant 548,044,800-byte device copy; no standalone page-speed gain is claimed. |
| Contiguous image-copy spans | Adapted from Loom's grouped image submission mechanism. Exact existing bytes, fewer submissions. Complete HTTP output/EOS parity passes on one Docling page and one Vision chart task; corpus and speed gates remain. |
| Fused residual/RMS on every shape | Rejected as a universal route. All 24 byte comparisons pass, but initial alternating primitive timings under compilation load regress for wider ordinary prefill. |
| Fused residual/RMS for decode | Candidate limited to one-row or canonical verification geometry; ordinary prefill keeps the existing operations. Primitive bytes match. Full-model parity and matched end-to-end timing remain. |
| Independent AR request batching | Compiled isolated candidate shares BF16 projections/FFN while retaining per-request Q1 attention, canonical norms, KV and sampler state. GPU cache/prefix/full-EOS gates are in progress. MTP batching is outside this candidate. |

The initial primitive timing signal is provisional: background source compilation
was active. It guides dispatch experiments and is not an end-to-end speed claim.
Keep raw failed/slower observations; do not widen quality tolerances or replace
the teacher to accept an optimization. Details and immutable Loom references are
in [LOOM-COMPARISON.md](LOOM-COMPARISON.md).
