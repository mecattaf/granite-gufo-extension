# Optimization experiments

Follow Gufo's pinned `optimize-kernel` workflow: one mechanism at a time,
independent correctness, then matched unprofiled complete-request timing.
The combined width-8 source passes the retained numerical/serving gates and
improves matched full-page throughput over the width-4 candidate on Gufo
0.39.0. The separate 0.40.0 build, HTTP checks and completed page measurements
now have their own evidence; historical results are not relabelled.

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

## Current 0.40 results and unadopted work

The current BF16 implementation completes the matched-eight Docling AR
corpus at 277.24 requests/hour and Vision AR at 217.91 requests/hour; all
24 measured full-output hashes and actual stops match the corresponding
BF16 references. Bulk Docling remains practically tied with the retained
Transformers BF16 B8 control (276.37 requests/hour), with different timer
boundaries disclosed.

MTP is workload-dependent. For p5 at C1 it measures 28.57 s versus 44.38 s
for native AR and 50.13 s for retained Transformers B1: about 43% lower
latency versus the latter, with exact reference outputs and real draft
acceptance. In the full C8 corpus, serial MTP takes 188.59 s versus 103.89 s
for batched AR. An MTP option is not a universal throughput improvement.

| Additional experiment | Current decision |
| --- | --- |
| Hybrid MTP / ordinary AR batching, isolated 8d5e2da | CPU build only. The short probe and HTTP screen were not launched; no correctness, timing or acceptance claim. Not adopted into the validated baseline. |
| Device-global memory diagnostics | The initial pre-startup Python/glibc–HIP/LLVM ABI failure is preserved. Matching existing Python 3.14.8 resolves it: all four memory-v2 runs complete with actual outer/native exits zero and unchanged 250 ms HIP helper. Device-global peaks are 25.53/26.48 GiB for Docling AR/MTP and 32.61/30.99 GiB for Vision BF16/Gufo-Loom Q4. Different runtime pools prevent interpreting these as weight VRAM. All are timingFalse; MTP retains its intervening host-observation gap. |

Current Vision Q4 controls are faster but use unequal precision and a
different pipeline. C1 p3 output hashes bind the reviewed 76 partial
discrepancies versus 1 for BF16; both standalone C4 controls have separate
matching captures with 77. A different hash alone is not a semantic error count.
[Release notes](RELEASE-NOTES.md) retain the measured table and
[status](STATUS.md) retains the source/exits and monitoring caveats, including
the Vision C8 credit-interruption sampling gap and Gufo/Loom C1 pre/post-only
coverage. No continuous monitoring claim or performance rerun erases that
history.

The initial primitive timing signal is provisional: background source compilation
was active. It guides dispatch experiments and is not an end-to-end speed claim.
Keep raw failed/slower observations; do not widen quality tolerances or replace
the teacher to accept an optimization. Details and immutable Loom references are
in [LOOM-COMPARISON.md](LOOM-COMPARISON.md).

Final native Git-URL installation and the two installed-artifact image smokes
are recorded after source freeze in release-attached
`installation-verification.json`, bound to the exact tagged commit. This
source snapshot does not claim those checks have already run.
