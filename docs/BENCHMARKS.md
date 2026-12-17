# Performance qualification

The native extension and Gufo-hosted Loom measurements below use **Gufo
0.40.0**, commit `37f2000f4a46aea9a63e481c1fa26c7b014d4f21`. The native
module is `2076ca58696d14b0cf38f71fff877b9a3ad6e648cb1eac57491e48ad68918d57`.
The retained overnight Transformers runner and standalone Loom controls keep
their original versions; they are not relabeled as Gufo implementations.
Four separate memory diagnostics are complete below. Final installed-artifact
verification is bound to the exact tagged commit by the release-attached
`installation-verification.json`; this source snapshot does not claim it has run.
The [aggregate measurements and checksums](../reports/benchmark-controls-gufo-0.40.json)
retain all seven primary controls and seven single-case controls without paper
outputs or token sequences.

Each model has its own fixed eight-request corpus. Runs use one full warmup
cycle, three measured cycles, greedy generation, a 16,384-token output ceiling,
32,768-token context and no prompt cache. All measured requests actually stop
below the ceiling. Time includes HTTP queueing, prefill and generation, with
prepared PNG inputs; it excludes PDF rendering. A cycle at C4 is two groups
of four, summed before taking the median across repetitions.

| Model / implementation | Format | Logical concurrency or static batch | Median eight-request cycle | Completed requests/hour | Complete BF16 output matches |
| --- | --- | --- | ---: | ---: | ---: |
| Docling, native AR | BF16 | C8; observed physical width 8 | 103.89 s | 277.2 | 24/24 |
| Docling, native MTP | BF16 | C8; independent-request width 1 | 188.59 s | 152.7 | 24/24 |
| Docling, retained Transformers | BF16 | B8 | 104.21 s | 276.4 | 21/24 |
| Vision, native AR | BF16 | C8; observed physical width 8 | 132.16 s | 217.9 | 24/24 |
| Vision, Gufo-hosted Loom 0.3 | Q4_K_M/F16 | C8; configured sessions 8 | 44.62 s | 645.3 | 15/24 |
| Vision, standalone Loom 0.3 | Q4_K_M/F16 | C4; configured rows 4 | 59.82 s | 481.3 | 15/24 |
| Vision, standalone Loom 0.2 | Q4_K_M/F16 | C4; configured rows 4 | 59.88 s | 480.9 | 15/24 |

Request throughput uses all measured requests divided by their summed cycle
time; it is not calculated from the rounded median. Native Vision's host
observations have a gap from 15:58:09 to 16:06:12 UTC during a credit
interruption. No interference was observed in the available samples; the
completed results and this limitation are both retained. Stable cycle times
do not establish uninterrupted observation.

Native Docling and the retained BF16 B8 runner are practically tied: their
rate difference is **0.31%**. The legacy runner includes image decoding and
postprocessing within its timer; the HTTP timer starts after request
preparation. This is a practical pipeline comparison rather than an isolated
engine speedup. Its p5 output differs from the batch-1 reference at the same
precision: one vector delimiter pair is actually more source-faithful in B8.
See [the reviewed counterexample](../reports/p5-delimiter-review.json).

MTP accepts 24,906 of 26,847 drafted tokens in the measured bulk run, **92.77%**.
It nevertheless has lower bulk throughput than eight-row AR. The current
qualified MTP path processes independent requests serially. High draft
acceptance alone does not establish a speedup; use AR for the measured bulk
workload and compare MTP separately at C1.

## Difficult-page latency

These runs use the same selected one-case input per model, one excluded
warmup and three measured repetitions, at logical C1 or static B1. All
requests actually stop below the same output ceiling with prompt caching off.
These are complete-request latencies, not eight-page cycle times or a
population-wide speed estimate.

| Selected case | Implementation | Format / mode | Median request latency |
| --- | --- | --- | ---: |
| Docling p5 | Native Gufo 0.40 | BF16 AR | 44.38 s |
| Docling p5 | Native Gufo 0.40 | BF16 MTP | 28.57 s |
| Docling p5 | Retained Transformers B1 | BF16 AR | 50.13 s |
| Vision p3 | Native Gufo 0.40 | BF16 AR | 68.34 s |
| Vision p3 | Gufo 0.40 / Loom 0.3 | Q4_K_M/F16 AR | 24.00 s |
| Vision p3 | Standalone Loom 0.3 | Q4_K_M/F16 AR | 24.47 s |
| Vision p3 | Standalone Loom 0.2 | Q4_K_M/F16 AR | 25.22 s |

On p5, native MTP reduces latency **35.6%** against native AR and **43.0%**
against the retained B1 runner. All three native MTP outputs match the pinned
BF16 batch-1 teacher's complete output and actual stop. The legacy and HTTP
timer boundaries still differ as described above; neither comparison
establishes a benefit on every page. Both implementations use BF16, so this
is not a precision improvement.

The current Gufo/Loom p3 C1 run has a preflight and one final host observation;
it does not establish continuous monitoring. Its measured outputs all match
the reviewed Q4 C1 capture, as do the standalone C1 outputs. Their differing
latencies do not isolate host overhead.

## Precision and source accuracy

Loom wins Vision throughput here: its Gufo-hosted result is about **2.96×**
the native BF16 request rate, at different precision. On the deliberately
selected difficult p3 table, every measured Gufo/Loom p3 output matches the
reviewed Q4 C1 capture: **76 keyed-position discrepancies**, versus **1** for
native BF16. The Q4 count includes 67 invented values in source blanks and
nine printed-value errors. BF16 leaves those blanks empty but still omits
one printed value. These are partial counts over reviewed positions, not
accuracy percentages or a complete document-quality score.

Both standalone C4 controls produce a different complete p3 output from C1.
Their captured C4 output matches all three timed C4 hashes and scores **77**
partial discrepancies: 67 filled source blanks and ten printed-value errors.
The C1 score of 76 must not be transferred to those C4 rows. Other
runtime/preprocessing differences remain, so the gap cannot be attributed
solely to quantization. Different full-output hashes are not automatically
semantic errors. See [the quality evidence](../reports/quality-evidence.json)
and [quality notes](QUALITY.md).

The extension keeps original IBM BF16 weights for both models. Loom's
Q4_K_M language weights plus F16 image projector are a separate faster Vision
option with the same model parameter count. No native Q4 or isolated
same-runtime BF16-versus-Q4 accuracy experiment is claimed.

Gufo's Loom physical-width field is unreliable
([issue 1643](https://github.com/gufo-org/gufo/issues/1643)). Its configured
sessions and logical C8 are known; actual physical width is **unknown**.
The standalone C4 and Gufo C8 rows have different capacity settings and do
not isolate integration overhead. A standalone 0.3 original-four-row attempt
at logical C8 stalled before inference and remains a failed control, not a
throughput result.

## Separate memory diagnostics

Four fresh diagnostics use the unchanged native HIP sampler at 250 ms, the
same full-eight corpora and cache-off settings. All eight requests stop below
the limit in each run, and all four outer commands and owned servers exit
zero. Native BF16 outputs match all references; the Q4 run retains its known
five-of-eight reference hashes and reviewed p3 output. These runs are marked
`timing_qualified: false` and provide no headline timing result.

| Pipeline | Device-global idle before server | Ready before requests | Sampled peak during requests |
| --- | ---: | ---: | ---: |
| Docling BF16 AR | 6.38 GiB | 19.31 GiB | 25.53 GiB |
| Docling BF16 MTP | 6.38 GiB | 19.63 GiB | 26.48 GiB |
| Vision BF16 AR | 6.38 GiB | 26.11 GiB | 32.61 GiB |
| Vision Gufo/Loom 0.3 Q4_K_M/F16 | 6.38 GiB | 29.14 GiB | 30.99 GiB |

HIP reports device-global total-minus-free memory on this UMA system. These
figures include existing allocations, runtime pools, KV and scratch; they are
not model weight VRAM or per-process RSS. Different pipelines reserve memory
differently, so the peaks do not isolate quantization's weight-memory saving.
A 250 ms sampled peak can miss shorter transients. The MTP diagnostic retains
an intervening host-observation gap: quiet pre/post checks pass, but continuous
monitoring is not claimed.

The initial attempt failed before model startup because its Python/glibc
could not load the HIP/LLVM closure. That failed attempt remains preserved.
Using the already-realized matching Python 3.14.8 resolves the ABI mismatch;
all four memory-v2 runs now complete with the native helper unchanged. Final
run/pages/fingerprint/outer-exit receipts are retained separately from timed
performance records.

## Controlled batching improvement on Gufo 0.39

The earlier capacity comparison retains its original Gufo 0.39.0 provenance:

| Native BF16 mode at logical C8 | Physical capacity 4, requests/hour | Physical capacity 8, requests/hour | Throughput improvement |
| --- | ---: | ---: | ---: |
| Docling AR | 229.4 | 277.0 | 20.7% |
| Vision AR | 185.0 | 217.8 | 17.7% |

These matched comparisons use the same precision, corpus, logical concurrency
and complete outputs. They measure the capacity change in the combined
implementation. They do not isolate image-span or residual/RMS-fusion gains,
compare against a serial baseline, or establish a cross-release speedup.
See [the sanitized source measurements](../reports/benchmark-controls-gufo-0.39.json).
A later attempted serial baseline collided with foreign GPU work, was
interrupted, and is excluded.

All listed owned servers and timed commands exited zero. Warmup is excluded.
API token counts exclude EOS in Gufo and include EOS in standalone Loom;
legacy generated-ID counts include EOS. Request throughput avoids that
accounting difference. Three repetitions on one machine do not establish
population-wide superiority. See the [protocol](BENCHMARK-PROTOCOL.md) and
[experiment record](EXPERIMENTS.md).

## Experimental batched RoPE and KV append

This branch combines the per-lane RoPE launches and K/V copies into a
single launch per layer. Each lane keeps its original position and cache
pointers. Attention still runs separately per lane.

On gfx1151 with Gufo 1669d55c, BF16 Docling AR, eight sessions, greedy
sampling and prompt reuse disabled, eight warmups (642 tokens) preceded
eight short academic pages (1,274 tokens, 8,192 cap). The candidate took
16.124 s and the original took 15.545 s. All 16 text digests, token counts
and stop reasons agreed with the original references. Both servers used
four logical CPUs. These are single runs on a shared host. Longer trials
hit the temperature guard. The two-session serving checks passed for
Docling AR, MTP and Vision. There is no demonstrated throughput gain.
