# Performance qualification

These completed measurements use **Gufo 0.39.0**. Gufo 0.40.0 was released
during qualification; its separate rebuild and affected checks are pending.
The table below does not establish performance on 0.40.0.

Each model has its own fixed eight-request corpus. Runs use one full warmup
cycle, three measured cycles, greedy generation, a 16,384-token output ceiling,
32,768-token context and no prompt cache. All measured requests actually stop
below the ceiling. Time includes HTTP queueing, prefill and generation, with
prepared PNG inputs; it excludes PDF rendering. A cycle at C4 is two groups
of four, summed before taking the median across repetitions.

| Model / implementation | Format | Logical concurrency or static batch | Median eight-request cycle | Completed requests/hour | Complete BF16 output matches |
| --- | --- | --- | ---: | ---: | ---: |
| Docling, native AR, physical capacity 4 | BF16 | C8 | 125.53 s | 229.4 | 24/24 |
| Docling, native AR, physical capacity 8 | BF16 | C8 | 103.97 s | 277.0 | 24/24 |
| Docling, retained Transformers | BF16 | B8 | 104.21 s | 276.4 | 21/24 |
| Vision, native AR, physical capacity 4 | BF16 | C8 | 155.66 s | 185.0 | 24/24 |
| Vision, native AR, physical capacity 8 | BF16 | C8 | 132.22 s | 217.8 | 24/24 |
| Vision, Gufo-hosted Loom 0.2 | Q4_K_M/F16 | C8, configured sessions 8 | 44.90 s | 641.3 | 15/24 |
| Vision, standalone Loom 0.3 | Q4_K_M/F16 | C4, configured rows 4 | 59.82 s | 481.3 | 15/24 |

Eight-row native AR batching raises throughput **20.7% for Docling** and
**17.7% for Vision** over the four-row candidate, at the same precision,
logical concurrency, corpus and complete outputs. These are measurements of
the capacity change in the combined implementation. They do not isolate the
benefit of image spans or residual/RMS fusion, or compare against a serial
baseline. A later attempted serial baseline collided with foreign GPU work,
was deliberately interrupted, and is excluded.

Native Docling and the retained BF16 B8 runner are practically tied: the rate
difference is only **0.23%**. The legacy runner includes image decoding and
postprocessing within its timer; the HTTP timer starts after request
preparation. This is a practical pipeline comparison rather than an isolated
engine speedup. Its p5 output differs from the batch-1 reference at the same
precision: one vector delimiter pair is actually more source-faithful in B8.
See [the reviewed counterexample](../reports/p5-delimiter-review.json).

Loom wins Vision throughput here. Its Gufo-hosted result is about **2.94×**
the native BF16 request rate, at different precision. On the deliberately
selected difficult p3 table, every measured Gufo/Loom p3 output matches the
reviewed Q4 capture: **76 keyed-position discrepancies**, versus **1** for
native BF16. These counts include 67 invented values in source blanks for
Q4; they are not accuracy percentages. Other runtime/preprocessing differences
remain, so the gap cannot be attributed solely to quantization. The other
different full-output hashes are not automatically semantic errors.

Gufo's Loom physical-width field is unreliable in this release
([issue 1643](https://github.com/gufo-org/gufo/issues/1643)). Its configured
sessions and logical C8 are known; actual physical width is **unknown**.
The standalone C4 and Gufo C8 rows have different capacity settings and do
not isolate integration overhead. A standalone 0.3 original-four-row attempt
at logical C8 stalled before inference and remains a failed control, not a
throughput result.

All listed owned servers and timed commands exited zero. Warmup is excluded.
API token counts exclude EOS in Gufo and include EOS in standalone Loom;
legacy generated-ID counts include EOS. Request throughput avoids that
accounting difference. Three repetitions on one machine do not establish
population-wide superiority. Separate diagnostic memory and difficult-page
latency measurements remain pending. See the
[protocol](BENCHMARK-PROTOCOL.md), [quality notes](QUALITY.md) and
[experiment record](EXPERIMENTS.md).
