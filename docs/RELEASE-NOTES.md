# Draft release notes — unpublished

Native Gufo extensions for **Granite Docling V2 2B** and **Granite Vision 5.0
4B**, using the original IBM BF16 checkpoints. Docling supports its three
trained MTP heads with target verification. Vision uses ordinary autoregressive
generation. Both run through Gufo's native C++/HIP extension and cache APIs.

The current source targets Gufo 0.40.0; its rebuild and affected host checks
are in progress. Historical Gufo 0.39.0 source-built correctness gates pass,
and completed capacity/runtime measurements are recorded in
[BENCHMARKS.md](BENCHMARKS.md). Remaining difficult-page latency, MTP and memory
fields stay unfinished until actual measurements exist. Publication is pending.

## Precision and the larger-memory option

BF16 is the original 16-bit bfloat16 format; these native paths apply no 4-bit
weight quantization. The retained Vision Loom control uses Q4_K_M mixed,
approximately 4-bit language weights and an F16 projector. Both Vision formats
come from the same **4B checkpoint with the same parameter count**. BF16 stores
more bits per weight and needs more weight memory. Whole-process memory also
includes the vision projector, KV state, scratch and runtime reservations, so
the measured cost must accompany the speed result.

The selected difficult p3 case supports offering BF16 when its memory cost is
acceptable. It does not establish a universal precision winner. The retained
overnight **Docling was already BF16**; its known extraction errors are not
evidence of Q4 effects.

Docling also supplies a counterexample to treating reference fidelity as
source accuracy: on p5, the legacy BF16 batch 8 output preserves square
brackets around one error vector, while the BF16 batch 1 teacher and matching
native output use round parentheses. Both score zero under the partial cell
metric, which does not grade the equation's delimiters. This is one selected
formatting difference at the same precision, not a mathematical-value gain.
[Reviewed symbol evidence](../reports/p5-delimiter-review.json).

## Difficult-page quality, with limitations retained

The current p3 comparison uses the same triangular-table crop and official
`tables_html` user task. The unchanged keyed-cell scorer, with a cell-preserving
HTML-to-GFM projection, reports:

| p3 keyed positions | Loom 0.3 Q4_K_M/F16 | Original BF16, matched by native Gufo |
| --- | ---: | ---: |
| Invented values in 67 source blanks | 67 | 0 |
| Discrepancies in 141 printed cells | 9 | 1 |
| Total discrepancies across 208 keyed positions | 76 | 1 |

Concrete reviewed cells show both the improvement and the remaining failure:

| p3 source location | Printed value | Q4 output | BF16 output |
| --- | --- | --- | --- |
| Variable 1, correlation column 2 | blank | `1` | blank |
| Variable 3, correlation column 1 | `0.29` | `−0.29` | `0.29` |
| Variable 12, diagonal column 12 | `1` | `0` | blank |

Both pipelines still fail that last cell. On current p1 and p4 tasks, both score
zero keyed-cell discrepancies. The historical p1 doubled digit and missing
second p4 panel are also fixed by the improved Q4 crop/task workflow; those
improvements cannot be credited to BF16 precision.

These are deliberately selected problem pages and a partial metric. It does
not grade all labels, captions, structure or omissions; raw HTML serialization
differences can change its score. Blank-cell insertions are included among
discrepancies, so dividing 76 by the 141 nonempty cells would not give an accuracy
percentage. Docling BF16 also retains two known insertions in source blanks.

The official Loom package deliberately follows llama.cpp framing: eight
user-prefix spaces contribute token `260` before the image. Runtime, image
preprocessing and projector precision also differ from HF. Adding token 260 to
BF16 preserves all 1,757 generated IDs/EOS; removing the spaces from Q4 preserves
its complete output bytes. This specific token difference explains none of the
observed p3 gap. The remaining pipeline differences prevent isolated
quantization causality. [Reviewed examples and provenance](../reports/quality-evidence.json)
retain the original evidence checksums and workflow scope.

## Fidelity and speed must both hold

The native baseline matches all teacher input/generated IDs through EOS on
five complete Docling pages in AR and MTP, and seven Vision table/chart tasks.
The combined source-built width4 and width8 candidates pass their complete
generation/cache/HTTP gates on 0.39, including all matched-eight outputs.
The new 0.40 host has separate required checks. Matching the BF16 teacher preserves its behavior;
semantic correctness is checked separately above.

One frozen C2 run returned exit 143 after writing exact output comparisons.
A deliberate traced replay exited cleanly, but the original cause remains
unexplained and retained in qualification evidence. No fix is claimed; final
combined/source-release process gates must complete cleanly.

Final PR measurements must pair each hard case with its actual time and memory
cost, then report the fixed eight-request cycle at matched C1/C2/C4 settings:

| Comparison | Reviewed quality scope | Complete request/cycle time | Throughput | Memory |
| --- | --- | --- | --- | --- |
| Vision p3: native BF16 / standalone Loom Q4 | 1 / 76 keyed discrepancies; caveats above | Awaiting matched measurement | Awaiting measurement | Awaiting measurement |
| Vision p1 and p4: BF16 / Q4 | Ties at zero under this partial metric | Awaiting matched measurement | Awaiting measurement | Awaiting measurement |
| Native before / changes retained after qualification, Docling AR / MTP, overnight Transformers, standalone / Gufo-hosted Loom | Retain complete-output and difficult-cell checks beside each result | Awaiting matched measurement | Awaiting measurement | Awaiting measurement |

No page-speed gain is established by an operator timing or an instrumented
correctness probe. BF16/Q4 comparisons describe a precision/quality/memory
tradeoff; equal-precision engine gains require matched measurements. See the
[benchmark protocol](BENCHMARK-PROTOCOL.md) and [experiment record](EXPERIMENTS.md).

## Immutable inputs to this draft

- Gufo **0.39.0**, `ca42c1761cc900cd823961e58d9c02ee9bf86133`, SDK API **0.3.65**.
- IBM Docling: `1a542535d21bf6cc423f9b0fa96e94641b65217a`; IBM Vision:
  `3f336654d2c97e104c69039dbaa86aad50754069`.
- Reference: Transformers **5.23.0**, Torch **2.13.0+ROCm10.1.0**, tokenizers
  **0.23.1**. Loom **0.3.0** runtime
  `e2c41a720363911c04606ce0f4417e2d55630352`, package
  `83ee802d8f43ee5babdaed291d6781d9cc3babe1`.
- Original `quality-examples.json` SHA256:
  `5193574420ab62b6d21d86889071412d70725472562fe5fa6b8d1427daa404c9`.
  Original `teacher-quality.json`:
  `7fda4b22642ad81d9cb20b707b7df1d250cb31592cb7add075e1de3715ce90f6`.
  Matched Loom `report.json`:
  `b6cafb23c0ebbcd4da10f64a899d17131582ab5365d58ef5d15a3474c6e914af`.
  Framing `p3-prefix-control-results.json`:
  `1a32bae7257c9bb2a1afeed90396e487790c5e071c950e2449aab2c30f1ac5ff`.

Full images, model outputs and token sequences remain in private evidence
storage. The report exposes only reviewed example cells, aggregate observations
and provenance. This draft is not a published release.
