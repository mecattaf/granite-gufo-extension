# granite 0.1.5 benchmarks: Granite Docling V2 2B BF16

Measured with Gufo's `model-bench` (`tools/bench/model-bench.py`) over HTTP, on
one Strix Halo host, with the extension built into Gufo from this
repository's Git source at the measured commit. The results are in
[benchmarks.json](benchmarks.json) and the configuration in
[artifacts/bench.json](artifacts/bench.json). **TODO** means unmeasured and
**unsupported** a row that cannot be measured, with the reason below.

- **Model:** `granite-docling-v2-2b`: a page-image to document-markup model. The original BF16 safetensors snapshot of
  `ibm-granite/granite-docling-v2-2b` at `1a542535` (pinned in `models.lock.json`), installed with
  `gufo model install`. Every request is text only; no image is sent.
- **Settings:** greedy (temperature 0), seed 1, `--speculative off`, one
  session (one server with `--sessions 4` for every row of the concurrency
  table), no drafter.
- **Gufo:** v0.46.0 (`bfb658d4`, extension API 0.3.154), built with Nix, the
  extension added as a module. The extension needed no source change for this
  Gufo version.
- **Extension:** `granite=0.1.5@52ded1f43d67daa8c8d02b746d2b5ee217abb83d`. The
  release commit differs from it only in the benchmarks files,
  `artifacts/bench.json`, the charts and Markdown.
- **Host:** AMD Ryzen AI MAX+ 395 with Radeon 8060S (gfx1151, 40 CUs), 125 GiB
  LPDDR5X unified memory, Linux 7.4.0, ROCm 10.1.0, power profile `balanced`.
  All tables ran on 2026-12-31, one after another, with nothing else on the
  GPU (no other Gufo or llama.cpp server was running and the host's model
  proxy listed no loaded model before each table). The GPU edge temperature
  was 43 to 54 C at the start and end of the tables; they did not wait for a
  lower idle temperature. No build or download was running.
- **Repetitions:** one discarded warm-up, then three timed repetitions
  (mean ± sd) for the concurrency and loading tables; memory is one run.
- **Not measured:** the llama.cpp reference (its columns say TODO; it cannot
  load these safetensors models), the speculative tables (the checkpoint's three MTP heads are not used), single-user
  depth rows (see below), concurrency above 4, image requests, quality.

## Single user, autoregressive

pp2048 / tg128 at a depth of 4,096, 16,384 and 32,768 tokens would be a
cached conversation prefix followed by a 2,048-token turn. These rows are
**unsupported**: the extension reuses only the unchanged original prompt's checkpoint, so a prompt that extends a cached prefix starts cold: the server reported no cached tokens at any of the three depths, and prefix and turn are prefilled together. The model also ends a text continuation before 128 tokens (0 to 71 generated tokens in every attempt), so the 128-token decode cannot be requested at those depths either.
The table below prints these rows as TODO; `benchmarks.json` stores them as
`unsupported` with this reason. The single-user pp2048 / tg128 figure without a
prefix is the one-user row of the next table.

<!-- bench:single-ar -->
| Granite Docling V2 2B BF16 AR<br>Depth (tokens) | Gufo pp (tok/s) | llama.cpp pp (tok/s) | Gain | Gufo tg (tok/s) | llama.cpp tg (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4,096 | TODO | TODO | TODO | TODO | TODO | TODO |
| 16,384 | TODO | TODO | TODO | TODO | TODO | TODO |
| 32,768 | TODO | TODO | TODO | TODO | TODO | TODO |
<!-- /bench -->

## Multiple users, autoregressive

Same pp2048 prose prompt, tg128, context 4,096 tokens per user. Every session
is prefilled before the timed decode; the table sums the individual request
decode rates. The runner batched the sessions: the server's own timings report
a physical execution width of 2 and 4 for the two- and four-user rows, and
every request produced all 128 tokens.

<!-- bench:multi-ar -->
| Granite Docling V2 2B BF16 AR<br>Users | Gufo AR (tok/s) | llama.cpp AR (tok/s) | Gain |
| ---: | ---: | ---: | ---: |
| 1 | 45.05 | TODO | TODO |
| 2 | 79.21 | TODO | TODO |
| 4 | 127.65 | TODO | TODO |
<!-- /bench -->

![Multiple users, autoregressive](artifacts/charts/multi-ar.svg)

## Loading time

One session, context 35,456 tokens. Cold model files to HTTP readiness: the
file pages were dropped with `echo 3 > /proc/sys/vm/drop_caches` before each
launch, and the files were read from local NVMe (three launches). Libraries,
the module and the GPU kernel caches were not cold.

<!-- bench:loading -->
| Granite Docling V2 2B BF16<br>Target | Gufo ready (s) | llama.cpp ready (s) | Gain |
| --- | ---: | ---: | ---: |
| BF16 | 4.86 ± 0.03 | TODO | TODO |
<!-- /bench -->

![Loading time](artifacts/charts/loading.svg)

## Memory occupation

Peak device-global HIP memory in use (`hipMemGetInfo`, total minus free,
sampled every 250 ms) while the workload ran, autoregressive, context 35,456
tokens, one session. Only the pp2048 + tg128 workload is measured: the
16K-prefix workload needs a cached prefix, which these models do not offer
(see above).

<!-- bench:memory -->
| Granite Docling V2 2B BF16 AR<br>Workload | Gufo GiB | llama.cpp GiB | Gain |
| --- | ---: | ---: | ---: |
| pp2048 + tg128 | 11.75 | TODO | TODO |
<!-- /bench -->

![Memory occupation](artifacts/charts/memory.svg)
