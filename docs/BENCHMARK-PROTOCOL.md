# Matched paper and crop benchmarks

Correctness comes before speed. A successful build, EOS completion or a cell
score does not establish token equality. This protocol retains every measured
request and distinguishes the original BF16 models from the older Vision Q4
implementation. No speed claim is made by this document.

## Comparisons

| Workload | Candidate | Control | Quality reference |
| --- | --- | --- | --- |
| Five fixed complete academic page PNGs; bare `<doclang>` | Native Docling 2B BF16, MTP off/on | Installed legacy Docling BF16, batch 1 and static batch 8 | Pinned Transformers batch 1, all input/generated IDs including EOS |
| Fixed table crops and chart crops; official task prompts | Native Vision 5.0 4B BF16 | AMD Loom 0.3.0, Q4_K_M text weights and F16 projector, concurrency 1/2/4 | Original Vision BF16 with pinned Transformers, all input/generated IDs including EOS |

The legacy Docling batch is not Gufo request concurrency. Batch sizes above
one already produce different output IDs from batch one on some papers.
Report these differences rather than treating batch eight as the teacher.
Vision BF16 versus Loom Q4 is a cross-precision comparison, not a pure runtime
speedup. Keep quality, token count, memory and elapsed time beside that result.

Reference fidelity is also distinct from source accuracy. The completed legacy
B8 control differs from the batch-one/native target on p5 in every repetition,
but the visually reviewed square-bracket delimiter pair around one lagged-error
vector is more faithful to the source in legacy B8. Both implementations use
BF16, and both score zero discrepancies on the same partial 140-cell numeric
metric, which does not evaluate that delimiter. The separate location-token
difference remains unadjudicated. See
[`p5-delimiter-review.json`](../reports/p5-delimiter-review.json); retain these
limits instead of treating every reference mismatch as an accuracy error.

The final measurement order starts with the fixed eight-request C8/B8 cycle,
then C1 interactive and C4 controls. C2 is an exploratory follow-up if observed
behavior warrants it. Every selected headline configuration receives one full
corpus warmup and three measured repetitions, with an explicit 16384 output
limit. Source-built native baseline, combined width-4 and width-8 candidates
remain separate; Docling AR and MTP are separate runs. Width-8 correctness must
pass before timing that candidate, and correctness alone does not accept an
optimization into production.

Native C8 runs explicitly configure eight host sessions; C1/C4 runs configure
four. The original three Loom controls configure four rows. Offering eight
HTTP requests does not establish that they successfully queue through those
rows: standalone Loom 0.3's original fixed-pool C8 attempt remained idle with
eight queued and zero active requests. It was intentionally interrupted with
outer exit 130; its owned native server cleaned up and exited 0. There is no
completed timing artifact or throughput result for that attempt. Preserve it
and measure the unchanged four-row C4 control separately.

Separate eight-row Loom configurations have distinct labels, deployment hashes
and backing reservations. The standalone elastic configurations remain held
and unqualified pending the exact residency-applicability review of upstream
ROCm/hrx-system issue 3611; they are not established fixes for that idle stall.
Gufo's fixed eight-session configuration is a separate candidate.

Released Gufo 0.39's Loom runner omits the returned execution-plan assignment,
so its raw usage may report serial / width 1 despite a native batched call.
[Gufo issue 1643](https://github.com/gufo-org/gufo/issues/1643) records that
observability defect. Preserve those fields; report actual physical width as
unknown unless independent native cohort evidence establishes it. Neither
configured sessions nor logical HTTP concurrency permits relabeling it eight.
Standalone excluded validation can witness a native `epoch` record with
`spans: 8`, `scheduler: packed`, zero prefill, eight decode tokens and one
traversal. Keep that diagnostic outside headline timing.

Static legacy B8 is a distinct execution contract. Record reservations and
observed execution evidence; do not equate logical concurrency, physical batch
size or memory commitments. Precision, cache, corpus order and per-request
context remain explicit beside each result.

## Fixed inputs

`tools/legacy_benchmark.py corpus` copies input PNG/JPEG files into a new private
directory. A definition may specify a pixel crop and an explicit right-angle
rotation; neither the original file nor an existing output is overwritten.
Its provenance records original/derived image hashes, dimensions, crop and
rotation. The output `manifest.json` works with `tools/benchmark_pages.py`.

For example, a definition array can contain:

```json
[
  {"id":"page-1", "image":"/private/page.png", "prompt":"<doclang>"},
  {"id":"table-1", "image":"/private/page.png", "crop":[115,115,1080,925], "task":"<tables_html>"}
]
```

Use separate Docling and Vision manifests. Pass the original Vision
`chat_template.jinja` with `--vision-template` when a definition has `task`.
The tool reads literal task constants from Jinja's AST. It sends the canonical
task text to both Vision runtimes: the Loom card has plain chat fields and
does not provide the HF task-tag dispatcher. Preserve image-before-text order.

The prepared private Vision corpus uses five explicit table crops, preserving
the third page's printed rotation, and the chart from IBM's pinned
[`examples/chart.jpg`](https://huggingface.co/ibm-granite/granite-vision-5.0-4b/resolve/3f336654d2c97e104c69039dbaa86aad50754069/examples/chart.jpg)
cropped to its plot. Chart tasks are CSV extraction and summary; tables use
HTML extraction. The downloaded example and all private paper crops remain
outside this source tree. Public evidence should contain hashes and aggregate
results, not paper images, outputs or recoverable generated token IDs.

On 2026-12-04 the official pinned AutoProcessor verified that the canonical
prompt and task tag render identical text and produce identical full input IDs
for all seven crops, including image-token expansion and newlines. Prompt
lengths were 1320, 950, 1410, 1470, 1394, 911 and 848 tokens in manifest order.
The private proof is `/tmp/gufo-ibm-benchmark-prompt-proof/comparison.json`.
The existing native C++ tokenizer passed 28 independent checks: 14 chat
renderings and 14 fully expanded input-ID encodings. Reproduce this CPU-only
check with `legacy_benchmark.py prompts --manifest <manifest> --model-dir
<original-Vision-directory> --native-tokenizer-test <compiled-tokenizer-test>
--out <new-directory>` inside the pinned reference Python closure. Recheck if
the template, processor or wire content order changes.

## Preserve the exact controls

The following paths were verified on strix-coordinator on 2026-12-04. Record
the resolved store path, module/file hashes and tool versions in each run;
profile symlinks may advance.

- Overnight Docling: `~/.local/state/nix/profiles/granite-docling` resolves to
  `/nix/store/l25cy8smb85niadsdgj6lpz8s794gjhs-granite-docling-0.2.0`.
  Transformers 5.23.0, torch 2.13.0+rocm10.1.0, tokenizers 0.23.1.
- The older measured Docling 0.1.0 source remains at
  `/nix/store/wf3g2x38317cw94sxvd4m6znqyhg0kx1-granite-docling-0.1.0/libexec/granite-docling/granite_docling.py`.
  Use `--legacy-module` to select it explicitly; retain the different module
  identity and repetition-guard behavior. The default imports the installed
  overnight 0.2.0 module.
- Loom: `~/.local/state/nix/profiles/hrx-loom-bench`, version 0.3.0,
  commit `e2c41a720363911c04606ce0f4417e2d55630352`.
- Old Vision bundle:
  `/var/tmp/granite-docling/bench/models/granite-vision-5.0-4b-loom`.
  Its `model.json` SHA-256 is
  `b7a5e6ee564203dcd2124530e7afd797c29e2532104f07a7c7d146d4019c58c2`,
  matching the NAS Library. Its GGUF source is pinned to `6b70f60a5a8666630cdb285e6a878d9d2b3f6d4a`.

All 22 files in the retained Vision compute bundle passed the catalogue's
length and SHA-256 checks, including both GGUFs and every source program.
The private report is `legacy-vision-verification.json`.

No acquisition is needed for those retained controls. Never edit the bundle,
old OCR results, original PDFs or pipeline checkpoint database.

## Run on compute

Check `http://strix-coordinator:8731/running` and other GPU processes first,
then obtain the team's GPU window. Keep agents and credentials on the NAS.
Invoke these commands through `fleet-exec strix-coordinator --cwd <checkout>`;
on the target use the declared runtime isolation wrapper with the GPU allowed.

Docling batch one, using the existing helper functions without a second
inference implementation:

```sh
~/.local/bin/runtime-test --allow-gpu /dev/dri/renderD128 -- \
  python3 tools/reference_python.py tools/legacy_benchmark.py docling \
  --model-dir /var/lib/local-models/granite-docling-v2-2b-bf16 \
  --manifest /tmp/gufo-ibm-benchmark-corpus-docling/manifest.json \
  --batch 1 --max-tokens 16384 --warmup 1 --repetitions 3 \
  --out /tmp/docling-legacy-b1-new.json
```

Repeat with `--batch 8` and a new output file. For a five-case smoke run,
`--pad-final-batch` explicitly repeats the leading cases; every repeat is
retained. For headline comparisons, prepare one identical case list whose
length is divisible by the compared widths. Do not compare an eight-request
batch mix to a different five-request concurrency mix as if workloads matched.

The adapter records the original `generate_batch` phase timers verbatim and
separately measures the complete call with input decoding and legacy output
postprocessing. Its observation wrapper retains borrowed tensors during
generation and copies IDs only after native timers stop. It preserves actual
EOS; hashes use the returned text without normalizing numbers or whitespace.
An optional case `reference_json` points at the independent capture. Set
`expected_output_sha256` to the reference's `serving_output_sha256` and
`expected_finish` to `eos` for complete-page qualification.

Run the retained Loom executable by hand in its own isolated process:

```sh
~/.local/bin/runtime-test --allow-gpu /dev/dri/renderD128 -- \
  ~/.local/state/nix/profiles/hrx-loom-bench/bin/loom-serve \
  --model=/var/tmp/granite-docling/bench/models/granite-vision-5.0-4b-loom/model.json \
  --preset=chat '--device=amdgpu://?completion_spin_ns=4294967295' \
  --pool_backing=fixed --listen=127.0.0.1:18990
```

Measure after `/ready` and retain `/v1/status` and `/v1/models`. Use the
existing `tools/benchmark_pages.py` with `--endpoint-profile openai`,
`--base-url http://127.0.0.1:18990`, and
`--model ibm-granite/granite-vision-5.0-4b`. The original card has four physical
rows and a 4096-output-token default. The native request's `max_tokens`
overrides that default; ordinary context/pool admission still applies.
Use the same explicit output limit on both Vision runtimes: 4096 for a
bounded smoke comparison or 16384 for complete-output qualification.
A truncated request is not a verified page. No card edit is required.

For native Gufo, use the same HTTP tool with `--endpoint-profile gufo` and its
served model ID. Run Docling MTP off/on as separate candidates and record draft
counts/acceptance. Start with concurrency 1, 2 and 4; retain the reported
physical execution width and plan rather than assuming concurrent requests
mean batched GPU execution. Cache-off and continuation/cache measurements are
separate histories.

Targeted Vision cell evidence is C1 only. A timed C2/C4/C8 row inherits that
score only through an identical full-output hash. A different hash needs its
own complete, same-width capture and the unchanged scorer; one captured result
does not qualify a different timed output. Native worker/barrier handling is
reused. Full captures stay private and outside the timed measurement interval.

## Report only what was measured

Separate model loading from warm request time. A fresh process does not prove
an OS-cold weight cache; do not label it cold without measuring that condition.
Warm the actual batch/shape before timing. Retain each repetition, failures,
case order, duplicate padding and exact sampling/context/output limits.
The legacy adapter warms the complete selected corpus once per requested
warmup, including the final batch's shape, then excludes those observations.

Report complete request latency, TTFT, prefill and decode time, aggregate
output tokens/s, completed requests/hour, and verified pages/hour. The latter
is absent unless every included request reaches EOS below the limit and
matches its complete reference. The legacy helper's TTFT includes preparation;
its decode span is shared by the static batch, not a separately measured
per-row decode latency. HTTP client TTFT includes transport/queueing.
For complete-page HTTP measurements, use the separately pinned native
finish-reason harness fix `5ce3ad36be9ed25a3048daf41086cf554790d6ed`
([upstream PR](https://github.com/gufo-org/gufo/pull/1621)). Its only request
path change retains the terminal reason already present in SSE. The adapter
records its actual revision and SHA and requires `stop`, a complete reference
hash match and a count below the limit for verified-page throughput. The stock
0.39 harness remains accepted for bounded timing but does not establish EOS.
Torch allocator peaks are distinct from system GTT/VRAM usage; do not compare
them as the same memory measurement.

Keep raw `diagnose` alongside actual Gufo version, SDK build ID, compiler
identity, extension commit/tree digest and native dependency pins. Deployed
0.39.0 diagnostics have a known historical compiler/revision default; its
fingerprint alone does not establish the build toolchain.

Use a separate profiling run for kernel traces. The magpie-kernel-evaluator
workflow guides baseline, correctness and remeasurement, but its stable
inference integrations are vLLM/SGLang/Atom, not Gufo or Loom. No Magpie CLI
was installed on the two hosts during this preparation; these measurements
reuse the exact Gufo serving benchmark and legacy native timers.

## Visual result requested by Tom

After qualification and matched measurements, publish one minimal static HTML
report through the NAS's existing Tailscale Serve facility. Keep Docling and
Vision separate. Show complete-page latency and throughput bars, measured
relative gains, and quality/EOS results beside each candidate. Include native
baseline versus accepted optimizations, Docling AR versus MTP, the retained
overnight runners, and standalone versus Gufo-hosted Loom. Mark BF16 and
Q4_K_M/F16 explicitly; a precision change is not an equal-precision engine gain.
Link downloadable machine-readable measurements and concise methodology.
Never render source-reported or unrun numbers as local measured improvements.
Keep private paper images, text and generated token sequences out of the report.
