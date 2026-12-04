# Static benchmark report

`tools/render_benchmark_report.py` reads local, SHA-pinned completed JSON
measurements and writes one self-contained HTML file. It runs no inference,
starts no server and uses no CDN, font download or framework. The report has
two model sections, horizontal cycle-time/throughput bars, reference fidelity
and EOS/stop status per candidate, a persistent dark toggle and a JSON download.
It remains readable from `file://` and on narrow screens.

[Current Gufo 0.40 measurements](benchmark-controls-gufo-0.40.json) retain
seven full-corpus controls and seven difficult-case controls, their formats,
actual exits and source checksums. The retained standalone and Transformers
rows keep their own runtime versions. Four separately qualified device-global
HIP memory diagnostics and their source checksums are included.
[Historical Gufo 0.39 controls](benchmark-controls-gufo-0.39.json) retain the
matched capacity-4 versus capacity-8 comparison separately.

## Prepare reviewed data

Copy `report.template.json` to a private evidence directory and fill its
candidate arrays from actual completed measurements. The template contains no
performance figures. `--check` accepts this empty structure; rendering requires
at least one measured candidate for each model.

Each model also requires `precision_decision`: `chosen_format` is `null` while
the decision is pending, then one explicit precision value; `reason` explains
the observed fidelity/speed tradeoff; `evidence_candidates` cites that model's
completed candidate IDs. A selected format must have completed evidence in
that format. The renderer does not pick a winner from speed alone. Explain why
the chosen tradeoff suits the tested task; do not claim BF16 is universally
best or call the BF16 teacher error-free.

The report explains the formats directly: BF16 retains original 16-bit
bfloat16 (brain float) weights without 4-bit weight quantization. The retained
Loom Q4_K_M/F16 control uses approximately 4-bit mixed language-weight
quantization with an F16 projector. A cross-precision bar is a quality/speed
tradeoff, not a pure engine gain. Different output can also arise from
preprocessing or other runtime behavior, so quantization is not presumed to
cause every difference. Teacher fidelity remains distinct from independent
semantic or extraction accuracy.

Each model can also supply `quality_examples`, an array of selected-cell
references: `{"artifact": {"path": "reviewed-cells.json", "sha256": "EXACT_SHA256"},
"pointer": "/examples/0"}`. The source JSON must have `status: complete` or the
reviewed-cell evidence schema `granite.reviewed-cell-examples.v1`. Completed
performance artifacts still require `status: complete`; reviewed examples
cannot supply performance numbers. The
pointer identifies one explicitly reviewed object with these fields:

```text
reviewed: true
case_id: actual fixed case ID
location: table, row and column identifying the selected cell
scope: matched current crop/task or explicitly historical workflow comparison
expected: actual reviewed source-cell text; empty string means blank
source_of_expected: how the source value was checked
before: {label: actual runner, precision: explicit format, text: actual cell text}
after: {label: actual runner, precision: explicit format, text: actual cell text}
assessment: narrow observation supported by this example
```

An empty before/after string likewise represents a blank or omitted cell; the
display marks it as a blank cell while JSON preserves the empty string. These
small reviewed snippets are the only intentional content exception in the
report/download. Full papers, prompts, output text and token sequences remain
private. The renderer extracts only the whitelisted selected-cell fields and
records their source file, pointer and checksum. It does not import unreviewed
or automatically guessed examples. Use actual current matched-crop/task results
to distinguish precision changes from workflow/preprocessing changes, and keep
historical full-page evidence labelled separately. Selected examples do not
establish an aggregate accuracy score.
Blank-cell insertions must not be divided by a count of nonempty source cells
to invent an accuracy percentage. Raw HTML scorer differences can also reflect
coefficient/standard-error line-break serialization rather than verified OCR
errors; use reviewed normalized evidence before reporting semantic error counts.

Keep the two historical controls distinct: the retained overnight Docling 2B
runner already used BF16. Its documented extraction errors are not Q4 effects.
The retained Vision Loom control uses Q4_K_M/F16. Historical cell scores have
normalization/alignment caveats and must not be presented as newly measured
semantic error counts or complete-output truth.

Each candidate has this shape (the SHA placeholder must be replaced):

```json
{
  "id": "docling-native-before-ar-c1",
  "label": "Native before · AR",
  "runtime": "native-gufo",
  "precision": "BF16",
  "mtp": false,
  "stage": "before",
  "width": 1,
  "comparison_group": "docling-eight-c1-cache-off",
  "artifact": {
    "path": "native-before-ar-c1.json",
    "sha256": "REPLACE_WITH_EXACT_FILE_SHA256"
  }
}
```

Runtime values are `native-gufo`, `transformers`, `loom-standalone` and
`loom-gufo`. Precision is explicit: `BF16`, `F16` or `Q4_K_M/F16` (text/projector).
Use `control` for the overnight Transformers and both Loom controls. Use
`before` or `accepted-after` for native candidates; an after candidate must
include `accepted_optimizations`, an array naming only changes already accepted
after correctness and matched page measurements. Candidate labels identify
AR/MTP and the accepted version, rather than a projected improvement. MTP must
be off for Vision.

An optional `baseline` names another candidate ID. A relative factor is computed
only for the same model, explicit comparison group, corpus SHA/order, output
limit, cache setting, width and width kind. Equal precision is also required
for a factor; a cross-precision baseline is labelled as such without an engine
speedup. Bars can show the measured precision/quality tradeoff independently.
Static batch size and HTTP request concurrency retain their distinct labels.
Use separate groups where timing boundaries or input mixes are not comparable.

Optional top-level `case_comparisons` adds separate single-case latency tables
under the corresponding model, without changing the primary full-corpus rows:

```text
case_comparisons:
  - id: docling-p5-latency
    model: docling-2b
    case_id: p5-panels
    label: Difficult page: p5
    scope: Same approved full-page image and task; loading and warmup excluded.
    corpus_sha256: exact single-case manifest SHA256
    candidates: [completed candidate objects using the same shape above]
```

Every included candidate passes the existing artifact, measurement, precision
and baseline checks. It must use C1 or B1, retain exactly the named one-case
input order in every complete measured cycle, and match the declared subset
corpus, output limit and cache setting. Every request must finish at actual EOS
or `stop`. Use the usual reviewed source/lifecycle/outer-exit intake evidence;
this option does not qualify unfinished runs. Omit a pending group or candidate
until its actual completed artifact exists. A redacted legacy artifact can retain
the native schema and all numeric/scalar checks while removing private token
arrays; retain its checksum-bound derivation and original exit evidence.

The table shows median complete-request latency, precision, C1/B1, AR/MTP,
reference matches and actual finishes, with sources collapsed. Its extracted
measurements, rounds and provenance also enter the JSON download. Single-case
latencies have no shared axis with full-corpus cycles and establish neither
population throughput nor an overall accuracy score. Baselines remain local to
their table and retain the same comparison guards; static B1 and HTTP C1 are
distinct timing contracts. The original report/download is unchanged when
`case_comparisons` is absent.

Both fair corpora are the compute manifests
`/tmp/gufo-ibm-benchmark-corpus-{docling,vision}/manifest-matched-eight.json`.
Each has eight explicit requests in fixed order, divisible by C1/C2/C4. Keep
that exact mix/order across candidates; duplicate padding is measured work.
Every completed source must independently retain that ordered input list in
`inputs`, with a unique `id` per request, including explicit repeats. Every
measured repetition must cover it exactly, and every group must contain its
declared width. Truncated cycles and implicit final-group padding are rejected.

## Native input formats

The renderer recomputes figures from observations and excludes warmup. It
does not copy summary-rate claims or accept operator/microbenchmark reports.
Supported schemas:

- `granite.page-benchmark.v1`, from `tools/benchmark_pages.py`: selects the
  candidate's `width` from recorded request concurrency; reads `rounds`, request
  `wall_ms`, `completion_tokens`, reference hashes and actual finish reasons.
  Requires `corpus_sha256`. Stock harness observations without a finish reason
  remain unknown completion. A verified page requires an actual `stop`, the
  complete teacher hash, expected EOS and an output count below the limit.
- `granite.legacy-docling-benchmark.v1`, from `tools/legacy_benchmark.py`:
  requires matching static batch width and `input_manifest_sha256`; reads the
  retained batch end-to-end span and every request's output count, reference
  checks, finish and actual EOS. Model loading is excluded. Its batch duration
  applies to each member's latency and is never divided by batch size.
  The independent `inputs` metadata is captured before loading and outside
  native phase timers. Older artifacts without it cannot establish a full
  corpus cycle. Use the explicitly padded manifest for report measurements;
  `--pad-final-batch` is only a smoke option and does not add source input IDs.

Every artifact must have `status: complete`, no errors, matching precision and
at least one measured observation. Nonfinite, zero/negative duration, invalid
counts and inconsistent reference/verified flags are rejected. Warmup-only,
unrun, source-reported and kernel-only results are not rendered.
Measurements explicitly marked `timing_qualified: false`, either at the top
level or in their fingerprint, are rejected too. This excludes the adapter
smoke runs performed during background compilation and separate memory probes.

For other retained runners, an explicitly curated artifact may use
`granite.measured-page-benchmark.v1` with these required fields:

```text
schema: granite.measured-page-benchmark.v1
status: complete
origin: local-measured
scope: end-to-end-pages
precision: BF16 | F16 | Q4_K_M/F16
corpus_sha256: exact fixed-manifest SHA256
inputs: ordered nonempty array of {id: unique fixed-corpus request ID}
settings:
  width: actual request concurrency or static batch size
  width_kind: request concurrency | static batch
  cache_prompt: boolean
  repetitions: positive integer
  max_tokens: actual positive output limit
  token_count_convention: verified source/API contract, including EOS convention
rounds:
  - repetition: measured repetition index
    warmup: boolean
    wall_seconds: positive measured group span
    requests:
      - case_id: fixed corpus case ID
        wall_seconds: positive measured complete request span
        output_tokens: actual nonnegative integer
        quality: exact_ids | exact_output | different | unchecked
        finish: eos | stop | length | unknown
        verified_complete_page: boolean, supported by finish/fidelity/limit
```

This is a measurement interchange format, not a way to enter source-reported
figures. Retain the original evidence and its derivation beside the curated
artifact. `exact_ids` means a full comparison including actual EOS to the pinned
BF16 teacher; `exact_output` means its full unnormalized output hash matches.
Neither establishes semantic accuracy or zero extraction errors. A different
hash is a different output, not an independent quality score. Partial cell
scorers are not complete-output references.

## Generate after review

```sh
python3 tools/render_benchmark_report.py /absolute/evidence/report.json --check
python3 tools/render_benchmark_report.py /absolute/evidence/report.json \
  --output /absolute/reviewed-report/index.html
```

An existing HTML file is never overwritten. The CLI writes nothing with
`--check`. Source artifact paths are relative to the manifest; absolute paths
also work. Obtain their checksums with `sha256sum`.

The primary time is the median full-corpus cycle: sum each repetition's measured
group spans, then take the median across repetitions. The primary rate is all
measured requests divided by the summed group spans. Output tokens/s likewise
uses total output tokens over that span, never a mean of per-request rates.
Gufo HTTP `completion_tokens` excludes terminating EOS, whereas the legacy
adapter's raw generated-ID count includes actual EOS. These counts are retained
without normalization. The page labels API versus raw tokens/s and the JSON
records `token_count_convention`; the one-token-per-request difference is not
an engine speed result. For standalone or Gufo-hosted Loom, an optional candidate
`token_count_convention` records the separately verified server usage contract;
without that evidence, EOS inclusion remains explicitly unestablished. Curated
sources require this description in their settings.
The JSON retains the separate request median, request count, cycle order,
per-round numeric observations, fidelity/finish counts and verified-page rate
(absent unless every page qualifies).

The embedded download contains those actual measurements, the reviewed method,
source filenames and full SHA256 digests. Apart from explicitly selected reviewed
cells, it excludes raw fingerprints, image data, prompts, full output text, input
IDs and generated token sequences. Original
artifacts stay in private evidence storage. No host/platform-wide claim is
inferred from a model result, and no operator speedup is presented as page gain.

Review the final data and HTML before copying into the directory served by the
existing NAS Tailscale 8444 handler. This tool neither publishes nor changes that
handler or any service.
