# Loom comparison and portable optimization candidates

Source review, complete generation/cache/HTTP qualification and matched
capacity measurements completed on Gufo 0.39.0 on 2026-12-04. Eight-row AR
capacity improves completed-request throughput over four rows by 20.7% for
Docling and 17.7% for Vision, with unchanged complete outputs. Isolated speed
benefits for image spans and residual/RMS fusion remain unestablished. See
[the actual page measurements](BENCHMARKS.md).

Gufo 0.40.0 was released during this work. Main now targets that release;
its rebuild and affected host/performance checks are pending. It embeds
Loom 0.3.0/e2c41a7 and requires the official0.3-series package. The historical
0.39/embedded0.2 results below remain separately labelled; do not feed its
0.2 package unchanged to0.40 or relabel its measurements as latest.

Loom is an existing, credible Granite Vision serving option. The native work
still supplies a different contract: the original BF16 checkpoints and HF
preprocessing/arithmetic, plus Docling's trained MTP heads. The published Loom
Vision package uses Q4_K_M language weights and an F16 projector. Faster
execution of that package would not by itself establish an equal-precision
runtime improvement or equal paper extraction quality.

A read of the official loom-fun Hugging Face model catalog on this date found
the Vision package and its GGUF origin, with no Docling package returned by
the `docling` search. This is a catalog observation, not a claim that no one
has an unpublished implementation.

## Exact sources and compatibility

| Component | Pin or artifact |
| --- | --- |
| Current release target | `v0.40.0`, `37f2000f4a46aea9a63e481c1fa26c7b014d4f21`; fresh checks pending |
| Current Gufo's Loom runtime source | hrx-system `e2c41a720363911c04606ce0f4417e2d55630352`, SDK 0.3.0 |
| Historical measured Gufo release | `v0.39.0`, `ca42c1761cc900cd823961e58d9c02ee9bf86133` |
| Historical Gufo's Loom runtime source | hrx-system `0cd370f2baaa0cfef47cc23007f1a109906f8a52`, SDK 0.2.0 |
| Current Vision Loom package | `83ee802d8f43ee5babdaed291d6781d9cc3babe1`, SDK 0.3.0 |
| Official SDK 0.2 package tag | `v0.2.0` → `85b5ca75467b8a16bac404c35c9c11793e4f6e26` |
| IBM base checkpoint | `ibm-granite/granite-vision-5.0-4b@3f336654d2c97e104c69039dbaa86aad50754069` |
| GGUF origin | `loom-fun/granite-vision-5.0-4b-GGUF@6b70f60a5a8666630cdb285e6a878d9d2b3f6d4a` |
| Language weights | Q4_K_M, 2,099,508,800 bytes; SHA256 `4e5f315f4e3d0618429f22b3e8806a6b952a46061dda4195317ba2aed887172b` |
| Projector weights | F16, 1,162,348,960 bytes; SHA256 `a7dbc6f970db0fc056bfbfb2f4222c62fd558318df62912098945a3d6f7bd52c` |
| Loom source reviewed | loom-skills `87f128799cbf7c9d6f863edeaf6018ef0a2dd6c0`; the package records generator `674aa6811c374d5c59939a6bc547d0995d2added` |
| Published standalone 0.2 reference | PyPI Linux wheel SHA256 `5148f9e3a264af400ec4bae38bd7b06bf551d28cc33b7a61d67f7bcefa590438` |

All `.loom` programs in the official 0.2 tag are byte-identical to those in
the retained current 0.3 package. SDK metadata and presets differ. Both tags
refer to the same GGUF files. The package REPORT records combined program
hash `633a687ec8d6f0ec562d3d0fa125f50759b46a0175ec63bae03b7beb4ec6c09b`
using its stated generator-line exclusion. See the immutable
[current card](https://huggingface.co/loom-fun/ibm-granite-granite-vision-5.0-4b-loom/blob/83ee802d8f43ee5babdaed291d6781d9cc3babe1/model.json),
[0.2 card](https://huggingface.co/loom-fun/ibm-granite-granite-vision-5.0-4b-loom/blob/85b5ca75467b8a16bac404c35c9c11793e4f6e26/model.json),
and [package report](https://huggingface.co/loom-fun/ibm-granite-granite-vision-5.0-4b-loom/blob/83ee802d8f43ee5babdaed291d6781d9cc3babe1/REPORT.md).

Gufo 0.39 compares the major/minor SDK series and rejects a 0.3 package on
its 0.2 runtime. Its native model installer selects the matching tag. Thus
the retained 0.3 bundle cannot be given unchanged to this Gufo release.
The official 0.2 source package is prepared at
`/tmp/gufo-loom-package-v0.2.0` on NAS and compute, with read-only parameter
symlinks to the already verified retained GGUF files. No weights or upstream
metadata were edited. See
[SDK check](https://github.com/gufo-org/gufo/blob/ca42c1761cc900cd823961e58d9c02ee9bf86133/src/models/loom/loom_package.hpp#L96)
and [installer revision selection](https://github.com/gufo-org/gufo/blob/ca42c1761cc900cd823961e58d9c02ee9bf86133/src/models/loom/loom_source.hpp).

Gufo 0.39's Loom runner supports image input: it advertises vision when the
package exposes images, retains media offsets and image identities, and
projects images before prefill. The documentation's unsupported image
generation packages are a separate capability. This is source-verified and all three runtime controls now pass complete C1
image requests with actual stop and matched full-response/SSE hashes. See
[runner descriptor and preparation](https://github.com/gufo-org/gufo/blob/ca42c1761cc900cd823961e58d9c02ee9bf86133/src/models/loom/loom_runner.cpp#L220)
and [image projection](https://github.com/gufo-org/gufo/blob/ca42c1761cc900cd823961e58d9c02ee9bf86133/src/models/loom/loom_runner.cpp#L760).

## Mechanisms and actions

`L` below denotes the immutable
[published language program](https://huggingface.co/loom-fun/ibm-granite-granite-vision-5.0-4b-loom/blob/83ee802d8f43ee5babdaed291d6781d9cc3babe1/program/llm.loom).
Kernel names identify exact definitions, rather than a claim about all Loom
models. A source-reported gain is not a measurement of our implementation.

Historical0.39 qualification includes the combined source-built width-4 module
`e9576ff329f3946632d2aabc99c52fba5d7d5a938d5ddc3638c72d9912d0bd54`:
all 13 final correctness gates pass, including complete AR/MTP generation,
cache isolation and six clean Gufo server lifetimes. The separate width-8
module passes all nine focused gates and matched capacity timings; main now
contains its exact 28-file production source identity. The fresh 0.40 package
must pass its own host checks. A combined correctness result or source
equivalence does not establish an isolated speed benefit for image spans or
residual fusion.

| Observed Loom mechanism and evidence | Corresponding native path | Applicable action or prepared implementation | Correctness and speed status |
| --- | --- | --- | --- |
| Q4_K_M weights and Q8 scratch activation inputs; `L:g_mv_q4_k_k2560_t4_q8_r1` and related variants | Full BF16 weights in HIP device storage; BF16 hipBLASLt products | Retain Loom as the quantized candidate. A native quantized path would need separately generated artifacts and quality qualification; copying these kernels would change our precision contract. | Published package gates target the same GGUF in llama.cpp, not original HF BF16. No equal-precision speed claim. |
| Shared weight traversal for several decode rows, including `L:g_mv_q4_k_k2560_t4_q8_r1`, t8/t16 and fused SwiGLU variants | Baseline runner uses independent serial scheduling; the source-built candidate shares BF16 matrix rows | Combined BF16 matrix rows retain per-request KV, canonical RMS and Q1 attention. Width 4 and width 8 remain distinct candidates. | Both source-built capacities pass their final 0.39 correctness gates. At logicalC8, width8 improves full-page throughput 20.7% for Docling and 17.7% for Vision over width 4, with identical reference outputs. Fresh0.40 results remain separate. |
| Paired gate/up GEMV plus SwiGLU, `L:g_mv_q4_k_k2560_swiglu_q8_r2` and `_t4_q8_r2` | Two BF16 Linear calls then an explicitly rounded SwiGLU kernel | Candidate for a future BF16 epilogue or combined projection, preserving separate gate/up and activation rounding. Profile before implementing new GEMV kernels. | Not implemented; published quantized fusion is not directly compatible with BF16 HF arithmetic. |
| One dispatch handles image token rows: `L:g_embed`, `L:g_deepstack` | `Runner::Images` originally submits one HIP copy or memset for every image token and every injection stream | **Compiled candidate:** group contiguous image token positions into spans and copy identical BF16 bytes using existing HIP operations. Isolated patch `native-image-spans-final.patch`. | CPU build/diff checks pass. Complete output hashes/counts match the control for Docling p5 and Vision chart-summary, both actual finish `stop`. The combined source-built candidate also passes all 13 final gates. Isolated image-span speed remains unmeasured. |
| Fused residual add, RMS and row scaling, `L:g_post_add_norm_rs_live`, `_noh`, `_lv` | Separate Add then RmsNorm after attention in `detail::Layer` | **Compiled candidate:** `AddRmsNorm` shares the existing RMS reducer and launch geometry, preserving BF16 scale/add rounds. The candidate uses it only for `rows == 1 || canonical_norm`; observers and wider ordinary prefill retain the original sequence. Patch `native-residual-rms-final.patch`. | All 24 primitive cases pass exact residual/normalized bytes, including in-place buffers. Decode primitives improved, wider prefill primitives regressed and were excluded. The combined source-built candidate passes the final full-model gates; isolated fusion speed and matched combined timing remain unmeasured. |
| Long-context GQA reads K/V once while evaluating five query heads; `L:g_attention_split`, threshold 4096 visible tokens; `decode.attn.kv_once.d64` | Pinned AOTriton BF16 attention, with Q1 invocation for target verification | Profile decode at 2k and 32k. A new grouped-KV kernel is an isolated future path with full HF gates; do not replace AOTriton during correctness work. | Their same-port A/B reports +12.2% / +11.8% decode at 32k, split kernel 402→320 microseconds/layer, no short-context gain. Source-reported, not measured here. |
| Specialized vision WMMA GEMM, WMMA attention, patch GEMM and reused Q/K/V row scale | hipBLASLt, AOTriton and MIOpen already supply native matrix/convolution kernels | Profile patch projection, vision FFN and attention separately; compare measured kernels before assuming an unimplemented matrix path. Reusing an F16 row scale is specific to their arithmetic. | Their encoder A/B is 1.06–1.5 s→0.20 s for 640×480, five tiles, tested against NumPy/ref_vit. This is not a BF16 HF exactness result or comparison with our vendor kernels. |
| Compiled device control program, `L:command.def @llm_advance`, invokes the full layer sequence and `g_head_select` | Host submits each HIP operation; greedy argmax already runs on the GPU, then copies the selected token | Residual fusion and image spans reduce host submissions now. A larger graph/captured decode path needs measured host gaps and stable KV/buffer contracts first. | Device control is observed in source. No unsupported claim that the driver alone makes the native vendor library path faster. |
| Active completion wait, eagerly backed fixed pool, supported preload mode | Native BF16 weights already uploaded into device memory at model load | Gufo's Loom embed already defaults to `completion_spin_ns=4294967295` and fixed backing; it chooses preload when memlock is insufficient. Run without disk cache for this control. Native weight preload is already equivalent. | Configuration/source verified; not a new native optimization. Disk checkpoint images force elastic backing and must be a separate benchmark. |
| Explicit batch/chunk/mask invariance gates in package REPORT | Native full-prefill and strict continuation restrictions reflect observed shape-dependent rounding | Keep per-query and chunk/row permutation regression checks alongside HF full outputs when relaxing those restrictions. | Portable validation lesson. Do not relax our oracle or label their near-tie gate as exact HF parity. |

Primary detail for the grouped-KV choice is
[Granite scope metadata](https://github.com/loom-fun/loom-skills/blob/87f128799cbf7c9d6f863edeaf6018ef0a2dd6c0/skills/loom-kb/arch/llm/dense/granite/scope.json).
The encoder measurements, kernel choices and known preprocessing differences
are recorded in
[vision porting notes](https://github.com/loom-fun/loom-skills/blob/87f128799cbf7c9d6f863edeaf6018ef0a2dd6c0/skills/loom-kb/arch/vision/porting.md).
Gufo's wait/pool/memlock choices are in its
[embedding implementation](https://github.com/gufo-org/gufo/blob/ca42c1761cc900cd823961e58d9c02ee9bf86133/src/models/loom/embed/loom_text_embed.c#L226).
Its own
[HRX migration measurements](https://github.com/gufo-org/gufo/blob/ca42c1761cc900cd823961e58d9c02ee9bf86133/docs/internal/hrx-migration.md)
are a reason to measure rather than assume that swapping the native driver
alone helps an existing HIP computation.

The historical isolated image-span control compiled against the installed 0.39 SDK, with
source digest prefix `26e0cb1d26cd`, in
`/tmp/gufo-loom-media-spans-final-modules` on compute. The RMS candidate compiles
separately with digest prefix `88526438a817`, in
`/tmp/gufo-loom-residual-rms-final-modules`. The independent control is
`/tmp/gufo-loom-final-control-modules`, prefix `db73cf3b4dd4`. All include the
final formatted double-rsqrt reducer, greedy descriptor, model/session
validation, required cache `info` callback and final tokenizer schema framing.
These controls used the earlier wheel-derived dependencies. They are retained
as historical experiments, with no current release or headline measurement
claim. Current timing plans use the source-built baseline (`64ijnnz…`, module
`4564da6c…`) and combined width-4 candidate (`32wvpd…`, module `e9576ff3…`),
with the separate source-built width-8 candidate (`ylms0g…`, module `5127c856…`)
conditional on its gates. Full source/module identities are recorded in the
final build manifest and `STATUS.md`. No individual experiment establishes
an isolated per-optimization speed benefit.
Earlier candidates and bundles are superseded private experiments.

Exact original/new image submission counts from the prepared real token
positions are below. They count the initial embedding operation and every
deepstack stream. Copy bytes and target token positions are unchanged.

| Inputs | Image rows / contiguous spans | Original submissions | Candidate submissions |
| --- | --- | --- | --- |
| Docling pages 1–4, each | 3328 / 13 | 13,312 | 52 |
| Docling page 5 | 1792 / 7 | 7,168 | 28 |
| Vision seven crops | 810–1404 / 1 each | 7,290–12,636 | 9 each |

These are API counts, not measured time or a claim that image injection is
the main bottleneck. Validation must cover clipped prefill ranges that start
or end inside a span, marker gaps, multiple images and complete generation.
RMS validation must compare both residual bytes and normalized bytes against
unfused operations for real hard rows, rows 1/2/3/4/1819 and both hidden widths.
Run the observer-free path too: an observer intentionally uses the control.
An isolated `rms-probe/` harness in the evidence directory checks separately
submitted operations against the fused operation, including in-place residuals,
canonical and ordinary geometry, both widths and rows 1/2/3/4/17/1819. It also
retains three alternating primitive timing samples after warmup. Its timings
must not be presented as complete model speedups.
The final probe is at
`/tmp/gufo-loom-rms-probe-final-build/rms_fusion_probe`. It passed all 24 GPU
primitive cases. Final source snapshots contain no binary numeric activations and preserve
the independent five-page proof's original source identities unchanged.

The bounded window retained raw primitive timings under active CPU source-build
load. Canonical decode rows 1–4 saved roughly 1–1.5 microseconds per operation;
wider ordinary prefill was slower, including the 1819-row and 17-row cases.
The candidate therefore excludes that slower path. These are primitive
observations, not model speedups. Raw samples and the rejected path remain in
`rms-primitive-validation.json` and its JSONL capture in private evidence.

Image-span validation used native Gufo server lifecycle and the explicitly
patched finish-reason client, cache off, AR, one session and context 8192.
Docling p5 produced 1899 visible completion tokens on both candidates; Vision
chart-summary produced 434 on both. Both pairs had identical complete output
hashes and actual finish reason `stop`. Their one-shot timing differences are
unqualified under CPU build load; they do not establish an image-span speed
gain. The private report is `image-span-validation/report.json`.

## Benchmark matrix and prepared configurations

Use the workload, warmup, precision and EOS rules in
[BENCHMARK-PROTOCOL.md](BENCHMARK-PROTOCOL.md). Keep three production choices
visible: native BF16 Gufo, standalone Loom, and Loom inside Gufo. Include two
SDK controls so a change of Loom version does not masquerade as Gufo overhead.

| Candidate | Runtime | Package | Purpose |
| --- | --- | --- | --- |
| Native Gufo | Gufo 0.39 + extension commit | Original HF BF16 Vision; Docling AR and MTP separately | HF fidelity and complete paper throughput |
| Standalone Loom 0.2 reference | Verified PyPI 0.2 wheel | Official 0.2 tag, same GGUFs/programs | Closest available SDK-matched standalone control |
| Loom in Gufo 0.39 | Source-built embedded SDK 0.2 | Same official 0.2 tag | Host/scheduler/API integration comparison |
| Standalone Loom 0.3 | Retained published runtime | Retained current 0.3 package | Current Loom alternative and SDK version control |

Standalone Loom 0.3 uses the documented native `--parameter_mode=file` default. Its pinned runtime rejects the older `preload` spelling; `direct` means uncached aligned disk reads, not eager residency. Runtime parameter activation separately uploads and retains active device storage. Actual 0.3 registration was inspected with `/v1/status`, including active primary/image components and fixed backing. The rejected preload control is archived and contributes no inference measurement. Source: [`parameter_util.c:22–58`](https://github.com/ROCm/hrx-system/blob/e2c41a720363911c04606ce0f4417e2d55630352/runtime/src/iree/tooling/parameter_util.c#L22).

The standalone 0.2 executable is ready at
`/tmp/gufo-loom-reference-0.2/bin/loom-serve` on compute. It was packaged under
`/tmp` from the exact published wheel with a pinned Nix recipe, without a
profile or host switch. `--help` and `--version` pass, but its version banner
says `development (commit unknown)`. Preserve the wheel hash and recipe;
do not report its embedded source commit as attested. Gufo's embedded source
pin is known. Compiler/build differences remain a limitation of a pure
host-overhead attribution even with the same SDK series.

`/tmp/gufo-loom-comparison-evidence/controls.json` records exact launch and
client argv arrays, runtime binary/module hashes, native source identities,
cache options and result paths for six controls (native baseline, each isolated
optimization, Gufo Loom 0.2, standalone 0.2 and standalone 0.3). The updated
shared client validates the exact imported harness SHA256. The reviewed
finish-reason enhancement in [Gufo PR 1621](https://github.com/gufo-org/gufo/pull/1621)
is explicitly used from `/tmp/gufo-serving-finish-reason`, SHA256
`6e85eec69a7aa6852472a79f7ddad0ae7505171a47fbbe0bc6518e31294db623`,
instead of the stock file. It records actual stop/length/tool-call reasons;
an absent reason stays unknown. An extra
public shallow release clone was verified separately; no NAS credentials or
agent forwarding were copied to compute. No client wrapper or source-check
bypass was added. These source/configuration records contain no measured speed
claim; completed, timing-qualified run artifacts supply actual results for the
visual comparison.

Prepared deployment documents in `/tmp/gufo-loom-comparison-evidence/` use
Loom's native deployment overrides rather than editing its published card:

- `loom-0.2-cache-off.deployment.json`, referencing the official tag package.
- `loom-0.3-cache-off.deployment.json`, referencing the retained package.

Both set four initial and maximum sessions, zero automatic session/prefix
cache, zero cache target bytes, no draft, and a 4096 output default. The native
0.2 parser explicitly supports those fields in
[configuration.c](https://github.com/ROCm/hrx-system/blob/0cd370f2baaa0cfef47cc23007f1a109906f8a52/loom/src/loom/serve/server/configuration.c#L388).
All three runtimes now pass complete C1 p3 image captures with actual stop and
matching full-response/SSE hashes. The published preset and its context
capacity remain intact.

The subsequent standalone 0.3 original four-row/fixed-pool logical-C8 attempt
remained idle with eight queued and zero active requests. It was intentionally
interrupted: outer exit 130, followed by clean native server exit 0. No final
`pages.json` or throughput result exists for it. Source-supported admission
paths do not prove that this observed workload queues through four; measure
the unchanged default C4 control separately and preserve the interrupted run.

Separate native eight-row candidates preserve the old controls and use explicit
run labels and configuration fingerprints. Gufo's fixed pool becomes 262144
token positions for eight 32768-token sessions. Standalone's prepared elastic
32 GiB budget is a shared backing policy, not measured usage or an eager memory
reservation. Those elastic variants remain held and unqualified for the exact
residency-applicability review of ROCm/hrx-system issue 3611. Neither a runtime
fix for that issue nor a fix for the original idle C8 stall is claimed.

Actual physical width needs independent evidence. The deployed Gufo Loom
runner does not assign `TextDecodeStep.execution_plan`, so usage can retain
serial / width 1 even after a native batched call; this source gap also exists
on the audited latest main. [Gufo issue 1643](https://github.com/gufo-org/gufo/issues/1643)
records the defect and subgroup cases that a truthful fix must cover. Preserve
raw usage values and mark physical width unknown rather than copying the
configured eight sessions into them. The existing upstream eight-row embed
probe is backend text/logit evidence when separately built and qualified; it
is not automatic image-HTTP packet evidence. Standalone has native `/logz/stream`
telemetry: one excluded bounded reader can witness actual `epoch`, packed,
eight spans, zero prefill, eight decode tokens and one traversal. It needs no
startup tracing flag, and runs outside headline timing.

The card's `max_tokens: 4096` is a default, not a hard model ceiling. Both
SDKs accept an explicit request `max_tokens` or `max_completion_tokens` and
replace it, subject to normal context/pool admission. Complete Vision runs
can therefore request 16384 tokens on every candidate without editing the
card; 4096 is only an optional matched smoke limit. See
[SDK 0.2 request parsing](https://github.com/ROCm/hrx-system/blob/0cd370f2baaa0cfef47cc23007f1a109906f8a52/loom/src/loom/serve/service/text/chat.c#L1299)
and [SDK 0.3 request parsing](https://github.com/ROCm/hrx-system/blob/e2c41a720363911c04606ce0f4417e2d55630352/loom/src/loom/serve/service/text/chat.c#L1337).

After the GPU owner grants a lease, start each alternative separately using
`runtime-test` on compute. For example:

```sh
~/.local/bin/runtime-test --allow-gpu /dev/dri/renderD128 -- \
  /tmp/gufo-loom-reference-0.2/bin/loom-serve \
  --model=/tmp/gufo-loom-comparison-evidence/loom-0.2-cache-off.deployment.json \
  '--device=amdgpu://?completion_spin_ns=4294967295' \
  --pool_backing=fixed --parameter_mode=preload --listen=127.0.0.1:18990

~/.local/bin/runtime-test --allow-gpu /dev/dri/renderD128 -- \
  gufo serve llm --model /tmp/gufo-loom-package-v0.2.0 \
  --sessions 4 --context 32768 --cache-ram-bytes off \
  --speculative off --max-tokens 16384 --temperature 0 --port 18991
```

Gufo's 32768-token per-session limit with four sessions commits a 131072-token
pool, matching the published fixed Loom preset's total native-context pool.
Standalone still advertises 131072 per request; cap this workload at 32768
including output and record both advertised limits. This avoids silently
comparing Gufo's four full native contexts against standalone's one shared
native-context pool. Record the observed memory/plan rather than assuming it.
Disk cache is omitted; adding it would force Gufo's Loom pool to elastic.
This host's observed soft/hard memlock limits are both 8 MiB, so Gufo's native
embed selects preload, matching the explicit standalone setting.

Use `tools/benchmark_pages.py --endpoint-profile openai` for standalone and
`--endpoint-profile gufo` for both Gufo candidates. Reuse the matched eight-request manifest covering the same seven unique
Vision image/task cases and canonical prompt text already proven equivalent by the
native tokenizer. Set greedy decoding, explicit output ceiling 16384, C1/C2/C4
and warm the actual corpus/group shapes for complete-output qualification.
Use 4096 only for an explicitly bounded smoke run. Capture readiness, model and status/plan
responses, model load time, client TTFT, complete latency, completion tokens,
finish reason and unmodified outputs. Score extraction errors and complete
verified requests separately from throughput. Native BF16 versus Loom Q4 is
a quality/speed tradeoff; same-package standalone versus Gufo is the closer
integration comparison.


SDK 0.2's native `/readyz` is process health, so HTTP 200 alone does not establish
model registration. The first `/ready` attempt returned 404; a subsequent
health-only attempt was explicitly rejected while registration was still
`preparing`. Neither submitted an inference request. The passing control uses
Gufo's unchanged `Server`, then the exact upstream native
[`wait_status(..., model=..., phase="idle")`](https://github.com/ROCm/hrx-system/blob/0cd370f2baaa0cfef47cc23007f1a109906f8a52/loom/src/loom/serve/testing/loom_serve_testing/http_harness.py#L43)
helper, followed by an explicit registration-ready/no-error assertion.
Process-health readiness and completed model registration times are recorded
separately. The bounded helper extraction and both rejected startup results
are retained; no new polling/server implementation was introduced.

The identical C1 p3 text reports 1909 API completion tokens in standalone
Loom 0.2 and 0.3, versus 1908 in Gufo-hosted 0.2. Exact content retokenization gives
1908 and no EOS token. Both pinned Loom versions increment their output
counter before terminal handling and skip special tokens in text decoding;
Gufo stops before publishing EOS and counts published IDs. Label token rates
**API completion tokens (standalone includes EOS; Gufo excludes EOS)** and
preserve raw counters. Completed-request throughput and output hashes avoid
this accounting difference. See
[Loom's counter/terminal order](https://github.com/ROCm/hrx-system/blob/e2c41a720363911c04606ce0f4417e2d55630352/loom/src/loom/serve/service/text/session.c#L241)
and [Gufo's terminal selection](https://github.com/gufo-org/gufo/blob/ca42c1761cc900cd823961e58d9c02ee9bf86133/src/serving/text/text_generation_scheduler.cpp#L1845).
The full source/hash proof and CPU replay are retained in
`/tmp/gufo-loom-comparison-evidence/TOKEN-ACCOUNTING.md`.

For native optimization A/B, use one corrected native source baseline,
then image spans alone, then RMS fusion alone, then their combination. Rebuild
the same dependency set and keep generated outputs identical to that baseline
and the independent teacher. Do not compare stale candidate trees against a
new numerical baseline. Repeat timing only once the gates pass.

## What the public speed figures measure

The supplied post quotes 89.8/77.3/40.9 tok/s and 310.3 aggregate. The immutable
current README reports 88.8/76.8/40.0 and 315.1. Record the source revision:
these are different published observations, not a local regression result.

The card says its short/context decode rates are text workloads, without
images, with no draft model. It uses client timing for Loom and server timing
for llama.cpp, the same GGUF and runner type, and separate jobs/dates; the
llama.cpp baseline was not remeasured for the December 2 Loom run. Its roofline
assumes 228 GB/s and 44 TFLOP/s at 85 W; the actual run's device/power state is
not recorded. Its reported noise band is ±3%. See
[immutable README methodology](https://huggingface.co/loom-fun/ibm-granite-granite-vision-5.0-4b-loom/blob/83ee802d8f43ee5babdaed291d6781d9cc3babe1/README.md).

The four-stream script counts only the overlap window when **all four
streams are already decoding**. It excludes prefill/ramp-up and tails.
Complete academic-page throughput includes those costs. Never compare its
315.1 steady decode number against an aggregate end-to-end page rate as if
the timer boundaries were equal. The exact definition is in
[c4_steady.py](https://github.com/loom-fun/loom-skills/blob/87f128799cbf7c9d6f863edeaf6018ef0a2dd6c0/skills/loom-benchmark/scripts/c4_steady.py).

Once image results are qualified, run a separate text control using the
published benchmark scripts and identical short, ~2k, ~32k prompts plus fixed
output lengths. Keep their steady decode results separate from the page
benchmark. Gufo's own prior Loom measurements found 99–105% of standalone
0.2 decode across its tested packages, which makes Loom in Gufo plausible;
that is not a measurement of this package or this host. See
[Gufo's published benchmark definition](https://github.com/gufo-org/gufo/blob/ca42c1761cc900cd823961e58d9c02ee9bf86133/docs/internal/models/loom/BENCHMARKS.md).

Quality differences also include projector precision and preprocessing:
Loom's porting notes describe a GPU resize approximation with about 0.2% of
Pillow output pixels one unit away, ignoring EXIF orientation and dropping
alpha like llama.cpp. Our pinned HF path uses its actual torchvision
preprocessing. Assess the actual requested paper task; do not attribute every
difference to Q4 alone.

The Loom program is MIT licensed; GGUF weights retain the upstream model
license. The candidates above are independent adaptations of mechanisms,
not copied quantized kernels. Published reference binaries remain benchmark
controls, never opaque dependencies in the native extension submission.


## Targeted quality comparison and prompt framing

Three deliberately selected historical problem pages were replayed with the
same current image bytes and official `tables_html` user task as the BF16
teacher. The official Loom 0.3 Q4_K_M/F16 package produced complete responses
with actual finish reason `stop`; each untimed private full capture matched
the canonical SSE harness content hash. Active CPU build load means these
runs establish quality evidence, not headline speed.

| Selected page | Official Loom Q4 pipeline | Original BF16 teacher, matched by native Gufo |
| --- | --- | --- |
| p3 triangular correlation table | 76 keyed-cell discrepancies | 1 keyed-cell discrepancy |
| p1 regression table | 0 after faithful all-cell HTML-to-GFM projection | 0 under the same projection |
| p4 two ranking panels | 0 | 0 |

This is the unchanged historical partial keyed-cell scorer. It ignores many
labels, captions and structural properties, normalizes several glyphs and
industry labels, and aligns rows dynamically. The full five-page denominator
of 786 counts nonempty gold cells, while discrepancies can also occur in gold
blanks. These selected cases are not a population-wide accuracy estimate.
For p1, raw HTML scores 126 discrepancies for both pipelines because its HTML
branch does not split coefficient/SE pairs. Retaining every cell in GFM lets
the scorer's existing Markdown branch perform that split; no gold, scorer,
columns or input values were changed.

Actual visually reviewed p3 examples survive the improved Q4 task: variable1,
correlation2 is blank in the article but Q4 writes `1`; variable3,
correlation1 prints `0.29` but Q4 writes `−0.29`. BF16 preserves both. Both
pipelines still fail variable12's diagonal: the source prints `1`, Q4 writes
`0`, and BF16 leaves it blank. Conversely, the old p1 doubled digit and the
old omitted second p4 panel are fixed by the current Q4 crop/task too. Those
workflow improvements cannot be attributed to precision.

The official Loom package also renders eight spaces after the user role
before an image. CPU replay of its exact source and tokenizer identifies
one additional token, id260, before the image embeddings; this is not BOS.
All other nonimage token IDs match the HF teacher in the three cases. Source
`program/control.loom:chat_message` selects the full `user_prefix` when an
image is present; its `vision_prepare_input` tokenizes this preceding segment.
The pinned generator deliberately follows llama.cpp here: `starter/vision/build_vision.py:48–55` explains that llama-server converts image part lists to string content with the full indented prefix, while `starter/chat_probe.py:682–710` records that HF Granite lists render without it. This is a declared fidelity target difference, not an unexplained runtime bug. Observed prompt counts match the replay: p3 1411 versus1410, p1 1321 versus1320,
and p4 1471 versus1470. Therefore the official-package result is a matched
crop/task pipeline comparison, with explicit framing, vision preprocessing,
projector-precision and runtime confounds; it is not isolated quantization
causality.

Both isolated framing controls now pass. BF16 with exactly token260 inserted
before the first image placeholder, with its attention mask extended and all
other preprocessing hashes/versions unchanged, produces the same complete
1757 generated IDs/EOS as the original BF16 teacher. The copied Q4 package
with only eight user-prefix spaces removed now has 1410 input tokens and
produces byte-identical complete 1909-token output to the official package,
independently hash-matched to the canonical SSE harness with actual `stop`.
All other Q4 source/metadata files and weight locks are preserved; verified
weights are linked and opened only for reading. This exact prefix difference
explains none of the observed p3 quality gap. The other pipeline differences
still prevent isolated quantization causality.

Private reviewed example snippets, capture hashes, source patches and framing
proofs live under `/tmp/gufo-ibm-cell-quality`; full paper outputs are kept
outside source history. The primary p3 source is Soda and Zaheer (2012),
[A network perspective on organizational architecture: performance effects of
the interplay of formal and informal organization](https://sms.onlinelibrary.wiley.com/doi/abs/10.1002/smj.1966),
Strategic Management Journal 33(6):751–771, Table 1 on printed p764.
