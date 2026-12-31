# Upstream Gufo audit

Audit date: 2026-12-04. This independent audit used CPU-only checks while the
IBM implementation and GPU qualification continued. It makes no claim that
Gufo's scheduler, cache or numerical code caused an IBM model discrepancy.

Sources: deployed v0.39.0
[`ca42c1761cc900cd823961e58d9c02ee9bf86133`](https://github.com/gufo-org/gufo/tree/ca42c1761cc900cd823961e58d9c02ee9bf86133)
and the initial audited main
[`a23fa6357d44cdeb99dbb614217fc79e06810fee`](https://github.com/gufo-org/gufo/tree/a23fa6357d44cdeb99dbb614217fc79e06810fee).
Later follow-up source pins and merge states are recorded beside each finding.
No live services, model weights, user runtime directories or GPU workloads were
changed. All experiments used private paths under `/tmp`.

## Confirmed defects

| Finding | Impact | Confidence | Evidence |
| --- | --- | --- | --- |
| Testing ignores excluded model targets | Configuring a valid focused extension set with `BUILD_TESTING=ON` can fail before the desired test builds. | Reproduced on v0.39.0 without any external extension or weights. | [Issue #1615](https://github.com/gufo-org/gufo/issues/1615) |
| Template's Nix pin exposes API 0.1.14 while manifest requires 0.3 | Following the starter template's Nix route selects an incompatible host. | Original pinned production validator rejects; updated pin and exact matching-SDK module installation pass. | [PR #1616](https://github.com/gufo-org/gufo/pull/1616) |
| Diagnostics use fixed historical build provenance | `diagnose` reports the wrong engine version and C++ compiler; wrong compiler also enters the canonical fingerprint. | Installed executable, ELF compiler marker and source all checked. | [Issue #1617](https://github.com/gufo-org/gufo/issues/1617) |
| Installed registry releases absent from the current index receive no warning | `list` says ready and `update` says up to date although review policy promises a withdrawal warning. | Reproduced using a synthetic registry-installed record in a private module store. | [Issue #1620](https://github.com/gufo-org/gufo/issues/1620); synthetic fixture only. |
| Serving benchmark discards the terminal finish reason | A complete-output hash alone cannot distinguish an actual model stop from a token-limit stop. | CPU tests cover both endpoint profiles and a terminal empty-choice usage event. | [PR #1621](https://github.com/gufo-org/gufo/pull/1621) |
| Cache transfer pool invokes optional diagnostic callbacks unconditionally | A valid caller omitting `info` or `warn` can throw `std::bad_function_call`. | Existing fake-HIP test reproduces the failure; all four callback-presence combinations pass after guarding only the diagnostic calls. | [PR #1623](https://github.com/gufo-org/gufo/pull/1623) |
| Shared runner CLI drops image inputs | `prompt --image` and the first `chat --image` turn reach runner-only providers as text alone. | Request-recording CPU regression fails on unchanged main, then passes with ordered image bytes, retained history and explicit raw-image rejection. | [Issue #1638](https://github.com/gufo-org/gufo/issues/1638); [PR #1639](https://github.com/gufo-org/gufo/pull/1639) |
| Loom packed decode retains default serial execution metrics | Configured or actually submitted cohorts can be reported as serial / width 1, so response usage cannot establish actual physical width. | Source audit and a completed Gufo 0.40/Loom 0.3 runtime observation; no native cohort-width proof. | [Issue #1643](https://github.com/gufo-org/gufo/issues/1643) |
| Extension installer overrides native CMake parallelism settings | Its unconditional bare `--parallel` prevents `CMAKE_BUILD_PARALLEL_LEVEL` from selecting the requested job count. | Native CMake argv probes and red/green installer regression; all 63 extension-manager tests pass. | [Issue #1652](https://github.com/gufo-org/gufo/issues/1652); [PR #1653](https://github.com/gufo-org/gufo/pull/1653), merged December 5, 2026. |

### Focused test configuration

The independent reproduction selected no model extensions, removing Granite
from the failure entirely:

```sh
nix develop --command cmake -S . -B /tmp/gufo-upstream-audit-empty-cpu \
  -G Ninja -DENGINE_ENABLE_HIP=OFF -DBUILD_TESTING=ON \
  -DGUFO_BUILD_TOOLS=OFF -DGUFO_EXTENSIONS=
```

Discovery correctly excludes all 11 models, then
`tests/models/deepseek_v4_flash/CMakeLists.txt:43` calls
`gufo_target_extensions()` for an excluded target. The fatal message is
`registry: declared target gufo_deepseek_v4_flash was not defined by gufo_extension_target`.
Current main's [root test registration](https://github.com/gufo-org/gufo/blob/a23fa6357d44cdeb99dbb614217fc79e06810fee/CMakeLists.txt#L1376)
still includes DeepSeek and Flash-Next unconditionally. Other model-specific
links and generated `check-pr` dependencies need consideration in a complete
fix. No broad patch was attempted as part of this audit.

Working development configuration: retain discovery (`GUFO_EXTENSIONS=*`)
and build only the desired extension test target.

### Template pin

The original template pins Gufo
`ae7ef25f350650a94be2f798706895fa0c8aa80f`, API `0.1.14`, while
[`extension.json`](https://github.com/gufo-org/gufo/blob/a23fa6357d44cdeb99dbb614217fc79e06810fee/examples/extension_template/extension.json#L5)
requires `>= 0.3.0`. A configure-only `LANGUAGES NONE` project that calls the
pinned host's actual `gufo_extension()` validator reproduces the incompatibility.
Using released v0.39.0, API `0.3.65`, accepts the unchanged manifest.

The atomic patch updates only the template's Gufo pin and regenerated lock.
Validation:

- Updated template's Nix package derivation evaluates successfully.
- The exact updated template installs through deployed v0.39.0 and its matching
  SDK in a private module store; compilation, module verification, list and
  extension diagnostics pass. `template-model` registers as available.
- Current-main focused public-header and license-install template tests both
  pass (18.153 seconds total).
- Extension API policy check passes (`0.3.67`, 215 surface paths), and
  `git diff --check` passes.

No new model inference support is claimed: the upstream template is metadata
only. The parent agent authored and verified [PR #1616](https://github.com/gufo-org/gufo/pull/1616) through `mecattaf`.
It merged on 2026-12-04 as `d9839fe8e16c0467c23f594a7c2a9a6286078010`.

### Benchmark completion and optional cache diagnostics

[PR #1621](https://github.com/gufo-org/gufo/pull/1621) retains the last nonempty
finish reason already supplied by chat or raw SSE responses. A later
empty-choice usage event does not erase it. An absent reason stays unknown.
The focused CPU suite passes; this reporting fix changes no model decoding.
The IBM benchmark adapter records the exact imported harness SHA and requires
an actual `stop`, a complete reference hash and a result below the output limit
before reporting verified-page throughput.

[PR #1623](https://github.com/gufo-org/gufo/pull/1623) guards three optional
`info`/`warn` invocations in the host cache transfer pool. Admission limits,
allocation, refusal and cleanup remain unchanged. The existing fake-HIP test
fails on unpatched main and passes for neither, either and both callbacks after
the change. The source also passes the pinned formatter and API/title checks.
Both PRs were authored and verified as `mecattaf`. PR #1621 merged as
`acb3d058e3d4ed0e999b40f11d754ad961ab628a`; the pinned benchmark helper remains
byte-identical to that merged implementation. PR #1623 merged as
`c88477ef4b7907bac8e7691b027e518a3096fc6e` on 2026-12-04. The installed stable
release remains v0.39.0; these main-branch fixes do not change its version pin.

### Runner CLI image requests

[Issue #1638](https://github.com/gufo-org/gufo/issues/1638) records a shared CLI
request-construction bug: runner-only `gufo prompt --image` and the first
`gufo chat --image` turn omit the selected image bytes and `add_vision_id`.
[PR #1639](https://github.com/gufo-org/gufo/pull/1639) attaches ordered encoded
image bytes before text, keeps first-turn bytes in chat history, and explicitly
rejects unreadable files and raw text plus images. The extension API is unchanged.

The added request-recording regression fails on unchanged main `acb3d058`;
after the fix, the prompt parser and all three prompt/chat/bench dispatch tests
pass. Tests include binary bytes, multiple-image ordering, a leading empty
chat line and retained bytes after deleting the files. Format, source-layout
and extension-isolation checks pass. This is a CPU request-boundary proof,
not an image encoder result. The PR was authored and verified as `mecattaf`
and merged on 2026-12-04 as
`816c2f8a698f787b4bbdb8d928add81c500f1dc9`. Both the historical v0.39.0
artifact and the pinned v0.40.0 tag
`37f2000f4a46aea9a63e481c1fa26c7b014d4f21` predate that fix. The exact
[0.40 runner CLI](https://github.com/gufo-org/gufo/blob/37f2000f4a46aea9a63e481c1fa26c7b014d4f21/src/cli/runner_cli.cpp)
still constructs text-only runner requests despite accepting `--image`.
Use image-bearing HTTP requests for this release; CLI flag acceptance does
not establish image inference. This known CLI limitation does not block the
advertised and tested HTTP image path. No main-host build or expected-failure
GPU smoke is needed to establish the source-level limitation.

### Loom cohort execution metrics

[Issue #1643](https://github.com/gufo-org/gufo/issues/1643), authored and verified
as `mecattaf`, records a source-level observability defect on audited main
`816c2f8a698f787b4bbdb8d928add81c500f1dc9`. `LoomRunner::DecodeBatch()` executes
native cohorts but leaves each `TextDecodeStep.execution_plan` at its default
serial / width 1. The multi-token scheduler trusts that returned field.
Released v0.39.0 has the same missing assignment; neither source review nor
configured session count establishes actual physical width for a measured
image request. Preserve raw metrics and label width unknown without a native
cohort witness. The issue does not claim wrong outputs or failed batching.

A truthful fix must report each actual native subgroup, accounting for mixed
host/device paths, pending EOS, remaining budget and failed rows. Copying an
outer requested width into every returned step would hide those differences.
The existing fake embed test records submitted rows and offers a focused CPU
regression. A [runtime follow-up](https://github.com/gufo-org/gufo/issues/1643#issuecomment-7417900297)
records the same serial / width 1 reporting in completed Gufo 0.40.0 / Loom
0.3 image requests at logical C8 and configured sessions 8. Every timed request
actually stopped, and the owned server and outer command exited zero. This
confirms the reporting observation; it still does not identify native physical
width or establish a failure to batch. No patched regression is claimed.

### Extension build parallelism

[Issue #1652](https://github.com/gufo-org/gufo/issues/1652) and
[PR #1653](https://github.com/gufo-org/gufo/pull/1653) cover the native extension
installer's unconditional bare `cmake --build ... --parallel`. On the audited
main revision `ce1f379df9d353b5800b0ce78ee3f24bc59095ff`, that explicit option
overrides `CMAKE_BUILD_PARALLEL_LEVEL=3`. Native CMake 4.3.4 and 4.4.4 probes
show Ninja receiving only the target before the change, then `-j 3` and the
target after removing the option. The former uses Ninja's native default;
this evidence does not establish unlimited jobs.

The two-file fix removes only the bare option and adds an assertion to the
existing install/update workflow test. The regression fails before the fix,
then passes; all 63 extension-manager tests, Clippy with warnings denied,
formatting, workspace/API and title checks pass. These are CPU checks, not a
build-speed benchmark. The issue, PR and commit were verified as `mecattaf`.
The PR merged on December 5, 2026. No new job policy, engine
build, model math change or live service modification was introduced.

### Diagnostic provenance

The deployed executable reports `gufo version 0.39.0 (ca42c17)`, but
`gufo diagnose --json --section platform` emits `engineRevision: "0.1.0"`
and `cxxCompiler: "GCC 15.3.0"`. Its actual ELF `.comment` includes
`GCC: (GNU) 16.2.0`; its matching SDK also uses GCC 16.2.0.

The current source initializes those fields to historical constants in
[`report.hpp:77`](https://github.com/gufo-org/gufo/blob/a23fa6357d44cdeb99dbb614217fc79e06810fee/src/runtime/diagnostics/report.hpp#L77)
and
[`system_inventory.hpp:58`](https://github.com/gufo-org/gufo/blob/a23fa6357d44cdeb99dbb614217fc79e06810fee/src/runtime/diagnostics/system_inventory.hpp#L58),
without replacing them during collection. The inventory's compiler string
feeds the canonical fingerprint. Benchmark reports should retain the executable
version and actual toolchain/SDK metadata independently until fixed.

### Registry withdrawal warning

[Registry review policy](https://github.com/gufo-org/gufo-extension/blob/main/REVIEW.md#withdrawal)
says Gufo warns about installed releases no longer listed. In a separate
private store, the audit copied the successfully built template module and
changed only its installation record to a synthetic registry source. A valid
empty registry index then simulated complete withdrawal.

On v0.39.0:

- `extension list`: `template_model 0.1.0 [installed, ready]`.
- JSON listing: `sourceKind: "registry"`, `status: "ready"`, empty `reason`.
- `extension update`: exit zero, `template_model 0.1.0 is up to date`.
- Both commands' stderr is empty.

[`update.rs`](https://github.com/gufo-org/gufo/blob/a23fa6357d44cdeb99dbb614217fc79e06810fee/src/ext/extension_manager/src/command/update.rs#L40)
ignores failed resolution before reporting an existing module up to date.
Listing only merges currently listed registry entries and does not check each
installed registry release against the index. This is warning behavior;
the audit does not claim that a real registry release has been withdrawn.

## Known release defects already fixed on main

These are existing upstream fixes, not newly filed reports. None is evidence
that a specific IBM output or cache-test discrepancy was caused by Gufo.

| Fix | Exact trigger and consequence | Relevance to this extension |
| --- | --- | --- |
| [#1544](https://github.com/gufo-org/gufo/pull/1544), `7afd6609` | A virtual address range given back by one owner is reused by another without the process-wide remap stamp being checked; two region destructions can also lower the old stamp out of order. Cache parking could return reused storage before the barrier. On affected AMD driver stacks the GPU can still translate the address to its previous physical pages, without a HIP error. | Granite uses `mem::SessionState` context regions. Teardown/recreation and cache backing are relevant; an initial fresh process does not automatically reproduce the defect. |
| [#1562](https://github.com/gufo-org/gufo/pull/1562), `e4b3dd8f` | Threads in one process share the page pool: a queued COW copy can run before destination access is granted; one thread's settle/release can end another's hold; alias exhaustion, trim/cancellation and pending copies can race or stall. | The current Granite adapter copies rows and exposes neither `BorrowRowsView` nor shared restore, so its normal restore does not exercise the COW/alias-copy path. General page-pool and cache backing infrastructure still exists. Separate Gufo processes have separate pools. |
| [#1605](https://github.com/gufo-org/gufo/pull/1605), `a23fa635` | Under disk-only, multi-conversation eviction pressure, the new checkpoint of a resumed conversation ranks below its already-read restore point. Newest checkpoints are discarded and later turns re-prefill from older prefixes. | Host cache policy applies to any model. Affects cache reuse/latency; no wrong-output claim. A sufficient RAM/disk budget avoids the demonstrated pressure case but is not a universal bound. |

All three commits postdate deployed v0.39.0 `ca42c17`. Current main `a23fa635`
includes them. The .39 release already has a remap barrier and checks ordinary
region remapping; the fixes close additional ownership/concurrency gaps. The
current adapter's transfer-stream operations already participate in the native
barrier through `TransferStream::Native()` / synchronization.

No documented CLI/environment setting disables Linux demand mapping on .39.
`SupportsDemandMapping()` tests host-memory/VMM support and allocation
geometry; unsupported devices or a failed reservation fall back to whole
`hipMalloc` allocations. Forcing a failed reservation is not a supported
configuration. One session and disabled cache tiers remove some concurrency
triggers, but do not establish that every affected path is unreachable.

Main's API `0.3.67` accepts this extension's `>= 0.3.65` floor: revisions within
one compatibility series are additive. A main build requires rebuilding the
module with its matching SDK/build ID. The experimental
`<gufo/ext/experimental/state_memory.hpp>` and
`<gufo/ext/experimental/admission_query.hpp>` headers are explicitly outside
the compatibility promise, so a successful manifest check alone does not
qualify source compilation or runtime behavior. Release 0.1.1 removed the
remaining no-promise family dependency: it includes no
`<gufo/ext/families/...>` header and does not link `gufo::qwen_family`, and
decodes images through the versioned `<gufo/ext/image.hpp>`. See
[Gufo compatibility](../README.md#gufo-compatibility) for what each
experimental header supplies and the Gufo revisions reviewed. No installed
host change or replacement was performed by this audit.

## Distribution rules relevant to this extension

[Gufo CONTRIBUTING](https://github.com/gufo-org/gufo/blob/a23fa6357d44cdeb99dbb614217fc79e06810fee/CONTRIBUTING.md)
welcomes focused core fixes and says its AGENTS rules apply to people and coding
agents. No coding-agent ban or human attestation was found in the repository's
contribution rules or templates. All GitHub writes remain with `mecattaf`.

The extension registry separately requires maintainer source review at the exact
release commit. Its [review rule](https://github.com/gufo-org/gufo-extension/blob/main/REVIEW.md)
says no prebuilt binaries, vendored libraries, generated blobs or build-time
downloads that review cannot read; third-party sources must be pinned and
licensed. Custom extraction of native numerical libraries from binary wheels
needs to be replaced or resolved under that rule before registry submission.
Declared system packages and imported dependencies are permitted separately.

## Checked limits that are not established bugs

- API `0.3` is a source compatibility series, with a revision floor; it does not
  promise binary ABI compatibility. SDK build IDs deliberately reject a
  mismatched public surface, compiler/flags or dependency environment.
- Linux extension modules can depend on built-in exported extension libraries;
  arbitrary installed-module dependencies and equivalent Windows exports are
  not promised. This is documented behavior.
- Manifest `install_data`, `licenses` and `runtime_libraries` are inventories;
  declaring them does not copy files. `extension.cmake` owns installation.
  The module installer copies the built module and retains pinned source, then
  removes its temporary build tree. Dependencies must survive that removal.
- Provider probes use the first accepting provider in registration order. This
  is explicitly documented; broad or overlapping probes are the extension's
  responsibility. No selection-runtime defect was demonstrated.
- Earlier community MTP/cache failures are useful regression-test history, not
  proof of an active v0.39.0 defect. The IBM extension still needs its own
  combined AR/MTP, RAM/disk restore and cancellation qualification.

## Local evidence

Prepared bodies, patch and proof scripts:
`/tmp/gufo-upstream-audit-evidence/`. Matching-SDK install logs are in its
`template-install/` directory. CPU-only template module store and withdrawal
fixture on compute are under `/tmp/gufo-upstream-audit-template-install/` and
`/tmp/gufo-upstream-audit-withdrawal/` respectively. These are isolated audit
artifacts, not the live extension store or active model-test build.
