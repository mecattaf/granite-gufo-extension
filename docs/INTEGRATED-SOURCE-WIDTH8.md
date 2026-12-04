# Integrated width8 source and current release target

Main integrates the frozen combined engine with independent AR request batching
through eight rows and now targets Gufo 0.40.0. The integration was merged in
`778fc7bd41c7c4850c24df54b296279f9893e054`. Fresh 0.40 SDK/module build,
released-host conformance and timings are pending. Runtime settings for each
model and performance acceptance remain open; source integration does not
publish a release or change the registry.

Every production file is byte-identical to the source used by the frozen
width8 build. All 28 SHA-256 values are retained in
[`reports/integrated-source-width8.json`](../reports/integrated-source-width8.json).
That report describes the earlier Gufo 0.39 integration snapshot. The current
source-only flake pins 0.40; dependency recipes, model locks and licenses remain
unchanged. The public batch correctness probe is declared as a test target.

The existing [width8 qualification summary](../tests/fixtures/numeric-qualification/batching-source-width8.json)
records the frozen 0.39 candidate's independent teacher checks, actual executed
widths and serving/cache gates. Those results qualify that recorded binary.
The new 0.40 artifact requires its own build and affected host checks; source
hashes alone do not qualify a binary.

## Reproduce the batch correctness check

The public SDK target is `granite_batch_runner_probe`. It runs a fresh serial
control and a batched group, compares complete input/generated IDs when a
reference is supplied, records actual widths through eight, and exercises
cancellation, duplicate-state, EOS and live-peer isolation. Its instrumented
elapsed times are not headline serving benchmarks. The session test also
covers shared-stream lifetime and cache restore isolation between live peers.

Prepare a private JSON array with `id`, `image`, `prompt` and `reference_json`
for each case. Paths may be absolute or relative to that manifest. Reference
JSON must contain `input_ids` and `generated_ids`, including the actual EOS.
Use the original pinned model/processor teacher and unchanged prompts. Keep
paper images, outputs and token arrays outside this repository. A run without
reference files compares only native serial with native batch execution.

The probe accepts:

```text
granite_batch_runner_probe MODEL_DIR PRIVATE_MANIFEST MAX_TOKENS WIDTH NEW_OUTPUT_JSON
```

`WIDTH` is 2 through 8. `MAX_TOKENS` is at most 16384; the probe uses context
32768 and retains both serial and batch states for comparison. Supply eight
explicit cases for an eight-case check. The tool repeats a shorter manifest
to fill the requested width, so record the actual case list. Complete quality
qualification requires `status: pass`, full teacher equality and actual EOS;
`prefix_only` is a bounded prefix check. Preserve output privately because it
contains recoverable generated IDs. The probe refuses an existing output path.

MTP retains three proposals and four-token target verification. Independent
request batching is enabled with speculative decoding off; the MTP path does
not advertise independent request batch plans.

## Deferred build and test commands

The retained
[`0.39 argv`](../reports/integrated-source-width8-argv.json) are historical.
Use the current [0.40 migration plan](../reports/gufo040-migration-plan.json)
for the new SDK identity and final-commit Git-URL install gate. Standalone
native/vision probes need the matching SDK passed explicitly with
`-DGRANITE_SDK`; their old default is not the current release target.
Stage the source on `strix-coordinator` first. Do not build on the NAS. Before
a Nix build,
check that `/nix` on the build host has at least 25 GB free. The plan uses one
Nix job and three compiler/Cargo jobs, with the original SDK arithmetic flags.

The batch probe has no automatic CTest entry: it needs caller-supplied model,
private corpus and independent references. Run it only with an explicit GPU
lease, after checking Gufo's `/running` and other device holders. Use the
target host's `runtime-test --allow-gpu /dev/dri/renderD128`. The CPU metadata
and tokenizer tests run without exposing GPU devices. A fresh installation
must keep its declared native dependency closure available.

The integration's static review verifies source hashes, target declarations,
protected metadata, whitespace and formatting without modifying the frozen
production files. Build, model, cache, HTTP and timing results remain separate
gates. Preserve the versioned 0.39 evidence while qualifying the actual 0.40
release artifact and updating final publication documentation.
