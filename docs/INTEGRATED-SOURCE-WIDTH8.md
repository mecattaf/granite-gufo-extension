# Integrated width8 source and current release target

Main integrates the frozen combined engine with independent AR request batching
through eight rows and now targets Gufo 0.40.0. The integration was merged in
`778fc7bd41c7c4850c24df54b296279f9893e054`. The fresh 0.40 SDK/module build,
63 released-host HTTP checks and full-eight AR/MTP measurements are complete.
The [build proof](../tests/fixtures/numeric-qualification/gufo040-build.json)
records module SHA-256 `2076ca58…`; the
[HTTP proof](../tests/fixtures/serving-qualification/gufo040.json) records the
three tested modes. Four separate memory diagnostics also pass; their
[device-global HIP scope](BENCHMARKS.md#separate-memory-diagnostics) differs from
weight memory. Final Git-URL installation and the two installed-artifact image
smokes are bound to the exact tagged commit by release-attached
`installation-verification.json`. This source snapshot does not claim those
checks have run or establish publication.

Every production file is byte-identical to the source used by the frozen
width8 build. All 28 SHA-256 values are retained in
[`reports/integrated-source-width8.json`](../reports/integrated-source-width8.json).
That report describes the earlier Gufo 0.39 integration snapshot. The current
source-only flake pins 0.40; dependency recipes, model locks and licenses remain
unchanged. The public batch correctness probe is declared as a test target.

The existing [width8 qualification summary](../tests/fixtures/numeric-qualification/batching-source-width8.json)
records the frozen 0.39 candidate's independent teacher checks, actual executed
widths and serving/cache gates. Those results qualify that recorded binary.
The separate 0.40 proofs above record its actual build and affected host
checks; source hashes alone do not qualify a binary.

## Reproduce the batch correctness check

The public full-source test target is `granite_batch_runner_probe`. It runs a
fresh serial control and a batched group, compares complete input/generated IDs when a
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

## Build and test commands

The retained
[`0.39 argv`](../reports/integrated-source-width8-argv.json) are historical.
Use the [0.40 migration plan](../reports/gufo040-migration-plan.json)
for the SDK identity and final-commit Git-URL installation procedure. Final
distribution outcomes are recorded in the release-attached installation receipt.
That plan is a historical preparation snapshot; completed build/HTTP results
are recorded in the newer proofs above. Standalone
native/vision probes need the matching SDK passed explicitly with
`-DGRANITE_SDK`; their old default is not the current release target.
The installed SDK forces `BUILD_TESTING=OFF`, including when the caller passes
`ON`; it builds modules, not these public test/probe targets. Configure the
full Gufo 0.40 source at commit
`37f2000f4a46aea9a63e481c1fa26c7b014d4f21` with
`-DBUILD_TESTING=ON`, `-DGUFO_EXTENSIONS=*` and
`-DGUFO_EXTENSION_DIRS=/absolute/extension/source`, using its native development
environment and default arithmetic flags, then build the explicit
`granite_batch_runner_probe` target (or the required CPU test target).
Set `PKG_CONFIG_LIBDIR` to the `lib/pkgconfig` directory of the flake's
`dependencies` output: configure requires all three declared modules,
including `granite-rust-toolchain`, which alone supplies Cargo and rustc.
Prepare the locked crates first, as in the
[README](../README.md#install-into-an-existing-gufo); configure checks for
them unless a Cargo source replacement is configured.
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
