# Eager hybrid MTP candidate — unqualified

This private candidate starts at `9e484f8659beeceb2771584003af7f76079c84c3`.
It targets released Gufo 0.40.0 (`37f2000f4a46aea9a63e481c1fa26c7b014d4f21`,
API 0.3.67). It has not been built, run or speed-qualified. Main, installed
modules and the frozen benchmark sources remain unchanged.

## Existing scheduling contract

An MTP runner advertises ordinary batch plans through eight rows. Peers consume
one shared target AR anchor per request; the lone request keeps the existing
trained-MTP burst. This uses the existing per-step `DecodeBatch` transport,
with `batched_multi_token_decode=true` only in MTP mode. It does not jointly
batch speculative blocks. AR and Vision capabilities are unchanged.

Gufo's [pool validation](https://github.com/gufo-org/gufo/blob/37f2000f4a46aea9a63e481c1fa26c7b014d4f21/src/serving/text/text_model_runner.cpp#L1953-L1980)
accepts one selection and zero draft rounds for a successful batch step, while
the [scheduler](https://github.com/gufo-org/gufo/blob/37f2000f4a46aea9a63e481c1fa26c7b014d4f21/src/serving/text/text_generation_scheduler.cpp#L2332-L2344)
records its actual per-step plan. The ordinary void `AdvanceBatch` path instead
records the selected outer width, so it cannot report a smaller cohort after
late cancellation or filtering. No new core API or scheduler hook is added.

EOS, cancellation, duplicate states and invalid frontiers are filtered before
the shared target work. Remaining steps report the actual helper cohort width.
If filtering leaves one already-selected anchor, that anchor advances once;
it is not sampled again through MTP. The next singleton call can take MTP.
Unsupported widths or incompatible execution streams keep the serial fallback.
The public `AdvanceBatch` also performs the real shared target work.

## State and failure ordering

Each valid anchor uses the existing `MtpDecoder::Commit` with its own token,
PRE-advance `slot.Hidden()`, head KV, pending hidden and rollback counters.
All feeds run under the existing execution mutex and shared stream before
target `Embed`/`ForwardBatch` reuse scratch or `SaveFrontier` replaces hidden
state. The returned draft scratch is discarded. `mtp_feed_position` advances
once after a successful feed. The MTP decoder, serial verification/sampling,
cache format and target numerical kernels are unchanged.

The existing three-row draft-tail mutation protection is retained, and cold
target scratch covers both eight output rows and the original verification
shape. Frontiers become invalid before any head mutation and become ready
only after the shared target work settles. Failure paths drain the stream,
including an all-filtered failure. A failed drain is propagated rather than
logged as success. Partially mutated cohorts remain invalid and fail together.

This is deliberately eager. Every ordinary anchor still computes all trained
heads and their vocabulary projections, even though its proposals are unused.
That work can erase the target batching benefit. No improvement is claimed;
retain this candidate only if matched measurements show a meaningful gain
with the full correctness and host gates intact. No feed-only, lazy history,
changed MTP geometry or speculative redesign is included.

## Focused probe

The existing public `granite_batch_runner_probe` adds an optional trailing
`MTP_0_OR_1`; its original argument form still selects AR:

```text
granite_batch_runner_probe MODEL_DIR PRIVATE_MANIFEST 16384 8 NEW_OUTPUT_JSON 1
```

MTP mode requires Docling and an independent teacher. Before the unchanged
serial-versus-batch/full-teacher comparison, it:

1. Advances four anchors through the public `AdvanceBatch` with a live peer.
   For the first anchor, identical prefill hidden/token inputs must yield
   byte-identical MTP KV, valid pending hidden and rollback metadata to serial
   `Advance`. This catches feeding the new target hidden instead.
2. Continues alone through actual trained MTP, checking the teacher prefix and
   feed/head alignment. It restores the real component-cache snapshot and
   sampler, then requires exact replay without changing the live peer bytes.
   A separate seeded sampled replay checks restored IDs and RNG/deferred-token
   state, without comparing stochastic output to the greedy teacher.
3. Restores all original prefill snapshots before the complete comparison.
   The existing cancellation/duplicate/invalid-token/EOS checks also require
   unchanged failed-row metadata. Filtered single peers have enough budget for
   MTP but must return only the already-selected ordinary anchor. A seeded,
   deferred-token peer must retain exactly a single `SelectNext` control's RNG
   and pending-token state. Nine-row
   duplicate input exercises the genuine unsupported-width serial fallback.

The probe reports actual draft and executed-width counters. Its raw outputs
contain private generated IDs and must remain outside source Git. A bounded
prefix result does not establish full-page equality. Instrumented probe times
are not headline serving measurements.

Static formatting and source review are the only checks so far. Root owns the
later compute build and GPU lease: first the short transition/negative gate,
then complete Docling teacher IDs/EOS and actual HTTP hybrid width, sampling,
cancellation and cache gates. Matched performance follows only after those
pass, with the same released host, source dependencies and compiler profile.
