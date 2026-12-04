# Final Loom comparison evidence

These source-only controls were refreshed after the root agent finished final numerical formatting and moved private activations outside source. Both candidates include the native cache-info callback fix. No GPU measurements are present.

Use controls.json for exact compute-side argv arrays, module/binary hashes, cache settings and result destinations. Run each server separately after the GPU owner grants a lease. Existing source modules require the recorded Gufo0.39 SDK build ID. The RMS probe is compiled at the path recorded in controls.json; it remains GPU-unrun.

The two final candidate bundles contain only the final source baseline, cache-hook fix and one optimization each. Earlier bundles under /tmp/gufo-loom-comparison-evidence are superseded private experiments and must not be published. These final bundles contain no binary numeric activations. The packaged standalone0.2 executable is a published reference control only, never a native extension dependency.

The original card output default4096 is overridable through native request max_tokens. Prepared complete-output client commands now request16384 consistently, retaining32768 total context bounds. The four-stream public post measures only steady decode overlap; complete paper throughput is separate.
