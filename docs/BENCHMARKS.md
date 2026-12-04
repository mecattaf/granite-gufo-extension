# Performance qualification

No headline speed gain has been established yet. Instrumented correctness
probes and primitive timings under background compilation are not complete-page
benchmarks. The matched protocol is [BENCHMARK-PROTOCOL.md](BENCHMARK-PROTOCOL.md).

The retained comparison will cover native BF16 before/after accepted changes,
Docling AR/MTP, the overnight Transformers BF16 implementation, standalone Loom
0.2/0.3 and Gufo-hosted Loom 0.2. Loom's Q4_K_M language weights and F16 projector
are explicitly a different precision point. All candidates use the same fixed
eight-request corpus per model and explicit sampling, context, output and cache
settings at C1/C2/C4; static batch width remains separately labelled.

The final minimal HTML report will show measured complete-cycle latency,
throughput, reference fidelity, actual stops and the selected precision with its
evidence. A source-reported gain, microbenchmark win or different-precision ratio
will not be presented as an equal-precision engine improvement.
