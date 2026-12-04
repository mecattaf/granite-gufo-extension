# Model contracts and implementation lessons

These observations refer to the exact model and runtime revisions in
`STATUS.md`. The IBM checkpoint configuration and reference implementation
take precedence over an informal description of an architecture.

## Shared dense decoder

Both models use a dense Granite transformer, split-half one-dimensional RoPE
with theta 10,000,000, RMSNorm epsilon 1e-5, embeddings multiplied by 12 and
residual branches multiplied by 0.22. Docling has 24 layers, width 2048,
Q16/KV4, head width 128, vocabulary 133800 and logits divided by 8. Vision has
40 layers, width 2560, Q40/KV8, head width 64, vocabulary 100352 and logits
divided by 10. Neither is a Qwen graph despite sharing individual operations.

BF16 rounding boundaries are part of the arithmetic: normalizing, scaling a
branch, adding a residual, adding a bias and projecting output are separate
operations where the reference says so. A mathematically equivalent fused
expression can alter generation. BLASLt versus rocBLAS and efficient SDPA
versus math SDPA are observable choices. Preserve the actual pinned teacher;
do not replace its golden outputs with those of a convenient backend.

Pinned Torch's RMS implementation is sensitive to its row geometry and
reduction order. Match its vector4 loads, four accumulators, shared-memory
halving and ROCm shuffle-down order. Target verification rows use the same
single-query geometry as ordinary decode; prefill retains its actual row
count. The global `::rsqrt` call in this exact HIP SDK selects the FP64
overload, then rounds the inverse to FP32. Replacing it with `rsqrtf` changes
the real page-5 inverse from `0x3e3ab011` to `0x3e3ab010` and flips seven BF16
outputs in that row even though its mean was already exact. Compute this
inverse once per row. Preserve this pinned behavior rather than generalizing
the observation to other compiler or Torch versions.

Likewise, four target verification queries with an explicit attention bias
do not reproduce separate Q1 no-bias attention at a real bounding-box tie.
Verification keeps independent Q1 attention while batching projections and
FFN work. Splitting target prefill at 256 tokens changes another complete
page. The provider therefore advertises native whole-prompt scheduling and
only reuses the unchanged original-prompt checkpoint. These restrictions are
based on observed full-output differences; longer/edited prefixes start cold.

## Docling vision and MTP

The 2B model uses a 27-layer SigLIP-like encoder, width 1152, FF4304, 16
heads and 16-pixel patches on 512-pixel tiles. Pixel shuffle and projectors
provide initial image embeddings and DeepStack additions after decoder
layers 0, 1 and 2. Initial image embeddings are inserted before the decoder's
embedding scale; additions happen at their specified decoder boundaries.

Processor output includes tile-position markers and an overview marker.
Replacing one image placeholder with only repeated image tokens loses the
trained framing. Dense-page and aspect-ratio rules can select 54 grid tiles
plus an overview, rather than the ordinary maximum of 32 grid tiles.

The released checkpoint has three distinct MTP layers. The base Transformers
model ignores `mtp.*` during ordinary loading, but Transformers 5.23.0 has a
native `use_mtp` candidate-generator path and a generic MTP loader. An ordinary
`generate` call does not prove that the heads ran.

MTP state includes every head's KV frontier, speculative-tail count, pending
chain rows and validity flags. These travel together in a checkpoint. Do not
commit a prompt lookahead token beyond the captured prefix: a later prompt
may share that prefix and change its next token. Carry the last verified
hidden row until the next actual token becomes known instead.

The runner's explicit state ABI also covers arithmetic choices, not only
buffer shapes. Bump that contract when an execution change can alter saved
KV/hidden values, so an updated module never resumes incompatible persistent
state merely because its checkpoint and Gufo SDK are unchanged.

## Vision 5.0 projectors and prompts

Vision uses 384-pixel tiles and a 24-by-24 patch grid. Its published `4/8`
configuration compresses each 8-by-8 window to 4-by-4 queries; the model card's
4-by-4 to 2-by-2 description has the same compression ratio but a different
attention neighborhood. The configuration yields 144 output tokens per tile.

Four layerwise Q-Former results are injected before decoder layers 0, 3, 6
and 9. Four spatial results are injected before 12, 15, 18 and 21. Preserve
window ordering, spatial offsets, unpadding and learned newline vectors.
Image-token embeddings start at zero; a single initial projector cannot
replace these eight injections.

Task tags such as `<chart2csv>`, `<chart2summary>`, `<chart2code>`,
`<tables_html>` and `<tables_otsl>` select exact prompt expansions in the
published chat template. Some template branches discard unrelated prose.
Whole-page generic Markdown transcription does not exercise the trained
cropped-chart/table task contract. The 5.0 checkpoint drops `<tables_json>`.

The published Vision checkpoint has no MTP/draft weights. Prompt lookup or an
unrelated draft model must not be labelled checkpoint MTP.

## Preprocessing and tokenization

The pinned reference's `AutoProcessor` selects Torchvision, whose uint8
bicubic coefficient precision and fused normalization differ from Pillow's
fixed-coefficient convention. Both native conventions are tested separately;
Torchvision is the default matching the overnight reference.

Use official Hugging Face tokenizers 0.23.1 and the unmodified model template.
The Granite null-normalizer/ByteLevel BPE pipeline is incompatible with the
restricted public Qwen tokenizer loader. Constraint vocabulary pieces are raw
bytes: singleton UTF-8 decoding may insert replacement characters. Preserve
DocLang markup and make EOS handling explicit.

## Lessons from community extensions

- The [Gyro review](https://github.com/gufo-org/gufo-extension/pull/23)
  replaced a copied Flash-Next engine with a small format-specific extension
  over Gufo's public shared runtime. Reuse an existing model runtime when its
  actual contract fits; Granite needs its own graph but shares Gufo's lower
  level services and native numerical libraries.
- The [Flavors review](https://github.com/gufo-org/gufo-extension/pull/26)
  records failures that appeared only when MTP and checkpoint reuse were
  combined. Passing each separately is insufficient. Metadata and copied
  payload layout must describe the exact execution mode.
- The [Flint release evidence](https://github.com/gufo-org/gufo-extension/pull/41)
  distinguishes load-only context checks, exercised requests, warm/cold
  loading, sampling behavior and unqualified kernel paths. Keep the same
  precision in this extension's claims and retain failed experiments.

The five historical OCR pages remain useful cell regressions, but their
scorer normalizes numbers, aligns rows and omits some structure penalties.
It cannot establish token or complete document-structure parity. Original
token IDs must be captured independently; the overnight converter saved text
and counts, not generated IDs.
