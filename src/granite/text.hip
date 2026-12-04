#include <set>
#include <stdexcept>
#include <utility>

#include "native_ops.hpp"
#include "text.hpp"
#include "text_internal.hpp"

namespace granite {
struct TextDecoder::Impl {
  TextConfig config;
  native::DeviceBuffer embedding, head, final_norm, frequencies;
  bool tied_head = false;
  std::vector<detail::LayerWeights> layers;
  native::Blas blas;
  detail::LayerScratch scratch;
  native::DeviceBuffer embedded, state, normalized, logits_bf16, logits_float;

  Impl(const TensorLookup& tensors, TextConfig settings)
      : config(std::move(settings)) {
    const auto& c = config;
    if (!c.layers || !c.hidden || !c.intermediate || !c.vocabulary ||
        !c.key_heads || c.query_heads % c.key_heads ||
        c.hidden != c.query_heads * c.head_dim || !c.logits_divisor)
      throw std::invalid_argument(
          "invalid Granite dense decoder configuration");
    embedding = detail::Load(tensors, c.tensor_prefix + ".embed_tokens.weight",
                             {c.vocabulary, c.hidden});
    tied_head = c.output_head_key == c.tensor_prefix + ".embed_tokens.weight";
    if (!tied_head)
      head = detail::Load(tensors, c.output_head_key, {c.vocabulary, c.hidden});
    final_norm =
        detail::Load(tensors, c.tensor_prefix + ".norm.weight", {c.hidden});
    frequencies = native::RopeFrequencies(c.head_dim, c.rope_theta);
    layers.reserve(c.layers);
    for (std::size_t i = 0; i < c.layers; ++i)
      layers.push_back(detail::LoadLayer(
          tensors, c.tensor_prefix + ".layers." + std::to_string(i), c));
  }
  std::size_t ResidentBytes() const noexcept {
    std::size_t bytes =
        embedding.size() + head.size() + final_norm.size() + frequencies.size();
    for (const auto& layer : layers)
      bytes += layer.Bytes();
    return bytes;
  }
  std::size_t ScratchBytes() const noexcept {
    return blas.ScratchBytes() + scratch.Bytes() + embedded.size() +
           state.size() + normalized.size() + logits_bf16.size() +
           logits_float.size();
  }
  const float* Project(const void* input, std::size_t rows, bool scaling,
                       hipStream_t stream) {
    const auto count = rows * config.vocabulary;
    logits_bf16.Resize(count * 2);
    logits_float.Resize(count * sizeof(float));
    blas.Linear(input, tied_head ? embedding.data() : head.data(),
                logits_bf16.data(), rows, config.vocabulary, config.hidden,
                stream);
    if (scaling)
      native::Scale(logits_bf16.data(), logits_bf16.data(), count,
                    1.F / config.logits_divisor, stream);
    native::Bf16ToFloat(logits_bf16.data(),
                        static_cast<float*>(logits_float.data()), count,
                        stream);
    return static_cast<const float*>(logits_float.data());
  }
};
TextDecoder::TextDecoder(TensorLookup tensors, TextConfig config)
    : impl_(std::make_unique<Impl>(tensors, std::move(config))) {}
TextDecoder::~TextDecoder() = default;
const TextConfig& TextDecoder::config() const noexcept {
  return impl_->config;
}
std::size_t TextDecoder::ResidentBytes() const noexcept {
  return impl_->ResidentBytes();
}
std::size_t TextDecoder::ScratchBytes() const noexcept {
  return impl_->ScratchBytes();
}
std::size_t TextDecoder::ScratchBytesForRows(
    std::size_t rows, std::size_t keys, std::size_t logit_rows,
    std::optional<std::size_t> max_mask_rows) const {
  const auto mask_rows = max_mask_rows.value_or(rows);
  if (!rows || !keys || !logit_rows || rows > keys || logit_rows > rows ||
      mask_rows > rows)
    throw std::invalid_argument("invalid Granite text scratch dimensions");
  const auto& c = impl_->config;
  auto bytes = native::Blas::ScratchBytesForAttention(mask_rows, keys);
  bytes =
      detail::ScratchAdd(bytes, detail::LayerScratch::BytesForRows(rows, c));
  // Embedded input, unnormalized state and normalized state are independent.
  bytes = detail::ScratchAdd(
      bytes,
      detail::ScratchMultiply(detail::ScratchMultiply(rows, c.hidden), 6));
  // Shared Project retains both its BF16 output and its FP32 public logits.
  return detail::ScratchAdd(
      bytes, detail::ScratchMultiply(
                 detail::ScratchMultiply(logit_rows, c.vocabulary), 6));
}
const void* TextDecoder::Embed(const std::uint32_t* tokens, std::size_t rows,
                               bool scaling, hipStream_t stream) {
  auto& s = *impl_;
  s.embedded.Resize(rows * s.config.hidden * 2);
  native::Embedding(s.embedding.data(), tokens, s.embedded.data(), rows,
                    s.config.hidden, scaling ? s.config.embedding_scale : 1.F,
                    stream);
  return s.embedded.data();
}
const float* TextDecoder::Project(const void* hidden, std::size_t rows,
                                  bool scaling, hipStream_t stream) {
  return impl_->Project(hidden, rows, scaling, stream);
}
TextOutput TextDecoder::Forward(
    const void* embeddings, std::size_t rows, std::size_t start, KvView cache,
    std::span<const LayerAddition> additions, bool all_logits,
    hipStream_t stream, const std::function<void(std::size_t)>& after_layer,
    const TextObserver& observer) {
  auto& s = *impl_;
  const auto& c = s.config;
  if (!rows || cache.layers.size() != c.layers || rows > cache.capacity ||
      start > cache.capacity - rows)
    throw std::invalid_argument("Granite forward exceeds caller KV capacity");
  for (const auto& layer : cache.layers)
    if (!layer.key || !layer.value)
      throw std::invalid_argument(
          "Granite forward requires every layer's KV pointers");
  for (const auto& addition : additions)
    if (addition.layer >= c.layers)
      throw std::invalid_argument(
          "Granite vision addition targets nonexistent text layer");
  s.state.Resize(rows * c.hidden * 2);
  s.normalized.Resize(rows * c.hidden * 2);
  s.scratch.Reserve(rows, c);
  native::Scale(embeddings, s.state.data(), rows * c.hidden, c.embedding_scale,
                stream);
  for (std::size_t i = 0; i < c.layers; ++i) {
    for (const auto& addition : additions)
      if (addition.layer == i &&
          addition.position == AdditionPosition::kBeforeLayer &&
          addition.values)
        native::Add(s.state.data(), addition.values, s.state.data(),
                    rows * c.hidden, 1.F, stream);
    detail::Layer(c, s.layers[i], s.state.data(), rows, start, cache.layers[i],
                  s.blas, s.scratch,
                  static_cast<const float*>(s.frequencies.data()), stream,
                  observer, "text.block." + std::to_string(i), true);
    for (const auto& addition : additions)
      if (addition.layer == i &&
          addition.position == AdditionPosition::kAfterLayer && addition.values)
        native::Add(s.state.data(), addition.values, s.state.data(),
                    rows * c.hidden, 1.F, stream);
    if (observer)
      observer("text.block." + std::to_string(i), s.state.data(), rows,
               c.hidden);
    if (after_layer)
      after_layer(i);
  }
  native::RmsNorm(s.state.data(), s.final_norm.data(), s.normalized.data(),
                  rows, c.hidden, c.epsilon, stream, start > 0 && rows <= 4);
  const auto* projected =
      static_cast<const std::uint16_t*>(s.normalized.data());
  if (!all_logits)
    projected += (rows - 1) * c.hidden;
  const std::size_t logit_rows = all_logits ? rows : 1;
  const float* logits = s.Project(projected, logit_rows, true, stream);
  native::Check(hipGetLastError(), "launch Granite decoder");
  return {s.state.data(), s.normalized.data(), logits, rows, logit_rows};
}

TextOutput TextDecoder::ForwardBatch(const void* embeddings,
                                     std::span<const DecodeRow> requests,
                                     hipStream_t stream,
                                     const TextObserver& observer) {
  auto& s = *impl_;
  const auto& c = s.config;
  const auto rows = requests.size();
  if (!rows || !embeddings)
    throw std::invalid_argument(
        "Granite batch decode requires nonempty inputs");
  std::set<const void*> storage;
  for (const auto& request : requests) {
    if (request.cache.layers.size() != c.layers ||
        request.position >= request.cache.capacity)
      throw std::invalid_argument(
          "Granite batch decode exceeds caller KV capacity");
    for (const auto& layer : request.cache.layers) {
      if (!layer.key || !layer.value || !storage.insert(layer.key).second ||
          !storage.insert(layer.value).second)
        throw std::invalid_argument(
            "Granite batch decode requires disjoint KV storage");
    }
  }
  s.state.Resize(rows * c.hidden * 2);
  s.normalized.Resize(rows * c.hidden * 2);
  s.scratch.Reserve(rows, c);
  native::Scale(embeddings, s.state.data(), rows * c.hidden, c.embedding_scale,
                stream);
  for (std::size_t layer = 0; layer < c.layers; ++layer) {
    const auto name = "text.block." + std::to_string(layer);
    detail::BatchLayer(c, s.layers[layer], s.state.data(), requests, layer,
                       s.blas, s.scratch,
                       static_cast<const float*>(s.frequencies.data()), stream,
                       observer, name);
    if (observer)
      observer(name, s.state.data(), rows, c.hidden);
  }
  native::RmsNorm(s.state.data(), s.final_norm.data(), s.normalized.data(),
                  rows, c.hidden, c.epsilon, stream, true);
  const auto* logits = s.Project(s.normalized.data(), rows, true, stream);
  native::Check(hipGetLastError(), "launch Granite independent batch decoder");
  return {s.state.data(), s.normalized.data(), logits, rows, rows};
}
}  // namespace granite
