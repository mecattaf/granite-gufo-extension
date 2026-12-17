#pragma once

#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "native_ops.hpp"
#include "text.hpp"

namespace granite::detail {

inline std::size_t ScratchAdd(std::size_t a, std::size_t b) {
  if (a > std::numeric_limits<std::size_t>::max() - b)
    throw std::overflow_error("Granite scratch byte count overflow");
  return a + b;
}
inline std::size_t ScratchMultiply(std::size_t a, std::size_t b) {
  if (b && a > std::numeric_limits<std::size_t>::max() / b)
    throw std::overflow_error("Granite scratch byte count overflow");
  return a * b;
}

inline native::DeviceBuffer Load(const TensorLookup& tensors,
                                 const std::string& name,
                                 std::initializer_list<std::uint64_t> shape) {
  auto tensor = tensors(name);
  std::size_t elements = 1;
  for (auto dimension : shape)
    elements *= dimension;
  if (tensor.dtype != gufo::safetensors::Dtype::kBF16 ||
      tensor.shape != std::vector<std::uint64_t>(shape) ||
      tensor.bytes.size() != elements * 2)
    throw std::invalid_argument(
        name + ": expected BF16 tensor with released dimensions");
  native::DeviceBuffer result;
  result.Upload(tensor.bytes);
  return result;
}

struct LayerWeights {
  native::DeviceBuffer input_norm, post_norm;
  native::DeviceBuffer query, key, value, attention_output;
  native::DeviceBuffer gate, up, down;
  std::size_t Bytes() const noexcept {
    return input_norm.size() + post_norm.size() + query.size() + key.size() +
           value.size() + attention_output.size() + gate.size() + up.size() +
           down.size();
  }
};
inline LayerWeights LoadLayer(const TensorLookup& source,
                              const std::string& prefix, const TextConfig& c) {
  LayerWeights w;
  w.input_norm = Load(source, prefix + ".input_layernorm.weight", {c.hidden});
  w.post_norm =
      Load(source, prefix + ".post_attention_layernorm.weight", {c.hidden});
  w.query = Load(source, prefix + ".self_attn.q_proj.weight",
                 {c.query_heads * c.head_dim, c.hidden});
  w.key = Load(source, prefix + ".self_attn.k_proj.weight",
               {c.key_heads * c.head_dim, c.hidden});
  w.value = Load(source, prefix + ".self_attn.v_proj.weight",
                 {c.key_heads * c.head_dim, c.hidden});
  w.attention_output = Load(source, prefix + ".self_attn.o_proj.weight",
                            {c.hidden, c.query_heads * c.head_dim});
  w.gate = Load(source, prefix + ".mlp.gate_proj.weight",
                {c.intermediate, c.hidden});
  w.up =
      Load(source, prefix + ".mlp.up_proj.weight", {c.intermediate, c.hidden});
  w.down = Load(source, prefix + ".mlp.down_proj.weight",
                {c.hidden, c.intermediate});
  return w;
}

struct LayerScratch {
  native::DeviceBuffer norm, query, key, value, attention, branch, gate, up;
  void Reserve(std::size_t rows, const TextConfig& c) {
    norm.Resize(rows * c.hidden * 2);
    query.Resize(rows * c.query_heads * c.head_dim * 2);
    key.Resize(rows * c.key_heads * c.head_dim * 2);
    value.Resize(rows * c.key_heads * c.head_dim * 2);
    attention.Resize(rows * c.query_heads * c.head_dim * 2);
    branch.Resize(rows * c.hidden * 2);
    gate.Resize(rows * c.intermediate * 2);
    up.Resize(rows * c.intermediate * 2);
  }
  std::size_t Bytes() const noexcept {
    return norm.size() + query.size() + key.size() + value.size() +
           attention.size() + branch.size() + gate.size() + up.size();
  }
  static std::size_t BytesForRows(std::size_t rows, const TextConfig& c) {
    const auto query_width = ScratchMultiply(c.query_heads, c.head_dim);
    const auto key_width = ScratchMultiply(c.key_heads, c.head_dim);
    const auto widths = ScratchAdd(ScratchAdd(c.hidden, query_width),
                                   ScratchAdd(key_width, c.intermediate));
    // Two buffers at each width: norm/branch, query/attention, key/value,
    // and gate/up. Every value is BF16.
    return ScratchMultiply(ScratchMultiply(rows, widths), 4);
  }
};
template<typename Attention>
inline void LayerBody(const TextConfig& c, const LayerWeights& w, void* state,
                      std::size_t rows, native::Blas& blas, LayerScratch& s,
                      hipStream_t stream, Attention&& attention,
                      const TextObserver& observer = {},
                      std::string_view prefix = {},
                      bool single_query_norms = false) {
  const auto observe = [&](std::string_view stage, const void* values,
                           std::size_t width) {
    if (observer)
      observer(std::string(prefix) + "." + std::string(stage), values, rows,
               width);
  };
  native::RmsNorm(state, w.input_norm.data(), s.norm.data(), rows, c.hidden,
                  c.epsilon, stream, single_query_norms);
  observe("norm1", s.norm.data(), c.hidden);
  blas.Linear(s.norm.data(), w.query.data(), s.query.data(), rows,
              c.query_heads * c.head_dim, c.hidden, stream);
  observe("query", s.query.data(), c.query_heads * c.head_dim);
  blas.Linear(s.norm.data(), w.key.data(), s.key.data(), rows,
              c.key_heads * c.head_dim, c.hidden, stream);
  observe("key", s.key.data(), c.key_heads * c.head_dim);
  blas.Linear(s.norm.data(), w.value.data(), s.value.data(), rows,
              c.key_heads * c.head_dim, c.hidden, stream);
  observe("value", s.value.data(), c.key_heads * c.head_dim);
  attention();
  observe("attention", s.attention.data(), c.query_heads * c.head_dim);
  blas.Linear(s.attention.data(), w.attention_output.data(), s.branch.data(),
              rows, c.hidden, c.query_heads * c.head_dim, stream);
  observe("attention.out", s.branch.data(), c.hidden);
  if (!observer && (rows == 1 || single_query_norms)) {
    // Fuse only ordinary single-row or canonical decode. Wider prefill keeps
    // its original dispatch, and observers retain the residual boundary.
    native::AddRmsNorm(state, s.branch.data(), state, w.post_norm.data(),
                       s.norm.data(), rows, c.hidden, c.residual_scale,
                       c.epsilon, stream, single_query_norms);
  } else {
    native::Add(state, s.branch.data(), state, rows * c.hidden,
                c.residual_scale, stream);
    observe("mid", state, c.hidden);
    native::RmsNorm(state, w.post_norm.data(), s.norm.data(), rows, c.hidden,
                    c.epsilon, stream, single_query_norms);
  }
  observe("norm2", s.norm.data(), c.hidden);
  blas.Linear(s.norm.data(), w.gate.data(), s.gate.data(), rows, c.intermediate,
              c.hidden, stream);
  observe("gate", s.gate.data(), c.intermediate);
  blas.Linear(s.norm.data(), w.up.data(), s.up.data(), rows, c.intermediate,
              c.hidden, stream);
  observe("up", s.up.data(), c.intermediate);
  native::SwiGlu(s.gate.data(), s.up.data(), s.gate.data(),
                 rows * c.intermediate, stream);
  observe("activation", s.gate.data(), c.intermediate);
  blas.Linear(s.gate.data(), w.down.data(), s.branch.data(), rows, c.hidden,
              c.intermediate, stream);
  observe("down", s.branch.data(), c.hidden);
  native::Add(state, s.branch.data(), state, rows * c.hidden, c.residual_scale,
              stream);
}

inline void Layer(const TextConfig& c, const LayerWeights& w, void* state,
                  std::size_t rows, std::size_t start, LayerKv cache,
                  native::Blas& blas, LayerScratch& s, const float* frequencies,
                  hipStream_t stream, const TextObserver& observer = {},
                  std::string_view prefix = {},
                  bool target_verification = false) {
  LayerBody(
      c, w, state, rows, blas, s, stream,
      [&] {
        native::Rope(s.query.data(), s.key.data(), rows, c.query_heads,
                     c.key_heads, c.head_dim, start, frequencies, stream);
        if (observer) {
          observer(std::string(prefix) + ".query.rope", s.query.data(), rows,
                   c.query_heads * c.head_dim);
          observer(std::string(prefix) + ".key.rope", s.key.data(), rows,
                   c.key_heads * c.head_dim);
        }
        native::WriteKv(s.key.data(), s.value.data(), cache.key, cache.value,
                        rows, c.key_heads * c.head_dim, start, stream);
        blas.Attention(s.query.data(), cache.key, cache.value,
                       s.attention.data(), rows, start + rows, c.query_heads,
                       c.key_heads, c.head_dim, c.attention_scale, true, start,
                       stream, true, target_verification);
      },
      observer, prefix, target_verification && start > 0 && rows <= 4);
}

inline void BatchLayer(const TextConfig& c, const LayerWeights& w, void* state,
                       std::span<const DecodeRow> requests, std::size_t layer,
                       native::Blas& blas, LayerScratch& s,
                       const float* frequencies, hipStream_t stream,
                       const TextObserver& observer = {},
                       std::string_view prefix = {}) {
  LayerBody(
      c, w, state, requests.size(), blas, s, stream,
      [&] {
        const auto query_bytes = c.query_heads * c.head_dim * 2;
        if (requests.size() > native::kMaxDecodeRows)
          throw std::invalid_argument("Granite batch exceeds decode capacity");
        native::DecodeCacheBatch batch{};
        for (std::size_t i = 0; i < requests.size(); ++i) {
          const auto& cache = requests[i].cache.layers[layer];
          batch.lanes[i] = {cache.key, cache.value, requests[i].position};
        }
        // Rotate the packed queries in place and store each rotated key and
        // unmodified value directly in that request's cache on this stream.
        native::RotateAndAppendBatch(
            s.query.data(), s.key.data(), s.value.data(), requests.size(),
            c.query_heads, c.key_heads, c.head_dim, frequencies, batch, stream);
        for (std::size_t i = 0; i < requests.size(); ++i) {
          const auto& request = requests[i];
          const auto& cache = request.cache.layers[layer];
          auto* query =
              static_cast<std::byte*>(s.query.data()) + i * query_bytes;
          auto* output =
              static_cast<std::byte*>(s.attention.data()) + i * query_bytes;
          // Q1 uses the same no-bias AOTriton specialization as ordinary AR.
          // No request can see a peer's KV or a speculative future key.
          blas.Attention(query, cache.key, cache.value, output, 1,
                         request.position + 1, c.query_heads, c.key_heads,
                         c.head_dim, c.attention_scale, true, request.position,
                         stream, true);
        }
      },
      observer, prefix, true);
}
}  // namespace granite::detail
