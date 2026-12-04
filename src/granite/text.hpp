#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "tensor.hpp"

namespace granite {

struct TextConfig {
  std::size_t hidden = 2048;
  std::size_t intermediate = 8192;
  std::size_t layers = 24;
  std::size_t query_heads = 16;
  std::size_t key_heads = 4;
  std::size_t head_dim = 128;
  std::size_t vocabulary = 133800;
  float epsilon = 1e-5F;
  float rope_theta = 10000000.F;
  float embedding_scale = 12.F;
  float residual_scale = .22F;
  float attention_scale = 1.F / 128.F;
  float logits_divisor = 8.F;
  std::string tensor_prefix = "model.text_model";
  // Vision checkpoints omit the tied head; set this to their embedding key.
  std::string output_head_key = "lm_head.weight";
};

// Layer cache payloads are BF16 [capacity,key_heads,head_dim], token-major.
// The caller accounts and owns them, including positions after rollback.
struct LayerKv {
  void* key = nullptr;
  void* value = nullptr;
};
struct KvView {
  std::span<const LayerKv> layers;
  std::size_t capacity = 0;
};

// One independently owned request advances one token. KV storage must not
// alias another row's storage; positions may differ across requests.
struct DecodeRow {
  std::size_t position = 0;
  KvView cache;
};

enum class AdditionPosition { kBeforeLayer, kAfterLayer };
struct LayerAddition {
  std::size_t layer = 0;
  AdditionPosition position = AdditionPosition::kAfterLayer;
  // BF16 [rows,hidden]; null means no addition. Parent scatters image rows
  // into zero-filled text-aligned arrays before invoking Forward.
  const void* values = nullptr;
};

struct TextOutput {
  // Borrowed device spans, valid until the decoder's next operation.
  const void* unnormalized_hidden = nullptr;  // [rows,hidden], BF16
  const void* normalized_hidden = nullptr;    // [rows,hidden], BF16
  const float* logits = nullptr;              // [logit_rows,vocabulary]
  std::size_t rows = 0;
  std::size_t logit_rows = 0;
};
using TextObserver =
    std::function<void(std::string_view stage, const void* bf16_values,
                       std::size_t rows, std::size_t width)>;

class TextDecoder {
public:
  TextDecoder(TensorLookup tensors, TextConfig config);
  ~TextDecoder();
  TextDecoder(const TextDecoder&) = delete;
  TextDecoder& operator=(const TextDecoder&) = delete;
  const TextConfig& config() const noexcept;
  std::size_t ResidentBytes() const noexcept;
  std::size_t ScratchBytes() const noexcept;
  // Pure cold bound over the lifetime maxima of Forward/Embed/Project calls.
  // Counts retained allocations separately; caller-owned KV is excluded.
  // Whole-prompt causal prefill does not allocate an explicit mask. Callers
  // which ensure that contract can independently bound verification masks.
  std::size_t ScratchBytesForRows(
      std::size_t max_rows, std::size_t max_keys,
      std::size_t max_logit_rows = 1,
      std::optional<std::size_t> max_mask_rows = std::nullopt) const;
  // Raw embedding gather used by MTP; scale=false omits embedding_scale.
  const void* Embed(const std::uint32_t* device_tokens, std::size_t rows,
                    bool scale, hipStream_t stream);
  // inputs are unscaled BF16 embeddings (vision replacements already made).
  // Every row's logits is optional; the usual prefill requests only the last.
  TextOutput Forward(const void* input_embeddings, std::size_t rows,
                     std::size_t start_position, KvView cache,
                     std::span<const LayerAddition> additions, bool all_logits,
                     hipStream_t stream,
                     const std::function<void(std::size_t)>& after_layer = {},
                     const TextObserver& observer = {});
  // Independent single-token decodes share dense projections, but each row
  // retains its own RoPE position, KV writes and ordinary Q1 attention.
  // Returns one normalized hidden and vocabulary-logit row per request.
  TextOutput ForwardBatch(const void* input_embeddings,
                          std::span<const DecodeRow> requests,
                          hipStream_t stream,
                          const TextObserver& observer = {});
  // Shared raw vocabulary projection, used by MTP without logits_divisor.
  const float* Project(const void* normalized_hidden, std::size_t rows,
                       bool target_scaling, hipStream_t stream);

private:
  friend class MtpDecoder;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace granite
