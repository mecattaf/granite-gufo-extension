#include "mtp.hpp"

// Chained-head verified-prefix bookkeeping follows the native MLX-VLM
// GraniteDoclingMTPDraftModel at bb224121e7f5a88ba727635a2f1ae7a4a9b0ccb1.
// The corresponding MIT notice is retained in third_party/mlx-vlm-LICENSE.

#include <algorithm>
#include <stdexcept>
#include <utility>

#include "native_ops.hpp"
#include "text_internal.hpp"

namespace granite {
namespace {
using Bf16 = std::uint16_t;
void Copy(void* destination, const void* source, std::size_t bytes,
          hipStream_t stream) {
  if (bytes)
    native::Check(hipMemcpyAsync(destination, source, bytes,
                                 hipMemcpyDeviceToDevice, stream),
                  "copy Granite MTP chain");
}
struct Head {
  detail::LayerWeights block;
  native::DeviceBuffer enorm, hnorm, projection, post_norm;
  std::size_t Bytes() const noexcept {
    return block.Bytes() + enorm.size() + hnorm.size() + projection.size() +
           post_norm.size();
  }
};
}  // namespace

MtpState::MtpState(KvView view, void* pending, std::size_t heads)
    : cache(view),
      pending_hidden(pending),
      positions(heads),
      draft_positions(heads),
      pending_valid(heads) {}
void MtpState::Reset() {
  std::fill(positions.begin(), positions.end(), 0);
  std::fill(draft_positions.begin(), draft_positions.end(), 0);
  std::fill(pending_valid.begin(), pending_valid.end(), 0);
}

struct MtpDecoder::Impl {
  TextDecoder& target;
  TextConfig config;
  std::vector<Head> heads;
  native::Blas blas;
  detail::LayerScratch scratch;
  native::DeviceBuffer token_embeddings, chain, draft_hidden;
  native::DeviceBuffer assembled_hidden, assembled_embed;
  native::DeviceBuffer normalized_hidden, normalized_embed, concatenated;
  native::DeviceBuffer state, output, tokens, logits;
  native::DeviceBuffer frequencies;

  Impl(const TensorLookup& source, TextDecoder& model, std::size_t count)
      : target(model), config(model.config()) {
    if (!count || count > 3)
      throw std::invalid_argument(
          "released Granite Docling supports one to three MTP heads");
    heads.reserve(count);
    for (std::size_t i = 0; i < count; ++i) {
      const auto prefix = "mtp.layers." + std::to_string(i);
      Head head;
      head.block = detail::LoadLayer(source, prefix, config);
      head.enorm =
          detail::Load(source, prefix + ".enorm.weight", {config.hidden});
      head.hnorm =
          detail::Load(source, prefix + ".hnorm.weight", {config.hidden});
      head.projection = detail::Load(source, prefix + ".eh_proj.weight",
                                     {config.hidden, config.hidden * 2});
      head.post_norm =
          detail::Load(source, prefix + ".post_norm.weight", {config.hidden});
      heads.push_back(std::move(head));
    }
    tokens.Resize(count * sizeof(std::uint32_t));
    logits.Resize(count * config.vocabulary * sizeof(float));
    frequencies = native::RopeFrequencies(config.head_dim, config.rope_theta);
  }
  std::size_t ResidentBytes() const noexcept {
    std::size_t bytes = frequencies.size();
    for (const auto& head : heads)
      bytes += head.Bytes();
    return bytes;
  }
  std::size_t ScratchBytes() const noexcept {
    return blas.ScratchBytes() + scratch.Bytes() + token_embeddings.size() +
           chain.size() + draft_hidden.size() + assembled_hidden.size() +
           assembled_embed.size() + normalized_hidden.size() +
           normalized_embed.size() + concatenated.size() + state.size() +
           output.size() + tokens.size() + logits.size();
  }
  void Reserve(std::size_t rows) {
    const auto row_bytes = config.hidden * 2;
    const auto capacity = detail::ScratchAdd(rows, heads.size() - 1);
    token_embeddings.Resize(rows * row_bytes);
    chain.Resize(rows * row_bytes);
    draft_hidden.Resize(heads.size() * row_bytes);
    assembled_hidden.Resize(capacity * row_bytes);
    assembled_embed.Resize(capacity * row_bytes);
    normalized_hidden.Resize(capacity * row_bytes);
    normalized_embed.Resize(capacity * row_bytes);
    concatenated.Resize(capacity * row_bytes * 2);
    state.Resize(capacity * row_bytes);
    output.Resize(capacity * row_bytes);
    scratch.Reserve(capacity, config);
  }
  const void* Forward(std::size_t index, std::size_t rows, std::size_t position,
                      LayerKv cache, hipStream_t stream) {
    const auto& c = config;
    const auto& head = heads[index];
    native::RmsNorm(assembled_embed.data(), head.enorm.data(),
                    normalized_embed.data(), rows, c.hidden, c.epsilon, stream);
    native::RmsNorm(assembled_hidden.data(), head.hnorm.data(),
                    normalized_hidden.data(), rows, c.hidden, c.epsilon,
                    stream);
    const auto row_bytes = c.hidden * 2;
    native::Check(
        hipMemcpy2DAsync(concatenated.data(), row_bytes * 2,
                         normalized_embed.data(), row_bytes, row_bytes, rows,
                         hipMemcpyDeviceToDevice, stream),
        "concatenate Granite MTP embedding");
    native::Check(
        hipMemcpy2DAsync(static_cast<Bf16*>(concatenated.data()) + c.hidden,
                         row_bytes * 2, normalized_hidden.data(), row_bytes,
                         row_bytes, rows, hipMemcpyDeviceToDevice, stream),
        "concatenate Granite MTP hidden");
    blas.Linear(concatenated.data(), head.projection.data(), state.data(), rows,
                c.hidden, c.hidden * 2, stream);
    detail::Layer(c, head.block, state.data(), rows, position, cache, blas,
                  scratch, static_cast<const float*>(frequencies.data()),
                  stream);
    native::RmsNorm(state.data(), head.post_norm.data(), output.data(), rows,
                    c.hidden, c.epsilon, stream);
    return output.data();
  }
};

MtpDecoder::MtpDecoder(TensorLookup source, TextDecoder& target,
                       std::size_t heads)
    : impl_(std::make_unique<Impl>(source, target, heads)) {}
MtpDecoder::~MtpDecoder() = default;
std::size_t MtpDecoder::heads() const noexcept {
  return impl_->heads.size();
}
std::size_t MtpDecoder::ResidentBytes() const noexcept {
  return impl_->ResidentBytes();
}
std::size_t MtpDecoder::ScratchBytes() const noexcept {
  return impl_->ScratchBytes();
}
std::size_t MtpDecoder::ScratchBytesForRows(std::size_t rows,
                                            std::size_t keys) const {
  const auto count = impl_->heads.size();
  const auto& c = impl_->config;
  const auto capacity = detail::ScratchAdd(rows, count - 1);
  auto bytes = native::Blas::ScratchBytesForAttention(capacity, keys);
  bytes = detail::ScratchAdd(bytes,
                             detail::LayerScratch::BytesForRows(capacity, c));
  // token_embeddings and chain: 2R; draft_hidden: heads; assembled_hidden,
  // assembled_embed, normalized_hidden, normalized_embed, state, output: 6C;
  // concatenated: 2C. All are distinct, retained BF16 allocations.
  const auto hidden_rows = detail::ScratchAdd(
      detail::ScratchAdd(detail::ScratchMultiply(rows, 2), count),
      detail::ScratchMultiply(capacity, 8));
  bytes = detail::ScratchAdd(
      bytes, detail::ScratchMultiply(
                 detail::ScratchMultiply(hidden_rows, c.hidden), 2));
  bytes = detail::ScratchAdd(
      bytes, detail::ScratchMultiply(count, sizeof(std::uint32_t)));
  return detail::ScratchAdd(
      bytes, detail::ScratchMultiply(
                 detail::ScratchMultiply(count, c.vocabulary), sizeof(float)));
}

MtpOutput MtpDecoder::Commit(const std::uint32_t* new_tokens,
                             const void* normalized_target_hidden,
                             std::size_t rows, MtpState& sequence,
                             hipStream_t stream, const DraftSelector& select) {
  auto& s = *impl_;
  const auto count = s.heads.size();
  const auto hidden = s.config.hidden;
  const auto row_bytes = hidden * 2;
  if (!rows || !sequence.pending_hidden ||
      sequence.cache.layers.size() != count ||
      sequence.positions.size() != count ||
      sequence.draft_positions.size() != count ||
      sequence.pending_valid.size() != count)
    throw std::invalid_argument("incomplete Granite MTP sequence state");
  for (std::size_t k = 0; k < count; ++k) {
    if (sequence.draft_positions[k] > sequence.positions[k])
      throw std::invalid_argument("invalid Granite MTP rollback position");
    sequence.positions[k] -= sequence.draft_positions[k];
    sequence.draft_positions[k] = 0;
    if (!sequence.cache.layers[k].key || !sequence.cache.layers[k].value)
      throw std::invalid_argument("missing Granite MTP KV storage");
  }
  s.Reserve(rows);
  Copy(s.chain.data(), normalized_target_hidden, rows * row_bytes, stream);
  const void* embeddings = s.target.Embed(new_tokens, rows, false, stream);
  Copy(s.token_embeddings.data(), embeddings, rows * row_bytes, stream);
  std::size_t current_rows = rows;
  std::size_t embedding_offset = 0;
  std::size_t depth = 0;
  for (std::size_t k = 0; k < count && current_rows; ++k) {
    auto* assembled = static_cast<Bf16*>(s.assembled_hidden.data());
    const auto* previous = static_cast<const Bf16*>(s.chain.data());
    auto* pending = static_cast<Bf16*>(sequence.pending_hidden) + k * hidden;
    std::size_t verified_rows = current_rows;
    if (k == 0) {
      Copy(assembled, previous, current_rows * row_bytes, stream);
    } else {
      if (sequence.pending_valid[k]) {
        Copy(assembled, pending, row_bytes, stream);
        Copy(assembled + hidden, previous, (current_rows - 1) * row_bytes,
             stream);
      } else {
        verified_rows = current_rows - 1;
        ++embedding_offset;
        Copy(assembled, previous, verified_rows * row_bytes, stream);
      }
      // The final verified row of the previous head belongs to the next
      // commit's first position; keep it separate from speculative tails.
      Copy(pending, previous + (current_rows - 1) * hidden, row_bytes, stream);
      sequence.pending_valid[k] = 1;
      Copy(assembled + verified_rows * hidden,
           previous + (current_rows - 1) * hidden, row_bytes, stream);
      if (k > 1)
        Copy(assembled + (verified_rows + 1) * hidden, s.draft_hidden.data(),
             (k - 1) * row_bytes, stream);
    }
    auto* assembled_embeddings = static_cast<Bf16*>(s.assembled_embed.data());
    Copy(assembled_embeddings,
         static_cast<const Bf16*>(s.token_embeddings.data()) +
             embedding_offset * hidden,
         verified_rows * row_bytes, stream);
    if (k) {
      const void* draft_embeddings = s.target.Embed(
          static_cast<const std::uint32_t*>(s.tokens.data()), k, false, stream);
      Copy(assembled_embeddings + verified_rows * hidden, draft_embeddings,
           k * row_bytes, stream);
    }
    const std::size_t total_rows = verified_rows + k;
    const auto position = sequence.positions[k];
    if (total_rows > sequence.cache.capacity ||
        position > sequence.cache.capacity - total_rows)
      throw std::invalid_argument("Granite MTP exceeds caller KV capacity");
    const auto* output = static_cast<const Bf16*>(
        s.Forward(k, total_rows, position, sequence.cache.layers[k], stream));
    sequence.positions[k] += total_rows;
    sequence.draft_positions[k] = k;
    Copy(s.chain.data(), output, verified_rows * row_bytes, stream);
    if (k)
      Copy(s.draft_hidden.data(), output + verified_rows * hidden,
           k * row_bytes, stream);
    const float* logits =
        s.target.Project(output + (total_rows - 1) * hidden, 1, false, stream);
    auto* saved_logits =
        static_cast<float*>(s.logits.data()) + k * s.config.vocabulary;
    Copy(saved_logits, logits, s.config.vocabulary * sizeof(float), stream);
    auto* token = static_cast<std::uint32_t*>(s.tokens.data()) + k;
    if (select)
      select(saved_logits, token, k, stream);
    else
      native::Argmax(saved_logits, token, 1, s.config.vocabulary, stream);
    current_rows = verified_rows;
    ++depth;
  }
  native::Check(hipGetLastError(), "launch Granite MTP");
  return {static_cast<const std::uint32_t*>(s.tokens.data()),
          static_cast<const float*>(s.logits.data()), depth};
}
}  // namespace granite
