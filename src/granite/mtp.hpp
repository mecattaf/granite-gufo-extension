#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "tensor.hpp"
#include "text.hpp"

namespace granite {

// Every sequence has independent head caches and pending chain rows. Persist
// these counters/flags with the pending payload when snapshotting a sequence.
struct MtpState {
  KvView cache;
  void* pending_hidden = nullptr;  // caller-owned BF16 [heads,hidden]
  std::vector<std::size_t> positions;
  std::vector<std::size_t> draft_positions;
  std::vector<std::uint8_t> pending_valid;
  MtpState() = default;
  MtpState(KvView cache, void* pending, std::size_t heads);
  void Reset();
};

struct MtpOutput {
  // Borrowed model scratch, valid until the next Commit on ANY sequence.
  // Copy ready draft IDs (and sampled q distributions) into the owning
  // sequence before another request runs or a checkpoint is captured.
  const std::uint32_t* tokens = nullptr;  // device [depth]
  const float* logits = nullptr;  // device [depth,vocabulary], raw draft logits
  std::size_t depth = 0;
};

// The selector enqueues one token into device_output using the supplied draft
// logits. Empty selector means deterministic smallest-id argmax. A sampled
// caller keeps the returned q logits for lossless p/q verification.
using DraftSelector =
    std::function<void(const float* logits, std::uint32_t* device_output,
                       std::size_t head, hipStream_t stream)>;

class MtpDecoder {
public:
  MtpDecoder(TensorLookup tensors, TextDecoder& target, std::size_t heads = 3);
  ~MtpDecoder();
  MtpDecoder(const MtpDecoder&) = delete;
  MtpDecoder& operator=(const MtpDecoder&) = delete;
  std::size_t heads() const noexcept;
  std::size_t ResidentBytes() const noexcept;
  std::size_t ScratchBytes() const noexcept;
  // Pure cold bound. max_rows counts verified inputs; each head may assemble
  // up to max_rows + heads() - 1 rows. Target decoder scratch is separate.
  std::size_t ScratchBytesForRows(std::size_t max_rows,
                                  std::size_t max_keys) const;
  // hidden[i] is the target's normalized hidden which predicted tokens[i].
  // On prefill, tokens are prompt[1:] followed by the target's first token.
  // Later calls provide only verified next tokens (accepted drafts + bonus),
  // and the corresponding accepted target hidden rows. Old unverified MTP
  // cache tails are trimmed before the chain commits, per sequence.
  MtpOutput Commit(const std::uint32_t* device_tokens,
                   const void* normalized_target_hidden, std::size_t rows,
                   MtpState& state, hipStream_t stream,
                   const DraftSelector& selector = {});

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};
}  // namespace granite
