#pragma once

#include "image.hpp"
#include "tensor.hpp"

#include <hip/hip_runtime.h>

#include <cstddef>
#include <functional>
#include <memory>
#include <string_view>
#include <vector>

namespace granite {

enum class ImageInjection { kBeforeLayer, kAfterLayer };

struct LayerImageEmbeddings {
  std::size_t decoder_layer{};
  ImageInjection injection{ImageInjection::kBeforeLayer};
  std::size_t rows{};
  std::size_t width{};
  const void* data{};  // Device BF16, row-major, owned by VisionEmbeddings.
};

class VisionEmbeddings {
 public:
  ~VisionEmbeddings();
  VisionEmbeddings(const VisionEmbeddings&) = delete;
  VisionEmbeddings& operator=(const VisionEmbeddings&) = delete;

  // Docling replaces the ordinary image-token embedding with initial_data
  // BEFORE the decoder's embedding_multiplier. Vision uses zero image-token
  // embeddings and only before-layer additions.
  const void* initial_data{};
  std::size_t rows{};
  std::size_t width{};
  std::vector<LayerImageEmbeddings> additions;
  [[nodiscard]] std::size_t ResidentBytes() const noexcept;

 private:
  friend class VisionEncoder;
  VisionEmbeddings() = default;
  std::vector<void*> allocations_;
};

struct VisionConfig {
  VisionKind kind{VisionKind::kDocling};
  [[nodiscard]] static VisionConfig Docling() { return {VisionKind::kDocling}; }
  [[nodiscard]] static VisionConfig Vision() { return {VisionKind::kVision}; }
};

// Optional numerical-oracle hook. Borrowed device BF16 spans are valid during
// the callback only. Any copy must use the supplied stream or synchronize it.
using VisionObserver = std::function<void(std::string_view, const void*,
                                         std::size_t, std::size_t, hipStream_t)>;

class VisionEncoder {
 public:
  VisionEncoder(const TensorLookup& lookup, VisionConfig config);
  ~VisionEncoder();
  VisionEncoder(const VisionEncoder&) = delete;
  VisionEncoder& operator=(const VisionEncoder&) = delete;

  // Serialized by its owning runner. Results are complete on return; immutable
  // embeddings may outlive this encoder and be cached/shared across sessions.
  [[nodiscard]] std::shared_ptr<const VisionEmbeddings> Encode(
      const PreparedImage& image, hipStream_t stream,
      const VisionObserver& observer = {});
  [[nodiscard]] std::size_t ResidentBytes() const noexcept;
  [[nodiscard]] std::size_t PatchWorkspaceBytes() const noexcept;
  // Conservative temporary-device bound, excluding results. These queries are
  // pure after construction and may run concurrently with Encode.
  [[nodiscard]] std::size_t ScratchBytes(const PreparedImage& image) const;
  [[nodiscard]] std::size_t ScratchBytesForTiles(std::size_t tiles) const;

 private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace granite
