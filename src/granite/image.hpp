#pragma once

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace granite {

enum class VisionKind { kDocling, kVision };
enum class ImageBackend { kTorchvision, kPil };

struct RgbImage {
  std::size_t width{};
  std::size_t height{};
  // Packed RGB8, row-major, already in the orientation used by the reference.
  std::span<const std::uint8_t> pixels;
};

struct PreparedImage {
  VisionKind kind{VisionKind::kDocling};
  ImageBackend backend{ImageBackend::kTorchvision};
  std::size_t original_width{};
  std::size_t original_height{};
  std::size_t grid_rows{};
  std::size_t grid_columns{};
  std::size_t tile_side{};
  std::size_t tile_count{};
  // Official processor's replacement for one <image> in the rendered prompt.
  std::string prompt_expansion;
  // Normalized FP32 NCHW. The encoder rounds inputs to BF16 before convolution,
  // as the pinned Transformers implementation does.
  std::vector<float> pixels;

  [[nodiscard]] std::size_t ImageTokenCount() const;
};

struct VisionPacking {
  std::size_t height{};
  std::size_t width{};
  std::size_t crop_top{};
  std::size_t crop_left{};
  std::size_t unpadded_height{};
  std::size_t unpadded_width{};
};
[[nodiscard]] VisionPacking GetVisionPacking(const PreparedImage& image);

// Matches the released Docling v2 2B defaults, including the dense-page rule.
[[nodiscard]] PreparedImage PrepareDoclingImage(
    const RgbImage& image, ImageBackend backend = ImageBackend::kTorchvision);
// Matches Granite Vision 5.0's LLaVA-NeXT global view, tiles and normalization.
[[nodiscard]] PreparedImage PrepareVisionImage(
    const RgbImage& image, ImageBackend backend = ImageBackend::kTorchvision);

// Exposed for the preprocessing oracle. RGB8 bicubic antialiasing uses the
// selected backend's coefficient quantization and two-pass rounding convention.
// Torchvision is the actual default of the pinned Transformers 5.23 baseline.
[[nodiscard]] std::vector<std::uint8_t> ResizeRgbBicubic(
    const RgbImage& image, std::size_t width, std::size_t height,
    ImageBackend backend = ImageBackend::kTorchvision);

}  // namespace granite
