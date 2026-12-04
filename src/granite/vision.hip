#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>

#include "native_ops.hpp"
#include "patch_convolution.hpp"
#include "vision.hpp"

namespace granite {
namespace {

using Bf16 = std::uint16_t;
using native::Check;
using native::DeviceBuffer;
constexpr unsigned kThreads = 256;
constexpr std::size_t kWidth = 1152;

__device__ float Read(Bf16 value) {
  return __uint_as_float(static_cast<unsigned>(value) << 16);
}
__host__ __device__ Bf16 Round(float value) {
#if defined(__HIP_DEVICE_COMPILE__)
  const unsigned bits = __float_as_uint(value);
#else
  const unsigned bits = std::bit_cast<unsigned>(value);
#endif
  if ((bits & 0x7fffffffU) > 0x7f800000U)
    return static_cast<Bf16>((bits >> 16) | 0x40U);
  return static_cast<Bf16>((bits + 0x7fffU + ((bits >> 16) & 1U)) >> 16);
}

__global__ void PatchKernel(const float* pixels, Bf16* patches,
                            std::size_t side, std::size_t tiles) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const auto grid = side / 16;
  const auto tokens = grid * grid;
  if (i >= tiles * tokens * 768)
    return;
  const auto patch = i / 768, component = i % 768;
  const auto tile = patch / tokens, token = patch % tokens;
  const auto channel = component / 256, pixel = component % 256;
  const auto y = (token / grid) * 16 + pixel / 16;
  const auto x = (token % grid) * 16 + pixel % 16;
  patches[i] = Round(pixels[((tile * 3 + channel) * side + y) * side + x]);
}

__global__ void PositionKernel(Bf16* hidden, const Bf16* positions,
                               std::size_t count, std::size_t tokens) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count)
    hidden[i] = Round(Read(hidden[i]) + Read(positions[i % (tokens * kWidth)]));
}

__global__ void ConvolutionLayoutBiasKernel(const Bf16* source,
                                            const Bf16* bias, Bf16* output,
                                            std::size_t tokens,
                                            std::size_t count) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const auto channel = i % kWidth, row = i / kWidth;
  const auto tile = row / tokens, token = row % tokens;
  output[i] = Round(Read(source[(tile * kWidth + channel) * tokens + token]) +
                    Read(bias[channel]));
}

__global__ void ShuffleKernel(const Bf16* source, Bf16* shuffled,
                              std::size_t side, std::size_t tiles) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  const auto small = side / 2;
  if (i >= tiles * small * small * (kWidth * 4))
    return;
  const auto row = i / (kWidth * 4), component = i % (kWidth * 4);
  const auto tile = row / (small * small), token = row % (small * small);
  const auto sub = component / kWidth;
  // This is the exact reshape/permute sequence of Docling's pixel_shuffle:
  // [top-left,top-right,bottom-left,bottom-right] channel blocks.
  const auto y = (token / small) * 2 + sub / 2;
  const auto x = (token % small) * 2 + sub % 2;
  shuffled[i] =
      source[((tile * side + y) * side + x) * kWidth + component % kWidth];
}

__global__ void FixedPositionKernel(Bf16* hidden, const Bf16* positions,
                                    std::size_t count,
                                    std::size_t tile_values) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count)
    hidden[i] = Round(Read(hidden[i]) + Read(positions[i % tile_values]));
}

__global__ void WindowQueriesKernel(const Bf16* source, const Bf16* query,
                                    Bf16* output, std::size_t tiles,
                                    int spatial_offset) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= tiles * 144 * kWidth)
    return;
  const auto channel = i % kWidth;
  const auto row = i / kWidth;
  const auto tile = row / 144, window = row % 144 / 16, local = row % 16;
  const auto small_y = (window / 3) * 4 + local / 4;
  const auto small_x = (window % 3) * 4 + local % 4;
  const auto at = [&](std::size_t y, std::size_t x) {
    return Read(source[((tile * 24 + y) * 24 + x) * kWidth + channel]);
  };
  float downsampled;
  if (spatial_offset >= 0) {
    downsampled =
        at(small_y * 2 + spatial_offset / 2, small_x * 2 + spatial_offset % 2);
  } else {
    // Area interpolation to half resolution: accumulate FP32, round BF16,
    // then add the separately stored BF16 query parameter.
    downsampled = Read(
        Round((at(small_y * 2, small_x * 2) + at(small_y * 2, small_x * 2 + 1) +
               at(small_y * 2 + 1, small_x * 2) +
               at(small_y * 2 + 1, small_x * 2 + 1)) *
              .25F));
  }
  output[i] = Round(downsampled + Read(query[local * kWidth + channel]));
}

__global__ void WindowEncoderKernel(const Bf16* source, const Bf16* positions,
                                    Bf16* output, std::size_t tiles) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= tiles * 576 * kWidth)
    return;
  const auto channel = i % kWidth;
  const auto row = i / kWidth;
  const auto tile = row / 576, window = row % 576 / 64, local = row % 64;
  const auto y = window / 3 * 8 + local / 8;
  const auto x = window % 3 * 8 + local % 8;
  output[i] =
      Round(Read(source[((tile * 24 + y) * 24 + x) * kWidth + channel]) +
            Read(positions[local * kWidth + channel]));
}

__global__ void UnwindowKernel(const Bf16* source, Bf16* output,
                               std::size_t tiles) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= tiles * 144 * kWidth)
    return;
  const auto channel = i % kWidth, row = i / kWidth;
  const auto tile = row / 144, token = row % 144;
  const auto y = token / 12, x = token % 12;
  const auto window = y / 4 * 3 + x / 4;
  const auto local = y % 4 * 4 + x % 4;
  output[i] = source[((tile * 9 + window) * 16 + local) * kWidth + channel];
}

__global__ void PackVisionKernel(const Bf16* source, const Bf16* newline,
                                 Bf16* output, std::size_t columns,
                                 VisionPacking packing, std::size_t width,
                                 std::size_t rows) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i >= rows * width)
    return;
  const auto channel = i % width, row = i / width;
  if (row < 144) {
    output[i] = source[i];  // Global tile is first.
    return;
  }
  const auto packed = row - 144;
  const auto y = packed / (packing.unpadded_width + 1);
  const auto x = packed % (packing.unpadded_width + 1);
  if (x == packing.unpadded_width) {
    output[i] = newline[channel];
    return;
  }
  const auto original_y = y + packing.crop_top;
  const auto original_x = x + packing.crop_left;
  const auto tile = 1 + (original_y / 12) * columns + original_x / 12;
  const auto token = original_y % 12 * 12 + original_x % 12;
  output[i] = source[(tile * 144 + token) * width + channel];
}

#define GRANITE_VISION_LAUNCH(kernel, count, stream, ...)                 \
  do {                                                                    \
    hipLaunchKernelGGL(kernel, dim3(((count) + kThreads - 1) / kThreads), \
                       dim3(kThreads), 0, stream, __VA_ARGS__);           \
    Check(hipGetLastError(), "launching Granite vision kernel");          \
  } while (false)

struct Work {
  DeviceBuffer hidden, normalized, query, key, value, attention, temporary,
      feed_forward;
  Work(std::size_t rows, std::size_t ff = 4304)
      : hidden(rows * kWidth * 2),
        normalized(rows * kWidth * 2),
        query(rows * kWidth * 2),
        key(rows * kWidth * 2),
        value(rows * kWidth * 2),
        attention(rows * kWidth * 2),
        temporary(rows * kWidth * 2),
        feed_forward(rows * ff * 2) {}
};

}  // namespace

struct VisionEncoder::Impl {
  VisionKind kind;
  std::string prefix;
  std::size_t side, tokens, output_width;
  std::map<std::string, DeviceBuffer, std::less<>> weights;
  native::Blas blas;
  std::unique_ptr<PatchConvolution> convolution;
  std::size_t resident{};
  // Initialized under the provider load/runtime lock, never changed by Encode.
  std::size_t convolution_workspace_bound{};

  Impl(const TensorLookup& lookup, VisionConfig config)
      : kind(config.kind),
        prefix(kind == VisionKind::kDocling
                   ? "model.vision_model"
                   : "model.vision_tower.vision_model"),
        side(kind == VisionKind::kDocling ? 512 : 384),
        tokens((side / 16) * (side / 16)),
        output_width(kind == VisionKind::kDocling ? 2048 : 2560) {
    const auto load = [&](const std::string& name,
                          std::initializer_list<std::uint64_t> shape) {
      const auto tensor = lookup(name);
      const std::vector<std::uint64_t> expected(shape);
      if (tensor.shape != expected ||
          tensor.dtype != gufo::safetensors::Dtype::kBF16)
        throw std::invalid_argument(
            "unexpected Granite vision tensor shape/type: " + name);
      std::size_t count = 1;
      for (auto dimension : shape)
        count *= dimension;
      if (tensor.bytes.size() != count * 2)
        throw std::invalid_argument("unexpected Granite vision tensor size: " +
                                    name);
      DeviceBuffer value;
      value.Upload(tensor.bytes);
      resident += value.size();
      weights.emplace(name, std::move(value));
    };
    const auto norm = [&](const std::string& name, std::size_t width) {
      load(name + ".weight", {width});
      load(name + ".bias", {width});
    };
    const auto affine = [&](const std::string& name, std::size_t out,
                            std::size_t in) {
      load(name + ".weight", {out, in});
      load(name + ".bias", {out});
    };
    load(prefix + ".embeddings.patch_embedding.weight", {kWidth, 3, 16, 16});
    load(prefix + ".embeddings.patch_embedding.bias", {kWidth});
    load(prefix + ".embeddings.position_embedding.weight", {tokens, kWidth});
    norm(prefix + ".post_layernorm", kWidth);
    for (std::size_t layer = 0; layer < 27; ++layer) {
      const auto p = prefix + ".encoder.layers." + std::to_string(layer);
      norm(p + ".layer_norm1", kWidth);
      norm(p + ".layer_norm2", kWidth);
      for (const auto* projection : {"q_proj", "k_proj", "v_proj", "out_proj"})
        affine(p + ".self_attn." + projection, kWidth, kWidth);
      affine(p + ".mlp.fc1", 4304, kWidth);
      affine(p + ".mlp.fc2", kWidth, 4304);
    }
    if (kind == VisionKind::kDocling) {
      const auto p = prefix + ".connector";
      norm(p + ".ln_in", kWidth);
      norm(p + ".ln_mid", output_width);
      norm(p + ".ln_out", output_width);
      load(p + ".coarse.projection.weight", {output_width, kWidth * 4});
      load(p + ".mlp_fc2.weight", {output_width, output_width});
      for (std::size_t tap = 0; tap < 3; ++tap) {
        const auto m = p + ".coarse.deepstack_mergers." + std::to_string(tap);
        norm(m + ".layer_norm", kWidth * 4);
        affine(m + ".linear_1", output_width, kWidth * 4);
        affine(m + ".linear_2", output_width, output_width);
      }
      std::vector<Bf16> position(256 * output_width);
      const auto quarter = output_width / 4;
      for (std::size_t row = 0; row < 256; ++row)
        for (std::size_t channel = 0; channel < output_width; ++channel) {
          // Checkpoint convention rolls [sin_h,cos_h,sin_w,cos_w] by D/2.
          const auto block = channel / quarter;
          const double coordinate = block < 2 ? row % 16 : row / 16;
          const double angle =
              coordinate /
              std::pow(10000.,
                       static_cast<double>(channel % quarter) / quarter);
          // Torch builds float64 -> float32 before casting the buffer to BF16.
          position[row * output_width + channel] = Round(static_cast<float>(
              block % 2 ? std::cos(angle) : std::sin(angle)));
        }
      DeviceBuffer value;
      value.Upload(std::as_bytes(std::span(position)));
      resident += value.size();
      weights.emplace("fixed_position", std::move(value));
    } else {
      convolution = std::make_unique<PatchConvolution>();
      for (std::size_t tiles = 1; tiles <= 11; ++tiles)
        convolution_workspace_bound =
            std::max(convolution_workspace_bound,
                     convolution->RequiredWorkspace(tiles, side));
      load("model.image_newline", {output_width});
      for (std::size_t i = 0; i < 8; ++i) {
        const auto p = std::string(i < 4 ? "model.layerwise_projectors."
                                         : "model.spatial_projectors.") +
                       std::to_string(i % 4);
        norm(p + ".norm", kWidth);
        load(p + ".query", {1, 16, kWidth});
        load(p + ".image_positions", {1, 64, kWidth});
        affine(p + ".out_linear", output_width, kWidth);
        norm(p + ".qformer.layernorm", kWidth);
        for (const auto* attention : {"attention", "crossattention"}) {
          const auto a = p + ".qformer.encoder.layer.0." + attention;
          for (const auto* projection : {"query", "key", "value"})
            affine(a + ".attention." + projection, kWidth, kWidth);
          affine(a + ".output.dense", kWidth, kWidth);
          norm(a + ".output.LayerNorm", kWidth);
        }
        affine(p + ".qformer.encoder.layer.0.intermediate_query.dense", 3072,
               kWidth);
        affine(p + ".qformer.encoder.layer.0.output_query.dense", kWidth, 3072);
        norm(p + ".qformer.encoder.layer.0.output_query.LayerNorm", kWidth);
      }
    }
  }

  const void* W(const std::string& name) const {
    return weights.at(name).data();
  }
  void Norm(const void* input, void* output, const std::string& name,
            std::size_t rows, std::size_t width, float epsilon,
            hipStream_t stream) {
    native::LayerNorm(input, W(name + ".weight"), W(name + ".bias"), output,
                      rows, width, epsilon, stream);
  }
  void Linear(const void* input, void* output, const std::string& name,
              std::size_t rows, std::size_t out, std::size_t in,
              hipStream_t stream, bool bias = true) {
    if (bias)
      blas.LinearBias(input, W(name + ".weight"), W(name + ".bias"), output,
                      rows, out, in, stream);
    else
      blas.Linear(input, W(name + ".weight"), output, rows, out, in, stream);
  }

  std::vector<DeviceBuffer> EncodeTower(const PreparedImage& image,
                                        hipStream_t stream,
                                        const VisionObserver& observer) {
    const auto rows = image.tile_count * tokens;
    Work b(rows);
    DeviceBuffer pixels;
    pixels.Upload(std::as_bytes(std::span(image.pixels)));
    DeviceBuffer patches(rows * 768 * 2);
    if (convolution) {
      native::FloatToBf16(static_cast<const float*>(pixels.data()),
                          patches.data(), image.pixels.size(), stream);
      convolution->Forward(patches.data(),
                           W(prefix + ".embeddings.patch_embedding.weight"),
                           b.normalized.data(), image.tile_count, side, stream);
      GRANITE_VISION_LAUNCH(ConvolutionLayoutBiasKernel, rows * kWidth, stream,
                            static_cast<const Bf16*>(b.normalized.data()),
                            static_cast<const Bf16*>(
                                W(prefix + ".embeddings.patch_embedding.bias")),
                            static_cast<Bf16*>(b.hidden.data()), tokens,
                            rows * kWidth);
    } else {
      GRANITE_VISION_LAUNCH(PatchKernel, rows * 768, stream,
                            static_cast<const float*>(pixels.data()),
                            static_cast<Bf16*>(patches.data()), side,
                            image.tile_count);
      // Docling's measured MIOpen Conv2d result is reproduced by this qualified
      // im2col GEMM, including the separately rounded BF16 bias operation.
      Linear(patches.data(), b.hidden.data(),
             prefix + ".embeddings.patch_embedding", rows, kWidth, 768, stream,
             false);
      native::Bias(b.hidden.data(),
                   W(prefix + ".embeddings.patch_embedding.bias"), rows, kWidth,
                   stream);
    }
    if (observer)
      observer("vision.patch_conv", b.hidden.data(), rows, kWidth, stream);
    GRANITE_VISION_LAUNCH(
        PositionKernel, rows * kWidth, stream,
        static_cast<Bf16*>(b.hidden.data()),
        static_cast<const Bf16*>(
            W(prefix + ".embeddings.position_embedding.weight")),
        rows * kWidth, tokens);
    if (observer)
      observer("vision.embeddings", b.hidden.data(), rows, kWidth, stream);
    std::vector<DeviceBuffer> taps;
    const std::array<std::size_t, 4> selected =
        kind == VisionKind::kDocling
            ? std::array<std::size_t, 4>{8, 16, 24, 99}
            : std::array<std::size_t, 4>{8, 14, 20, 26};
    for (std::size_t layer = 0; layer < 27; ++layer) {
      const auto p = prefix + ".encoder.layers." + std::to_string(layer);
      Norm(b.hidden.data(), b.normalized.data(), p + ".layer_norm1", rows,
           kWidth, 1e-6F, stream);
      if (observer && layer == 0)
        observer("vision.block.0.norm1", b.normalized.data(), rows, kWidth,
                 stream);
      Linear(b.normalized.data(), b.query.data(), p + ".self_attn.q_proj", rows,
             kWidth, kWidth, stream);
      Linear(b.normalized.data(), b.key.data(), p + ".self_attn.k_proj", rows,
             kWidth, kWidth, stream);
      Linear(b.normalized.data(), b.value.data(), p + ".self_attn.v_proj", rows,
             kWidth, kWidth, stream);
      if (observer && layer == 0) {
        observer("vision.block.0.query", b.query.data(), rows, kWidth, stream);
        observer("vision.block.0.key", b.key.data(), rows, kWidth, stream);
        observer("vision.block.0.value", b.value.data(), rows, kWidth, stream);
      }
      for (std::size_t tile = 0; tile < image.tile_count; ++tile) {
        const auto offset = tile * tokens * kWidth;
        blas.Attention(
            static_cast<const Bf16*>(b.query.data()) + offset,
            static_cast<const Bf16*>(b.key.data()) + offset,
            static_cast<const Bf16*>(b.value.data()) + offset,
            static_cast<Bf16*>(b.attention.data()) + offset, tokens, tokens, 16,
            16, 72, static_cast<float>(1. / std::sqrt(72.)), false, 0, stream);
      }
      if (observer && layer == 0)
        observer("vision.block.0.attn_raw", b.attention.data(), rows, kWidth,
                 stream);
      Linear(b.attention.data(), b.temporary.data(), p + ".self_attn.out_proj",
             rows, kWidth, kWidth, stream);
      if (observer && layer == 0)
        observer("vision.block.0.out_proj", b.temporary.data(), rows, kWidth,
                 stream);
      native::Add(b.hidden.data(), b.temporary.data(), b.hidden.data(),
                  rows * kWidth, 1.F, stream);
      if (observer && layer == 0)
        observer("vision.block.0.attn_residual", b.hidden.data(), rows, kWidth,
                 stream);
      Norm(b.hidden.data(), b.normalized.data(), p + ".layer_norm2", rows,
           kWidth, 1e-6F, stream);
      if (observer && layer == 0)
        observer("vision.block.0.norm2", b.normalized.data(), rows, kWidth,
                 stream);
      Linear(b.normalized.data(), b.feed_forward.data(), p + ".mlp.fc1", rows,
             4304, kWidth, stream);
      if (observer && layer == 0)
        observer("vision.block.0.fc1", b.feed_forward.data(), rows, 4304,
                 stream);
      native::Gelu(b.feed_forward.data(), b.feed_forward.data(), rows * 4304,
                   true, stream);
      if (observer && layer == 0)
        observer("vision.block.0.gelu", b.feed_forward.data(), rows, 4304,
                 stream);
      Linear(b.feed_forward.data(), b.temporary.data(), p + ".mlp.fc2", rows,
             kWidth, 4304, stream);
      if (observer && layer == 0)
        observer("vision.block.0.fc2", b.temporary.data(), rows, kWidth,
                 stream);
      native::Add(b.hidden.data(), b.temporary.data(), b.hidden.data(),
                  rows * kWidth, 1.F, stream);
      if (observer)
        observer("vision.block." + std::to_string(layer), b.hidden.data(), rows,
                 kWidth, stream);
      if (std::find(selected.begin(), selected.end(), layer) !=
          selected.end()) {
        DeviceBuffer tap(rows * kWidth * 2);
        Check(hipMemcpyAsync(tap.data(), b.hidden.data(), tap.size(),
                             hipMemcpyDeviceToDevice, stream),
              "capturing Granite vision layer");
        taps.push_back(std::move(tap));
      }
    }
    if (kind == VisionKind::kDocling) {
      Norm(b.hidden.data(), b.normalized.data(), prefix + ".post_layernorm",
           rows, kWidth, 1e-6F, stream);
      if (observer)
        observer("vision.post_layernorm", b.normalized.data(), rows, kWidth,
                 stream);
      taps.push_back(std::move(b.normalized));
    }
    // The local scratch cannot be freed while asynchronous kernels still use
    // it.
    Check(hipStreamSynchronize(stream), "finishing Granite vision tower");
    return taps;
  }

  void DoclingProject(const PreparedImage& image,
                      const std::vector<DeviceBuffer>& taps,
                      VisionEmbeddings& result, hipStream_t stream) {
    const auto rows = result.rows;
    DeviceBuffer normalized(image.tile_count * tokens * kWidth * 2);
    DeviceBuffer shuffled(rows * kWidth * 4 * 2);
    DeviceBuffer intermediate(rows * output_width * 2);
    DeviceBuffer projected(rows * output_width * 2);
    const auto p = prefix + ".connector";
    Norm(taps[3].data(), normalized.data(), p + ".ln_in",
         image.tile_count * tokens, kWidth, 1e-5F, stream);
    GRANITE_VISION_LAUNCH(ShuffleKernel, rows * kWidth * 4, stream,
                          static_cast<const Bf16*>(normalized.data()),
                          static_cast<Bf16*>(shuffled.data()), side / 16,
                          image.tile_count);
    Linear(shuffled.data(), projected.data(), p + ".coarse.projection", rows,
           output_width, kWidth * 4, stream, false);
    GRANITE_VISION_LAUNCH(FixedPositionKernel, rows * output_width, stream,
                          static_cast<Bf16*>(projected.data()),
                          static_cast<const Bf16*>(W("fixed_position")),
                          rows * output_width, std::size_t(256 * output_width));
    Norm(projected.data(), intermediate.data(), p + ".ln_mid", rows,
         output_width, 1e-5F, stream);
    native::Gelu(intermediate.data(), intermediate.data(), rows * output_width,
                 false, stream);
    Linear(intermediate.data(), projected.data(), p + ".mlp_fc2", rows,
           output_width, output_width, stream, false);
    Norm(projected.data(), const_cast<void*>(result.initial_data),
         p + ".ln_out", rows, output_width, 1e-5F, stream);
    for (std::size_t tap = 0; tap < 3; ++tap) {
      const auto m = p + ".coarse.deepstack_mergers." + std::to_string(tap);
      GRANITE_VISION_LAUNCH(ShuffleKernel, rows * kWidth * 4, stream,
                            static_cast<const Bf16*>(taps[tap].data()),
                            static_cast<Bf16*>(shuffled.data()), side / 16,
                            image.tile_count);
      Norm(shuffled.data(), shuffled.data(), m + ".layer_norm", rows,
           kWidth * 4, 1e-5F, stream);
      Linear(shuffled.data(), intermediate.data(), m + ".linear_1", rows,
             output_width, kWidth * 4, stream);
      native::Gelu(intermediate.data(), intermediate.data(),
                   rows * output_width, false, stream);
      Linear(intermediate.data(), const_cast<void*>(result.additions[tap].data),
             m + ".linear_2", rows, output_width, output_width, stream);
    }
    Check(hipStreamSynchronize(stream), "finishing Docling connector");
  }

  void VisionProject(const PreparedImage& image, const void* input,
                     const std::string& p, int spatial_offset, void* output,
                     hipStream_t stream) {
    const auto tiles = image.tile_count;
    const auto query_rows = tiles * 144, encoder_rows = tiles * 576;
    DeviceBuffer normalized(encoder_rows * kWidth * 2),
        encoder(encoder_rows * kWidth * 2);
    Work b(query_rows, 3072);
    DeviceBuffer cross_key(encoder_rows * kWidth * 2),
        cross_value(encoder_rows * kWidth * 2);
    Norm(input, normalized.data(), p + ".norm", encoder_rows, kWidth, 1e-6F,
         stream);
    GRANITE_VISION_LAUNCH(WindowQueriesKernel, query_rows * kWidth, stream,
                          static_cast<const Bf16*>(normalized.data()),
                          static_cast<const Bf16*>(W(p + ".query")),
                          static_cast<Bf16*>(b.hidden.data()), tiles,
                          spatial_offset);
    GRANITE_VISION_LAUNCH(WindowEncoderKernel, encoder_rows * kWidth, stream,
                          static_cast<const Bf16*>(normalized.data()),
                          static_cast<const Bf16*>(W(p + ".image_positions")),
                          static_cast<Bf16*>(encoder.data()), tiles);
    Norm(b.hidden.data(), b.hidden.data(), p + ".qformer.layernorm", query_rows,
         kWidth, 1e-12F, stream);
    for (const bool cross : {false, true}) {
      const auto a = p + ".qformer.encoder.layer.0." +
                     (cross ? "crossattention" : "attention");
      const auto keys = cross ? encoder_rows : query_rows;
      auto* key_output = cross ? cross_key.data() : b.key.data();
      auto* value_output = cross ? cross_value.data() : b.value.data();
      const auto* key_input = cross ? encoder.data() : b.hidden.data();
      Linear(b.hidden.data(), b.query.data(), a + ".attention.query",
             query_rows, kWidth, kWidth, stream);
      Linear(key_input, key_output, a + ".attention.key", keys, kWidth, kWidth,
             stream);
      Linear(key_input, value_output, a + ".attention.value", keys, kWidth,
             kWidth, stream);
      for (std::size_t window = 0; window < tiles * 9; ++window) {
        blas.Attention(
            static_cast<const Bf16*>(b.query.data()) + window * 16 * kWidth,
            static_cast<const Bf16*>(key_output) +
                window * (cross ? 64 : 16) * kWidth,
            static_cast<const Bf16*>(value_output) +
                window * (cross ? 64 : 16) * kWidth,
            static_cast<Bf16*>(b.attention.data()) + window * 16 * kWidth, 16,
            cross ? 64 : 16, 18, 18, 64, .125F, false, 0, stream);
      }
      Linear(b.attention.data(), b.temporary.data(), a + ".output.dense",
             query_rows, kWidth, kWidth, stream);
      native::Add(b.hidden.data(), b.temporary.data(), b.hidden.data(),
                  query_rows * kWidth, 1.F, stream);
      Norm(b.hidden.data(), b.hidden.data(), a + ".output.LayerNorm",
           query_rows, kWidth, 1e-12F, stream);
    }
    const auto q = p + ".qformer.encoder.layer.0";
    Linear(b.hidden.data(), b.feed_forward.data(),
           q + ".intermediate_query.dense", query_rows, 3072, kWidth, stream);
    native::Gelu(b.feed_forward.data(), b.feed_forward.data(),
                 query_rows * 3072, false, stream);
    Linear(b.feed_forward.data(), b.temporary.data(), q + ".output_query.dense",
           query_rows, kWidth, 3072, stream);
    native::Add(b.hidden.data(), b.temporary.data(), b.hidden.data(),
                query_rows * kWidth, 1.F, stream);
    Norm(b.hidden.data(), b.hidden.data(), q + ".output_query.LayerNorm",
         query_rows, kWidth, 1e-12F, stream);
    GRANITE_VISION_LAUNCH(UnwindowKernel, query_rows * kWidth, stream,
                          static_cast<const Bf16*>(b.hidden.data()),
                          static_cast<Bf16*>(b.normalized.data()), tiles);
    DeviceBuffer projected(query_rows * output_width * 2);
    Linear(b.normalized.data(), projected.data(), p + ".out_linear", query_rows,
           output_width, kWidth, stream);
    GRANITE_VISION_LAUNCH(
        PackVisionKernel, image.ImageTokenCount() * output_width, stream,
        static_cast<const Bf16*>(projected.data()),
        static_cast<const Bf16*>(W("model.image_newline")),
        static_cast<Bf16*>(output), image.grid_columns, GetVisionPacking(image),
        output_width, image.ImageTokenCount());
    Check(hipStreamSynchronize(stream), "finishing Vision Q-Former projector");
  }
};

VisionEmbeddings::~VisionEmbeddings() {
  for (auto* allocation : allocations_)
    (void)hipFree(allocation);
}
std::size_t VisionEmbeddings::ResidentBytes() const noexcept {
  return rows * width * 2 * (additions.size() + (initial_data ? 1 : 0));
}

VisionEncoder::VisionEncoder(const TensorLookup& lookup, VisionConfig config)
    : impl_(std::make_unique<Impl>(lookup, config)) {}
VisionEncoder::~VisionEncoder() = default;

std::shared_ptr<const VisionEmbeddings> VisionEncoder::Encode(
    const PreparedImage& image, hipStream_t stream,
    const VisionObserver& observer) {
  if (image.kind != impl_->kind || image.tile_side != impl_->side ||
      !image.original_width || !image.original_height || !image.grid_rows ||
      !image.grid_columns || image.grid_rows > 16 || image.grid_columns > 16 ||
      !image.tile_count || image.tile_count > 55 ||
      image.tile_count != image.grid_rows * image.grid_columns +
                              (impl_->kind == VisionKind::kVision ||
                                       image.grid_rows * image.grid_columns > 1
                                   ? 1
                                   : 0) ||
      image.pixels.size() != image.tile_count * 3 * impl_->side * impl_->side)
    throw std::invalid_argument(
        "prepared image does not match Granite vision encoder");
  auto result = std::shared_ptr<VisionEmbeddings>(new VisionEmbeddings);
  result->allocations_.reserve(9);
  result->rows = image.ImageTokenCount();
  result->width = impl_->output_width;
  const auto allocate = [&] {
    void* memory = nullptr;
    Check(hipMalloc(&memory, result->rows * result->width * 2),
          "allocating Granite image embeddings");
    result->allocations_.push_back(memory);
    return memory;
  };
  if (impl_->kind == VisionKind::kDocling) {
    result->initial_data = allocate();
    for (std::size_t layer = 0; layer < 3; ++layer)
      result->additions.push_back({layer, ImageInjection::kAfterLayer,
                                   result->rows, result->width, allocate()});
  } else {
    for (auto layer : {9U, 6U, 3U, 0U, 12U, 15U, 18U, 21U})
      result->additions.push_back({layer, ImageInjection::kBeforeLayer,
                                   result->rows, result->width, allocate()});
  }
  const auto taps = impl_->EncodeTower(image, stream, observer);
  if (impl_->kind == VisionKind::kDocling) {
    impl_->DoclingProject(image, taps, *result, stream);
  } else {
    for (std::size_t i = 0; i < 8; ++i) {
      const auto p = std::string(i < 4 ? "model.layerwise_projectors."
                                       : "model.spatial_projectors.") +
                     std::to_string(i % 4);
      impl_->VisionProject(image, taps[i < 4 ? i : 3].data(), p,
                           i < 4 ? -1 : static_cast<int>(i - 4),
                           const_cast<void*>(result->additions[i].data),
                           stream);
    }
  }
  if (observer) {
    if (result->initial_data)
      observer("image.initial", result->initial_data, result->rows,
               result->width, stream);
    for (const auto& addition : result->additions)
      observer(std::string(addition.injection == ImageInjection::kAfterLayer
                               ? "image.after."
                               : "image.before.") +
                   std::to_string(addition.decoder_layer),
               addition.data, addition.rows, addition.width, stream);
    Check(hipStreamSynchronize(stream),
          "finishing Granite vision oracle copies");
  }
  return result;
}

std::size_t VisionEncoder::ResidentBytes() const noexcept {
  return impl_->resident;
}
std::size_t VisionEncoder::PatchWorkspaceBytes() const noexcept {
  return impl_->convolution ? impl_->convolution->WorkspaceBytes() : 0;
}
std::size_t VisionEncoder::ScratchBytes(const PreparedImage& image) const {
  return ScratchBytesForTiles(image.tile_count);
}
std::size_t VisionEncoder::ScratchBytesForTiles(std::size_t tiles) const {
  const std::size_t maximum = impl_->kind == VisionKind::kDocling ? 55 : 11;
  if (!tiles || tiles > maximum)
    throw std::invalid_argument("invalid Granite tile count for scratch claim");
  const auto rows = tiles * impl_->tokens;
  constexpr std::size_t taps = 4;
  // Full tower workspace, retained taps and input staging dominate either
  // connector. Include a conservative per-handle attention/GEMM reserve before
  // the first invocation has populated Blas::ScratchBytes().
  return rows * (768 + (7 + taps) * kWidth + 4304) * 2 +
         tiles * 3 * impl_->side * impl_->side * sizeof(float) +
         // The pinned Blas uses a fixed 80 MiB hipBLASLt workspace. Vision's
         // noncausal AOTriton path allocates no mask/counter buffers. Keep 128
         // MiB as a conservative pure bound, without reading a live mutable
         // handle.
         128 * 1024 * 1024 + impl_->convolution_workspace_bound;
}

}  // namespace granite
