#include "image.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <utility>

namespace granite {
namespace {

void Validate(const RgbImage& image) {
  constexpr std::size_t kMaxPixels = 32 * 1024 * 1024;
  if (!image.width || !image.height ||
      image.width > kMaxPixels / image.height ||
      image.pixels.size() != image.width * image.height * 3)
    throw std::invalid_argument("invalid or oversized RGB image");
}

struct Coefficients {
  std::size_t first{};
  unsigned precision{22};
  std::vector<std::int32_t> weights;
};

double Cubic(double x) {
  x = std::abs(x);
  if (x < 1.)
    return (1.5 * x - 2.5) * x * x + 1.;
  if (x < 2.)
    return (((x - 5.) * x + 8.) * x - 4.) * -.5;
  return 0.;
}

std::vector<Coefficients> MakeCoefficients(std::size_t input,
                                           std::size_t output,
                                           ImageBackend backend) {
  const double scale = static_cast<double>(input) / output;
  const double filter_scale = std::max(1., scale);
  const double support = 2. * filter_scale;
  std::vector<Coefficients> result(output);
  std::vector<std::vector<double>> normalized_weights(output);
  double maximum_weight = 0.;
  for (std::size_t x = 0; x < output; ++x) {
    const double center = (x + .5) * scale;
    const auto first = std::max<std::int64_t>(
        0, static_cast<std::int64_t>(center - support + .5));
    const auto last = std::min<std::int64_t>(
        input, static_cast<std::int64_t>(center + support + .5));
    auto& coefficient = result[x];
    coefficient.first = first;
    std::vector<double> weights(last - first);
    double sum = 0.;
    for (std::size_t k = 0; k < weights.size(); ++k) {
      weights[k] = Cubic((k + first - center + .5) / filter_scale);
      sum += weights[k];
    }
    for (auto& weight : weights) {
      weight = sum ? weight / sum : weight;
      maximum_weight = std::max(maximum_weight, weight);
    }
    normalized_weights[x] = std::move(weights);
  }
  // PyTorch 2.13's uint8 antialiased CPU path quantizes the axis-wide
  // coefficients to signed int16, choosing the largest safe precision.
  // Pillow uses a fixed signed int32 coefficient with 22 fractional bits.
  unsigned precision = 22;
  if (backend == ImageBackend::kTorchvision)
    for (precision = 0; precision < 22; ++precision)
      if (static_cast<int>(.5 + maximum_weight * (1 << (precision + 1))) >=
          (1 << 15))
        break;
  for (std::size_t x = 0; x < output; ++x) {
    auto& coefficient = result[x];
    coefficient.precision = precision;
    coefficient.weights.reserve(normalized_weights[x].size());
    for (double weight : normalized_weights[x]) {
      const double fixed = weight * (1 << precision);
      coefficient.weights.push_back(
          static_cast<std::int32_t>(fixed + (fixed < 0 ? -.5 : .5)));
    }
  }
  return result;
}

std::uint8_t Clip(std::int64_t value, unsigned precision) {
  return static_cast<std::uint8_t>(
      std::clamp<std::int64_t>(value >> precision, 0, 255));
}

std::pair<std::size_t, std::size_t> DoclingGrid(const RgbImage& image,
                                                std::size_t budget) {
  std::vector<std::pair<std::size_t, std::size_t>> grids;
  const auto side = std::min<std::size_t>(budget, 16);
  for (std::size_t w = 1; w <= side; ++w)
    for (std::size_t h = 1; h <= side; ++h)
      if (w * h <= budget)
        grids.emplace_back(w, h);
  // Python's stable sorted(key=area) preserves width-then-height order on ties.
  std::stable_sort(grids.begin(), grids.end(), [](auto a, auto b) {
    return a.first * a.second < b.first * b.second;
  });
  double best_difference = std::numeric_limits<double>::infinity();
  std::pair<std::size_t, std::size_t> best{1, 1};
  const double aspect = static_cast<double>(image.width) / image.height;
  const double area = static_cast<double>(image.width) * image.height;
  for (auto grid : grids) {
    const double difference =
        std::abs(aspect - static_cast<double>(grid.first) / grid.second);
    if (difference < best_difference ||
        (difference == best_difference &&
         area > .5 * 512 * 512 * grid.first * grid.second)) {
      best_difference = difference;
      best = grid;
    }
  }
  return best;
}

void AppendTile(PreparedImage& result, std::span<const std::uint8_t> rgb,
                std::size_t source_width, std::size_t top, std::size_t left,
                const std::array<float, 3>& mean,
                const std::array<float, 3>& stddev) {
  const auto side = result.tile_side;
  const auto offset = result.pixels.size();
  result.pixels.resize(offset + 3 * side * side);
  for (std::size_t channel = 0; channel < 3; ++channel)
    for (std::size_t y = 0; y < side; ++y)
      for (std::size_t x = 0; x < side; ++x) {
        const auto value =
            rgb[((top + y) * source_width + left + x) * 3 + channel];
        // Transformers' PIL backend rescales through float64, casts to float32,
        // then subtracts/divides using float32 mean and standard deviation.
        float normalized;
        if (result.backend == ImageBackend::kTorchvision) {
          const float scaled_mean = mean[channel] * 255.F;
          const float scaled_std = stddev[channel] * 255.F;
          const float centered = static_cast<float>(value) - scaled_mean;
          normalized = centered / scaled_std;
        } else {
          const float scaled =
              static_cast<float>(static_cast<double>(value) * (1. / 255.));
          const float centered = scaled - mean[channel];
          normalized = centered / stddev[channel];
        }
        result.pixels[offset + channel * side * side + y * side + x] =
            normalized;
      }
  ++result.tile_count;
}

constexpr std::array<std::pair<std::size_t, std::size_t>, 27> kVisionGrids{
    {{1, 1},  {1, 2}, {1, 3}, {1, 4}, {1, 5}, {1, 6}, {1, 7}, {1, 8}, {1, 9},
     {1, 10}, {2, 1}, {2, 2}, {2, 3}, {2, 4}, {2, 5}, {3, 1}, {3, 2}, {3, 3},
     {4, 1},  {4, 2}, {5, 1}, {5, 2}, {6, 1}, {7, 1}, {8, 1}, {9, 1}, {10, 1}}};

std::pair<std::size_t, std::size_t> VisionGrid(const RgbImage& image) {
  std::size_t maximum_effective = 0;
  std::size_t minimum_waste = std::numeric_limits<std::size_t>::max();
  std::pair<std::size_t, std::size_t> best{1, 1};
  for (auto [rows, columns] : kVisionGrids) {
    const std::size_t height = rows * 384, width = columns * 384;
    const double scale = std::min(static_cast<double>(width) / image.width,
                                  static_cast<double>(height) / image.height);
    const auto scaled_width = static_cast<std::size_t>(image.width * scale);
    const auto scaled_height = static_cast<std::size_t>(image.height * scale);
    const auto effective =
        std::min(scaled_width * scaled_height, image.width * image.height);
    const auto waste = width * height - effective;
    if (effective > maximum_effective ||
        (effective == maximum_effective && waste < minimum_waste)) {
      maximum_effective = effective;
      minimum_waste = waste;
      best = {rows, columns};
    }
  }
  return best;
}

}  // namespace

std::vector<std::uint8_t> ResizeRgbBicubic(const RgbImage& image,
                                           std::size_t width,
                                           std::size_t height,
                                           ImageBackend backend) {
  Validate(image);
  if (!width || !height || width > 64 * 1024 * 1024 / height)
    throw std::invalid_argument("invalid resize dimensions");
  const auto horizontal = MakeCoefficients(image.width, width, backend);
  const auto vertical = MakeCoefficients(image.height, height, backend);
  std::vector<std::uint8_t> intermediate(width * image.height * 3);
  if (width == image.width) {
    std::copy(image.pixels.begin(), image.pixels.end(), intermediate.begin());
  } else {
    for (std::size_t y = 0; y < image.height; ++y)
      for (std::size_t x = 0; x < width; ++x)
        for (std::size_t c = 0; c < 3; ++c) {
          const auto& coefficient = horizontal[x];
          std::int64_t sum = 1 << (coefficient.precision - 1);
          for (std::size_t k = 0; k < coefficient.weights.size(); ++k)
            sum +=
                static_cast<std::int64_t>(
                    image.pixels[(y * image.width + coefficient.first + k) * 3 +
                                 c]) *
                coefficient.weights[k];
          intermediate[(y * width + x) * 3 + c] =
              Clip(sum, coefficient.precision);
        }
  }
  if (height == image.height)
    return intermediate;
  std::vector<std::uint8_t> result(width * height * 3);
  for (std::size_t y = 0; y < height; ++y)
    for (std::size_t x = 0; x < width; ++x)
      for (std::size_t c = 0; c < 3; ++c) {
        const auto& coefficient = vertical[y];
        std::int64_t sum = 1 << (coefficient.precision - 1);
        for (std::size_t k = 0; k < coefficient.weights.size(); ++k)
          sum +=
              static_cast<std::int64_t>(
                  intermediate[((coefficient.first + k) * width + x) * 3 + c]) *
              coefficient.weights[k];
        result[(y * width + x) * 3 + c] = Clip(sum, coefficient.precision);
      }
  return result;
}

PreparedImage PrepareDoclingImage(const RgbImage& image, ImageBackend backend) {
  Validate(image);
  auto [columns, rows] = DoclingGrid(image, 32);
  const double aspect = static_cast<double>(image.width) / image.height;
  if (aspect <= 2.5 && static_cast<double>(columns * 512) / image.width < .75)
    std::tie(columns, rows) = DoclingGrid(image, 54);
  PreparedImage result;
  result.kind = VisionKind::kDocling;
  result.backend = backend;
  result.original_width = image.width;
  result.original_height = image.height;
  result.grid_rows = rows;
  result.grid_columns = columns;
  result.tile_side = 512;
  const auto tiles = rows * columns + (rows * columns > 1 ? 1 : 0);
  result.pixels.reserve(tiles * 3 * 512 * 512);
  const auto resized =
      ResizeRgbBicubic(image, columns * 512, rows * 512, backend);
  constexpr std::array<float, 3> mean{.48145466F, .4578275F, .40821073F};
  constexpr std::array<float, 3> stddev{.26862954F, .26130258F, .27577711F};
  for (std::size_t row = 0; row < rows; ++row)
    for (std::size_t column = 0; column < columns; ++column)
      AppendTile(result, resized, columns * 512, row * 512, column * 512, mean,
                 stddev);
  if (rows * columns > 1) {
    const auto thumbnail = ResizeRgbBicubic(image, 512, 512, backend);
    AppendTile(result, thumbnail, 512, 0, 0, mean, stddev);
  }
  std::string image_tokens;
  for (std::size_t i = 0; i < 256; ++i)
    image_tokens += "<image>";
  for (std::size_t row = 0; row < rows; ++row) {
    for (std::size_t column = 0; column < columns; ++column)
      result.prompt_expansion +=
          "<fake_token_around_image><row_" + std::to_string(row + 1) + "_col_" +
          std::to_string(column + 1) + ">" + image_tokens;
    result.prompt_expansion += '\n';
  }
  if (rows * columns > 1)
    result.prompt_expansion += "\n<fake_token_around_image><global-img>" +
                               image_tokens + "<fake_token_around_image>";
  return result;
}

PreparedImage PrepareVisionImage(const RgbImage& image, ImageBackend backend) {
  Validate(image);
  const auto [rows, columns] = VisionGrid(image);
  PreparedImage result;
  result.kind = VisionKind::kVision;
  result.backend = backend;
  result.original_width = image.width;
  result.original_height = image.height;
  result.grid_rows = rows;
  result.grid_columns = columns;
  result.tile_side = 384;
  result.pixels.reserve((1 + rows * columns) * 3 * 384 * 384);
  constexpr std::array<float, 3> mean{.5F, .5F, .5F}, stddev{.5F, .5F, .5F};
  const auto thumbnail = ResizeRgbBicubic(image, 384, 384, backend);
  AppendTile(result, thumbnail, 384, 0, 0, mean, stddev);
  const std::size_t target_height = rows * 384, target_width = columns * 384;
  const double scale_w = static_cast<double>(target_width) / image.width;
  const double scale_h = static_cast<double>(target_height) / image.height;
  const auto resized_width =
      scale_w < scale_h
          ? target_width
          : std::min(target_width, static_cast<std::size_t>(
                                       std::ceil(image.width * scale_h)));
  const auto resized_height =
      scale_w < scale_h
          ? std::min(target_height, static_cast<std::size_t>(
                                        std::ceil(image.height * scale_w)))
          : target_height;
  const auto resized =
      ResizeRgbBicubic(image, resized_width, resized_height, backend);
  std::vector<std::uint8_t> padded(target_width * target_height * 3, 0);
  const auto top = (target_height - resized_height) / 2;
  const auto left = (target_width - resized_width) / 2;
  for (std::size_t y = 0; y < resized_height; ++y)
    std::copy_n(resized.begin() + y * resized_width * 3, resized_width * 3,
                padded.begin() + ((top + y) * target_width + left) * 3);
  for (std::size_t row = 0; row < rows; ++row)
    for (std::size_t column = 0; column < columns; ++column)
      AppendTile(result, padded, target_width, row * 384, column * 384, mean,
                 stddev);
  for (std::size_t i = 0; i < result.ImageTokenCount(); ++i)
    result.prompt_expansion += "<image>";
  return result;
}

VisionPacking GetVisionPacking(const PreparedImage& image) {
  if (image.kind != VisionKind::kVision || !image.original_width ||
      !image.original_height)
    throw std::invalid_argument("invalid Vision image packing");
  VisionPacking result;
  result.height = result.unpadded_height = image.grid_rows * 12;
  result.width = result.unpadded_width = image.grid_columns * 12;
  // Match int(round(x, 7)), including removing equal padding from both sides.
  const auto rounded_size = [](double size) {
    return static_cast<std::size_t>(std::nearbyint(size * 1e7) / 1e7);
  };
  if (static_cast<double>(image.original_width) / image.original_height >
      static_cast<double>(result.width) / result.height) {
    const auto height = rounded_size(
        image.original_height *
        (static_cast<double>(result.width) / image.original_width));
    result.crop_top = (result.height - height) / 2;
    result.unpadded_height = result.height - 2 * result.crop_top;
  } else {
    const auto width = rounded_size(
        image.original_width *
        (static_cast<double>(result.height) / image.original_height));
    result.crop_left = (result.width - width) / 2;
    result.unpadded_width = result.width - 2 * result.crop_left;
  }
  return result;
}

std::size_t PreparedImage::ImageTokenCount() const {
  if (kind == VisionKind::kDocling)
    return tile_count * 256;
  const auto packing = GetVisionPacking(*this);
  return 144 + packing.unpadded_height * (packing.unpadded_width + 1);
}

}  // namespace granite
