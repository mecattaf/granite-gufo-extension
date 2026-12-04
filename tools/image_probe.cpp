#include <fstream>
#include <iostream>
#include <iterator>
#include <stdexcept>
#include <string>
#include <vector>

#include "granite/image.hpp"

int main(int argc, char** argv) {
  try {
    if (argc != 6 && argc != 7)
      throw std::invalid_argument(
          "usage: image-probe docling|vision WIDTH HEIGHT RGB8_FILE "
          "OUTPUT_PREFIX [torchvision|pil]");
    const auto width = std::stoull(argv[2]), height = std::stoull(argv[3]);
    std::ifstream input(argv[4], std::ios::binary);
    if (!input)
      throw std::runtime_error("cannot open RGB8 input");
    const std::vector<std::uint8_t> pixels(
        std::istreambuf_iterator<char>(input), {});
    const granite::RgbImage rgb{width, height, pixels};
    const std::string mode(argv[1]);
    const auto backend = argc == 7 && std::string(argv[6]) == "pil"
                             ? granite::ImageBackend::kPil
                             : granite::ImageBackend::kTorchvision;
    const auto image =
        mode == "docling"  ? granite::PrepareDoclingImage(rgb, backend)
        : mode == "vision" ? granite::PrepareVisionImage(rgb, backend)
                           : throw std::invalid_argument("unknown image model");
    const std::string prefix(argv[5]);
    std::ofstream output(prefix + ".pixels.f32", std::ios::binary);
    output.write(reinterpret_cast<const char*>(image.pixels.data()),
                 image.pixels.size() * sizeof(float));
    std::ofstream prompt(prefix + ".prompt.txt", std::ios::binary);
    prompt.write(image.prompt_expansion.data(), image.prompt_expansion.size());
    std::ofstream metadata(prefix + ".json");
    metadata << "{\"rows\":" << image.grid_rows
             << ",\"columns\":" << image.grid_columns
             << ",\"tiles\":" << image.tile_count
             << ",\"tile_side\":" << image.tile_side
             << ",\"image_tokens\":" << image.ImageTokenCount() << "}\n";
    if (!output || !prompt || !metadata)
      throw std::runtime_error("cannot write image probe output");
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
