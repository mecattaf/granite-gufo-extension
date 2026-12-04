// Measure Gufo's public image decoder without model inference.
// PNG RGB8 was checked byte-for-byte against Pillow for the qualification
// pages. Arbitrary JPEG pixel parity is not promised by Gufo's codec and
// requires its own reference check.
#include <cerrno>
#include <cstdio>
#include <cstring>
#include <gufo/ext/families/qwen/vision/prompt.hpp>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>

namespace {
struct CloseFile {
  void operator()(std::FILE* file) const noexcept { (void)std::fclose(file); }
};
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 3)
      throw std::invalid_argument("usage: decode_probe IMAGE NEW_RGB8_OUTPUT");
    const auto encoded = gufo::core::ReadImageFile(argv[1]);
    const auto image = gufo::core::DecodeImage(encoded);
    // C11 exclusive creation fails for any existing output, including an
    // input path or symlink. The probe never truncates an existing file.
    std::unique_ptr<std::FILE, CloseFile> output(std::fopen(argv[2], "wbx"));
    if (!output)
      throw std::runtime_error(std::string("create new RGB output: ") +
                               std::strerror(errno));
    if (std::fwrite(image.pixels.data(), 1, image.pixels.size(),
                    output.get()) != image.pixels.size())
      throw std::runtime_error("cannot write complete decoded RGB output");
    if (std::fclose(output.release()) != 0)
      throw std::runtime_error("cannot close decoded RGB output");
    std::cout << "{\"width\":" << image.width << ",\"height\":" << image.height
              << ",\"rgb_bytes\":" << image.pixels.size() << "}\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
