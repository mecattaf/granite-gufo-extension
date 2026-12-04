// Independent native vision oracle: the production loader uses Gufo's checked
// safetensors parser; this test consumes a reference-exported tensor inventory.
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <iterator>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "granite/image.hpp"
#include "granite/native_ops.hpp"
#include "granite/vision.hpp"

namespace {
struct Mapping {
  int fd{-1};
  std::size_t size{};
  const std::byte* data{};
  explicit Mapping(const std::string& path) {
    fd = open(path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0)
      throw std::runtime_error("cannot open tensor file: " + path);
    struct stat status{};
    if (fstat(fd, &status) || status.st_size <= 0) {
      close(fd);
      throw std::runtime_error("cannot stat tensor file: " + path);
    }
    size = status.st_size;
    auto* address = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (address == MAP_FAILED) {
      close(fd);
      throw std::runtime_error("cannot map tensor file: " + path);
    }
    data = static_cast<const std::byte*>(address);
  }
  ~Mapping() {
    if (data)
      munmap(const_cast<std::byte*>(data), size);
    if (fd >= 0)
      close(fd);
  }
};
struct Tensor {
  std::string file;
  std::string dtype;
  std::size_t begin{}, bytes{};
  std::vector<std::uint64_t> shape;
};

std::vector<std::string> Split(const std::string& text, char delimiter) {
  std::vector<std::string> result;
  std::istringstream input(text);
  std::string item;
  while (std::getline(input, item, delimiter))
    result.push_back(item);
  return result;
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 8 && argc != 9)
      throw std::invalid_argument(
          "usage: vision-probe docling|vision TENSORS_TSV WIDTH HEIGHT RGB8 "
          "OUTPUT_DIR backend [--final-only]");
    const bool final_only = argc == 9 && std::string(argv[8]) == "--final-only";
    const std::string kind(argv[1]);
    if (kind != "docling" && kind != "vision")
      throw std::invalid_argument("unknown vision model");
    std::map<std::string, Tensor, std::less<>> tensors;
    std::map<std::string, std::unique_ptr<Mapping>, std::less<>> mappings;
    std::ifstream inventory(argv[2]);
    if (!inventory)
      throw std::runtime_error("cannot open tensor inventory");
    for (std::string line; std::getline(inventory, line);) {
      const auto parts = Split(line, '\t');
      if (parts.size() != 6)
        throw std::runtime_error("invalid tensor inventory row");
      Tensor tensor;
      tensor.dtype = parts[1];
      for (const auto& dimension : Split(parts[2], ','))
        tensor.shape.push_back(std::stoull(dimension));
      tensor.file = parts[3];
      tensor.begin = std::stoull(parts[4]);
      tensor.bytes = std::stoull(parts[5]);
      if (!tensors.emplace(parts[0], std::move(tensor)).second)
        throw std::runtime_error("duplicate tensor inventory key");
    }
    granite::TensorLookup lookup = [&](std::string_view name) {
      const auto& tensor = tensors.at(std::string(name));
      auto& mapping = mappings[tensor.file];
      if (!mapping)
        mapping = std::make_unique<Mapping>(tensor.file);
      if (tensor.begin > mapping->size ||
          tensor.bytes > mapping->size - tensor.begin)
        throw std::runtime_error("tensor extent out of file");
      if (tensor.dtype != "BF16")
        throw std::runtime_error(
            "vision probe only accepts actual BF16 weights");
      return granite::TensorView{
          gufo::safetensors::Dtype::kBF16, tensor.shape,
          std::span(mapping->data + tensor.begin, tensor.bytes)};
    };
    const auto width = std::stoull(argv[3]), height = std::stoull(argv[4]);
    std::ifstream image_file(argv[5], std::ios::binary);
    if (!image_file)
      throw std::runtime_error("cannot open RGB8 image");
    const std::vector<std::uint8_t> rgb(
        std::istreambuf_iterator<char>(image_file), {});
    const granite::RgbImage source{width, height, rgb};
    const auto backend = std::string(argv[7]) == "pil"
                             ? granite::ImageBackend::kPil
                             : granite::ImageBackend::kTorchvision;
    const auto image = kind == "docling"
                           ? granite::PrepareDoclingImage(source, backend)
                           : granite::PrepareVisionImage(source, backend);
    const std::filesystem::path output(argv[6]);
    std::filesystem::create_directories(output);
    std::ofstream stages(output / "stages.tsv");
    hipStream_t stream{};
    granite::native::Check(
        hipStreamCreateWithFlags(&stream, hipStreamNonBlocking),
        "create vision oracle stream");
    const auto start = std::chrono::steady_clock::now();
    granite::VisionEncoder encoder(
        lookup, kind == "docling" ? granite::VisionConfig::Docling()
                                  : granite::VisionConfig::Vision());
    const auto cold_scratch = encoder.ScratchBytes(image);
    const auto loaded = std::chrono::steady_clock::now();
    auto observer = [&](std::string_view label, const void* pointer,
                        std::size_t rows, std::size_t width,
                        hipStream_t stream) {
      if (final_only && label.starts_with("vision."))
        return;
      if (label.starts_with("vision.block.") &&
          !label.starts_with("vision.block.0.") && label != "vision.block.0" &&
          label != "vision.block.8" && label != "vision.block.14" &&
          label != "vision.block.16" && label != "vision.block.20" &&
          label != "vision.block.24" && label != "vision.block.26")
        return;
      std::vector<std::uint16_t> values(rows * width);
      granite::native::Check(
          hipMemcpyAsync(values.data(), pointer, values.size() * 2,
                         hipMemcpyDeviceToHost, stream),
          "copy vision oracle stage");
      granite::native::Check(hipStreamSynchronize(stream),
                             "finish vision oracle stage");
      const auto filename = std::string(label) + ".bf16";
      std::ofstream file(output / filename, std::ios::binary);
      file.write(reinterpret_cast<const char*>(values.data()),
                 values.size() * 2);
      if (!file)
        throw std::runtime_error("cannot write vision oracle stage");
      stages << label << '\t' << rows << '\t' << width << '\t' << filename
             << '\n';
    };
    const auto embeddings = encoder.Encode(image, stream, observer);
    const auto finished = std::chrono::steady_clock::now();
    granite::native::Check(hipStreamDestroy(stream),
                           "destroy vision oracle stream");
    std::ofstream metadata(output / "native.json");
    metadata << "{\"model\":\"" << kind << "\",\"tiles\":" << image.tile_count
             << ",\"image_tokens\":" << embeddings->rows
             << ",\"width\":" << embeddings->width
             << ",\"weight_bytes\":" << encoder.ResidentBytes()
             << ",\"scratch_bytes\":" << encoder.ScratchBytes(image)
             << ",\"cold_scratch_bound_bytes\":" << cold_scratch
             << ",\"patch_workspace_bytes\":" << encoder.PatchWorkspaceBytes()
             << ",\"embedding_bytes\":" << embeddings->ResidentBytes()
             << ",\"load_seconds\":"
             << std::chrono::duration<double>(loaded - start).count()
             << ",\"encode_with_oracle_seconds\":"
             << std::chrono::duration<double>(finished - loaded).count()
             << "}\n";
    std::cout << "native vision completed: " << image.tile_count << " tiles, "
              << embeddings->rows << " image tokens\n";
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
