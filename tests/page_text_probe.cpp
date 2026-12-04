#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>
#include <vector>

#include "granite/native_ops.hpp"
#include "granite/text.hpp"

namespace {
using granite::native::DeviceBuffer;
struct Mapping {
  void* data;
  std::size_t size;
  explicit Mapping(const std::filesystem::path& file) {
    int fd = open(file.c_str(), O_RDONLY);
    struct stat status{};
    if (fd < 0 || fstat(fd, &status))
      throw std::runtime_error("map checkpoint stat failed");
    size = status.st_size;
    data = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (data == MAP_FAILED)
      throw std::runtime_error("map checkpoint failed");
  }
  ~Mapping() { munmap(data, size); }
};
std::vector<std::byte> Read(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input)
    throw std::runtime_error("missing fixture " + path.string());
  std::vector<std::byte> bytes(static_cast<std::size_t>(input.tellg()));
  input.seekg(0);
  input.read(reinterpret_cast<char*>(bytes.data()), bytes.size());
  return bytes;
}
void Save(const std::filesystem::path& path, const void* values,
          std::size_t count) {
  std::vector<std::byte> bytes(count);
  granite::native::Check(
      hipMemcpy(bytes.data(), values, count, hipMemcpyDeviceToHost),
      "download page trace");
  std::ofstream output(path, std::ios::binary);
  output.write(reinterpret_cast<const char*>(bytes.data()), bytes.size());
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 5)
      throw std::runtime_error(
          "usage: page_text_probe TRACE_DIRECTORY MODEL_DIRECTORY DECODE_STEPS "
          "TRACE_LAYER");
    std::filesystem::path root(argv[1]);
    const auto steps = std::stoul(argv[3]);
    const int trace_layer = std::stoi(argv[4]);
    Mapping mapping(std::filesystem::path(argv[2]) / "model.safetensors");
    std::map<std::string, granite::TensorView, std::less<>> tensors;
    std::ifstream table(root / "tensors.txt");
    for (std::string line; std::getline(table, line);) {
      std::istringstream input(line);
      std::string name;
      std::size_t offset, bytes, dimensions;
      input >> name >> offset >> bytes >> dimensions;
      if (offset > mapping.size || bytes > mapping.size - offset)
        throw std::runtime_error("invalid tensor extent");
      std::vector<std::uint64_t> shape(dimensions);
      for (auto& dimension : shape)
        input >> dimension;
      tensors.emplace(
          name,
          granite::TensorView{
              gufo::safetensors::Dtype::kBF16, shape,
              std::span(static_cast<const std::byte*>(mapping.data) + offset,
                        bytes)});
    }
    granite::TextConfig config;
    config.output_head_key = "model.text_model.embed_tokens.weight";
    granite::TextDecoder decoder(
        [&](std::string_view name) { return tensors.at(std::string(name)); },
        config);
    const auto ids = Read(root / "tokens.bin");
    const auto forced = Read(root / "forced-tokens.bin");
    if (ids.empty() || ids.size() % 4 || forced.size() < steps * 4)
      throw std::runtime_error("invalid page tokens");
    const auto prompt = ids.size() / 4, capacity = prompt + steps + 4;
    const auto row_bytes = config.key_heads * config.head_dim * 2;
    std::vector<DeviceBuffer> keys, values;
    std::vector<granite::LayerKv> cache;
    keys.reserve(config.layers);
    values.reserve(config.layers);
    cache.reserve(config.layers);
    for (std::size_t i = 0; i < config.layers; ++i) {
      keys.emplace_back(capacity * row_bytes);
      values.emplace_back(capacity * row_bytes);
      cache.push_back({keys.back().data(), values.back().data()});
    }
    DeviceBuffer embeddings, tokens;
    embeddings.Upload(Read(root / "inputs-embeds.bin"));
    std::vector<DeviceBuffer> visual;
    std::vector<granite::LayerAddition> additions;
    visual.reserve(3);
    for (std::size_t i = 0; i < 3; ++i) {
      visual.emplace_back();
      visual.back().Upload(
          Read(root / ("addition-" + std::to_string(i) + ".bin")));
      additions.push_back(
          {i, granite::AdditionPosition::kAfterLayer, visual.back().data()});
    }
    DeviceBuffer selected(4);
    for (std::size_t step = 0; step <= steps; ++step) {
      const auto rows = step ? 1 : prompt;
      const auto start = step ? prompt + step - 1 : 0;
      const void* input = embeddings.data();
      if (step) {
        tokens.Upload(std::span(forced).subspan((step - 1) * 4, 4));
        input = decoder.Embed(static_cast<const std::uint32_t*>(tokens.data()),
                              1, false, nullptr);
      }
      const auto output = decoder.Forward(
          input, rows, start, {cache, capacity},
          step ? std::span<const granite::LayerAddition>{}
               : std::span<const granite::LayerAddition>(additions),
          false, nullptr, {},
          [&](std::string_view name, const void* data, std::size_t count,
              std::size_t width) {
            if (name.find('.', 11) == std::string_view::npos ||
                (trace_layer >= 0 &&
                 name.starts_with("text.block." + std::to_string(trace_layer) +
                                  ".")))
              Save(root / ("actual-step" + std::to_string(step) + "-" +
                           std::string(name) + ".bin"),
                   data, count * width * 2);
          });
      Save(root / ("actual-step" + std::to_string(step) + "-normalized.bin"),
           output.normalized_hidden, rows * config.hidden * 2);
      Save(root / ("actual-step" + std::to_string(step) + "-logits.bin"),
           output.logits, config.vocabulary * 4);
      for (std::size_t i = 0; i < config.layers; ++i) {
        Save(root / ("actual-step" + std::to_string(step) + "-key." +
                     std::to_string(i) + ".bin"),
             cache[i].key, (prompt + step) * row_bytes);
        Save(root / ("actual-step" + std::to_string(step) + "-value." +
                     std::to_string(i) + ".bin"),
             cache[i].value, (prompt + step) * row_bytes);
      }
      granite::native::Argmax(output.logits,
                              static_cast<std::uint32_t*>(selected.data()), 1,
                              config.vocabulary, nullptr);
      std::uint32_t token;
      granite::native::Check(
          hipMemcpy(&token, selected.data(), 4, hipMemcpyDeviceToHost),
          "read page prediction");
      std::cout << "captured " << step << " selected " << token << std::endl;
    }
    return 0;
  } catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
  }
}
