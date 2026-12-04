#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "granite/mtp.hpp"
#include "granite/native_ops.hpp"
#include "granite/text.hpp"

namespace {
using granite::native::DeviceBuffer;
struct Mapping {
  void* data = MAP_FAILED;
  std::size_t size = 0;
  explicit Mapping(const std::filesystem::path& path) {
    const int fd = open(path.c_str(), O_RDONLY);
    if (fd < 0)
      throw std::runtime_error("open weights failed");
    struct stat status{};
    if (fstat(fd, &status) != 0) {
      close(fd);
      throw std::runtime_error("stat weights failed");
    }
    size = static_cast<std::size_t>(status.st_size);
    data = mmap(nullptr, size, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    if (data == MAP_FAILED)
      throw std::runtime_error("map weights failed");
  }
  ~Mapping() {
    if (data != MAP_FAILED)
      munmap(data, size);
  }
};
void Save(const std::filesystem::path& path, const void* data,
          std::size_t bytes) {
  std::vector<std::byte> host(bytes);
  granite::native::Check(
      hipMemcpy(host.data(), data, bytes, hipMemcpyDeviceToHost),
      "download text probe");
  std::ofstream file(path, std::ios::binary);
  file.write(reinterpret_cast<const char*>(host.data()),
             static_cast<std::streamsize>(bytes));
}
std::vector<std::uint32_t> Tokens(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  const auto bytes = static_cast<std::size_t>(input.tellg());
  std::vector<std::uint32_t> result(bytes / 4);
  input.seekg(0);
  input.read(reinterpret_cast<char*>(result.data()),
             static_cast<std::streamsize>(bytes));
  return result;
}
struct Cache {
  std::vector<DeviceBuffer> keys, values;
  std::vector<granite::LayerKv> views;
  std::size_t capacity;
  Cache(std::size_t layers, std::size_t positions, std::size_t width)
      : capacity(positions) {
    keys.reserve(layers);
    values.reserve(layers);
    views.reserve(layers);
    for (std::size_t k = 0; k < layers; ++k) {
      keys.emplace_back(positions * width * 2);
      values.emplace_back(positions * width * 2);
      views.push_back({keys.back().data(), values.back().data()});
    }
  }
  granite::KvView view() const { return {views, capacity}; }
};
std::uint32_t Select(const float* logits, DeviceBuffer& selected,
                     hipStream_t stream = nullptr) {
  granite::native::Argmax(logits, static_cast<std::uint32_t*>(selected.data()),
                          1, 133800, stream);
  std::uint32_t result;
  granite::native::Check(
      hipMemcpy(&result, selected.data(), 4, hipMemcpyDeviceToHost),
      "read text argmax");
  if (result == UINT32_MAX)
    throw std::runtime_error("text logits are nonfinite");
  return result;
}
void Print(const char* label, std::span<const std::uint32_t> tokens) {
  std::cout << label << " [";
  for (std::size_t k = 0; k < tokens.size(); ++k)
    std::cout << (k ? "," : "") << tokens[k];
  std::cout << "]\n";
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 4)
      throw std::runtime_error(
          "usage: text_probe FIXTURE_DIRECTORY MODEL_DIRECTORY LAYERS");
    const std::filesystem::path root(argv[1]);
    Mapping mapping(std::filesystem::path(argv[2]) / "model.safetensors");
    std::map<std::string, granite::TensorView, std::less<>> tensors;
    std::ifstream index(root / "tensors.txt");
    for (std::string line; std::getline(index, line);) {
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
    const granite::TensorLookup lookup = [&](std::string_view name) {
      const auto found = tensors.find(name);
      if (found == tensors.end())
        throw std::runtime_error("missing tensor " + std::string(name));
      return found->second;
    };
    granite::TextConfig config;
    config.layers = std::stoul(argv[3]);
    granite::TextDecoder decoder(lookup, config);
    const auto ids = Tokens(root / "tokens.bin");
    DeviceBuffer tokens(ids.size() * 4), selected(4);
    tokens.Upload(std::as_bytes(std::span(ids)));
    Cache cache(config.layers, ids.size() + 64,
                config.key_heads * config.head_dim);
    auto output = decoder.Forward(
        decoder.Embed(static_cast<const std::uint32_t*>(tokens.data()),
                      ids.size(), false, nullptr),
        ids.size(), 0, cache.view(), {}, true, nullptr, {},
        [&](std::string_view stage, const void* values, std::size_t rows,
            std::size_t width) {
          if (config.layers == 24 &&
              (stage.find('.', 11) == std::string_view::npos ||
               stage.starts_with("text.block.2.") ||
               stage.starts_with("text.block.13.")))
            Save(root / ("actual-" + std::string(stage) + ".bin"), values,
                 rows * width * 2);
        });
    const std::string suffix = std::to_string(config.layers) + ".bin";
    Save(root / ("actual-unnormalized-" + suffix), output.unnormalized_hidden,
         ids.size() * config.hidden * 2);
    Save(root / ("actual-normalized-" + suffix), output.normalized_hidden,
         ids.size() * config.hidden * 2);
    Save(root / ("actual-logits-" + suffix), output.logits,
         ids.size() * config.vocabulary * 4);
    std::cout << "forward layers=" << config.layers
              << " resident=" << decoder.ResidentBytes()
              << " scratch=" << decoder.ScratchBytes() << std::endl;
    if (decoder.ScratchBytes() >
        decoder.ScratchBytesForRows(ids.size(), cache.capacity, ids.size()))
      throw std::runtime_error(
          "text retained scratch exceeds cold admission bound");
    if (config.layers != 24)
      return 0;
    std::uint32_t next =
        Select(output.logits + (ids.size() - 1) * config.vocabulary, selected);
    std::vector<std::uint32_t> ar;
    for (std::size_t i = 0; i < 16; ++i) {
      ar.push_back(next);
      if (next == 100257)
        break;
      tokens.Upload(std::as_bytes(std::span(&next, 1)));
      output = decoder.Forward(
          decoder.Embed(static_cast<const std::uint32_t*>(tokens.data()), 1,
                        false, nullptr),
          1, ids.size() + i, cache.view(), {}, false, nullptr);
      next = Select(output.logits, selected);
    }
    Print("native_ar", ar);
    tokens.Upload(std::as_bytes(std::span(ids)));
    output = decoder.Forward(
        decoder.Embed(static_cast<const std::uint32_t*>(tokens.data()),
                      ids.size(), false, nullptr),
        ids.size(), 0, cache.view(), {}, false, nullptr);
    next = Select(output.logits, selected);
    granite::MtpDecoder mtp(lookup, decoder);
    Cache head_cache(mtp.heads(), ids.size() + 64,
                     config.key_heads * config.head_dim);
    DeviceBuffer pending(mtp.heads() * config.hidden * 2);
    granite::MtpState sequence(head_cache.view(), pending.data(), mtp.heads());
    std::vector<std::uint32_t> committed(ids.begin() + 1, ids.end());
    committed.push_back(next);
    tokens.Upload(std::as_bytes(std::span(committed)));
    auto draft = mtp.Commit(static_cast<const std::uint32_t*>(tokens.data()),
                            output.normalized_hidden, committed.size(),
                            sequence, nullptr);
    std::vector<std::uint32_t> speculative{next};
    std::size_t position = ids.size(), total_drafted = 0, total_accepted = 0;
    while (speculative.size() < 16 && speculative.back() != 100257) {
      std::vector<std::uint32_t> candidates(draft.depth);
      granite::native::Check(
          hipMemcpy(candidates.data(), draft.tokens, candidates.size() * 4,
                    hipMemcpyDeviceToHost),
          "read MTP drafts");
      committed = {speculative.back()};
      committed.insert(committed.end(), candidates.begin(), candidates.end());
      tokens.Upload(std::as_bytes(std::span(committed)));
      output = decoder.Forward(
          decoder.Embed(static_cast<const std::uint32_t*>(tokens.data()),
                        committed.size(), false, nullptr),
          committed.size(), position, cache.view(), {}, true, nullptr);
      std::size_t accepted = 0;
      for (; accepted < candidates.size(); ++accepted) {
        next = Select(output.logits + accepted * config.vocabulary, selected);
        if (next != candidates[accepted])
          break;
      }
      if (accepted == candidates.size())
        next = Select(output.logits + accepted * config.vocabulary, selected);
      total_drafted += candidates.size();
      total_accepted += accepted;
      committed.assign(candidates.begin(), candidates.begin() + accepted);
      committed.push_back(next);
      for (auto token : committed) {
        if (speculative.size() >= 16)
          break;
        speculative.push_back(token);
        if (token == 100257)
          break;
      }
      position += committed.size();
      tokens.Upload(std::as_bytes(std::span(committed)));
      draft = mtp.Commit(static_cast<const std::uint32_t*>(tokens.data()),
                         output.normalized_hidden, committed.size(), sequence,
                         nullptr);
    }
    Print("native_mtp", speculative);
    std::cout << "drafted=" << total_drafted << " accepted=" << total_accepted
              << std::endl;
    if (ar != speculative)
      throw std::runtime_error("MTP greedy stream diverges from native AR");
    // Prefill ran once with the inferable causal kernel; verification alone
    // needed an explicit mask, at at most three drafts plus the first token.
    if (decoder.ScratchBytes() > decoder.ScratchBytesForRows(ids.size(),
                                                             cache.capacity,
                                                             ids.size(), 4) ||
        mtp.ScratchBytes() >
            mtp.ScratchBytesForRows(ids.size(), head_cache.capacity))
      throw std::runtime_error(
          "text/MTP retained scratch exceeds cold admission bound");
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << std::endl;
    return 1;
  }
}
