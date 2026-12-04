#include <algorithm>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "granite/native_ops.hpp"

namespace {
using granite::native::DeviceBuffer;
std::vector<std::byte> Read(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary | std::ios::ate);
  if (!input)
    throw std::runtime_error("cannot read " + path.string());
  std::vector<std::byte> bytes(static_cast<std::size_t>(input.tellg()));
  input.seekg(0);
  input.read(reinterpret_cast<char*>(bytes.data()),
             static_cast<std::streamsize>(bytes.size()));
  return bytes;
}
DeviceBuffer Load(const std::filesystem::path& directory, const char* name) {
  DeviceBuffer result;
  result.Upload(Read(directory / name));
  return result;
}
void Save(const std::filesystem::path& path, const void* device,
          std::size_t bytes) {
  std::vector<std::byte> host(bytes);
  granite::native::Check(
      hipMemcpy(host.data(), device, bytes, hipMemcpyDeviceToHost),
      "download probe output");
  std::ofstream output(path, std::ios::binary);
  output.write(reinterpret_cast<const char*>(host.data()),
               static_cast<std::streamsize>(bytes));
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2)
      throw std::runtime_error("usage: native_ops_probe FIXTURE_DIRECTORY");
    const std::filesystem::path root(argv[1]);
    std::ifstream cases(root / "cases.txt");
    if (!cases)
      throw std::runtime_error("missing cases.txt");
    granite::native::Blas blas;
    std::size_t max_queries = 0, max_keys = 0;
    for (std::string line; std::getline(cases, line);) {
      if (line.empty())
        continue;
      std::istringstream specification(line);
      std::string name, operation;
      specification >> name >> operation;
      const auto directory = root / name;
      auto input = Load(directory, "input.bin");
      DeviceBuffer output;
      std::size_t output_bytes = 0;
      if (operation == "linear" || operation == "linear_bias") {
        std::size_t rows, out, in;
        specification >> rows >> out >> in;
        auto weight = Load(directory, "weight.bin");
        output.Resize(output_bytes = rows * out * 2);
        if (operation == "linear_bias") {
          auto bias = Load(directory, "bias.bin");
          blas.LinearBias(input.data(), weight.data(), bias.data(),
                          output.data(), rows, out, in, nullptr);
          granite::native::Check(hipDeviceSynchronize(),
                                 "complete biased projection");
        } else {
          blas.Linear(input.data(), weight.data(), output.data(), rows, out, in,
                      nullptr);
          granite::native::Check(hipDeviceSynchronize(), "complete projection");
        }
      } else if (operation == "rms" || operation == "rms_single" ||
                 operation == "norm") {
        std::size_t rows, width;
        float epsilon;
        specification >> rows >> width >> epsilon;
        auto weight = Load(directory, "weight.bin");
        output.Resize(output_bytes = rows * width * 2);
        if (operation == "norm") {
          auto bias = Load(directory, "bias.bin");
          granite::native::LayerNorm(input.data(), weight.data(), bias.data(),
                                     output.data(), rows, width, epsilon,
                                     nullptr);
          granite::native::Check(hipDeviceSynchronize(), "complete LayerNorm");
        } else {
          granite::native::RmsNorm(input.data(), weight.data(), output.data(),
                                   rows, width, epsilon, nullptr,
                                   operation == "rms_single");
          granite::native::Check(hipDeviceSynchronize(), "complete RMSNorm");
        }
      } else if (operation == "gelu") {
        std::size_t count;
        bool approximate;
        specification >> count >> approximate;
        output.Resize(output_bytes = count * 2);
        granite::native::Gelu(input.data(), output.data(), count, approximate,
                              nullptr);
      } else if (operation == "swiglu") {
        std::size_t count;
        specification >> count;
        auto up = Load(directory, "up.bin");
        output.Resize(output_bytes = count * 2);
        granite::native::SwiGlu(input.data(), up.data(), output.data(), count,
                                nullptr);
        granite::native::Check(hipDeviceSynchronize(), "complete SwiGLU");
      } else if (operation == "attention") {
        std::size_t queries, keys, heads, key_heads, dimension, start;
        float scale;
        bool causal;
        specification >> queries >> keys >> heads >> key_heads >> dimension >>
            scale >> causal >> start;
        max_queries = std::max(max_queries, queries);
        max_keys = std::max(max_keys, keys);
        auto key = Load(directory, "key.bin");
        auto value = Load(directory, "value.bin");
        output.Resize(output_bytes = queries * heads * dimension * 2);
        blas.Attention(input.data(), key.data(), value.data(), output.data(),
                       queries, keys, heads, key_heads, dimension, scale,
                       causal, start, nullptr);
        granite::native::Check(hipDeviceSynchronize(), "complete attention");
      } else if (operation == "rope") {
        std::size_t rows, heads, key_heads, dimension, start;
        float theta;
        specification >> rows >> heads >> key_heads >> dimension >> start >>
            theta;
        auto key = Load(directory, "key.bin");
        auto frequencies = granite::native::RopeFrequencies(dimension, theta);
        granite::native::Rope(
            input.data(), key.data(), rows, heads, key_heads, dimension, start,
            static_cast<const float*>(frequencies.data()), nullptr);
        granite::native::Check(hipDeviceSynchronize(), "complete RoPE");
        Save(directory / "actual.bin", input.data(),
             rows * heads * dimension * 2);
        Save(directory / "actual_key.bin", key.data(),
             rows * key_heads * dimension * 2);
        std::cout << name << " complete\n";
        continue;
      } else {
        throw std::runtime_error("unknown probe operation " + operation);
      }
      if (!specification)
        throw std::runtime_error("malformed case " + line);
      granite::native::Check(hipGetLastError(), "launch native operator probe");
      granite::native::Check(hipDeviceSynchronize(),
                             "complete native operator probe");
      Save(directory / "actual.bin", output.data(), output_bytes);
      std::cout << name << " complete\n";
    }
    std::cout << "scratch_bytes " << blas.ScratchBytes() << '\n';
    if (blas.ScratchBytes() >
        granite::native::Blas::ScratchBytesForAttention(max_queries, max_keys))
      throw std::runtime_error(
          "attention retained scratch exceeds cold admission bound");
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
