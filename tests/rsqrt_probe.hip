#include <hip/hip_runtime.h>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <vector>

__global__ void Candidates(const float* input, float* output, std::size_t n) {
  const auto i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < n) {
    const float x = input[i];
    output[i * 4] = rsqrtf(x);
    output[i * 4 + 1] = ::rsqrt(x);
    output[i * 4 + 2] = float(::rsqrt(double(x)));
    output[i * 4 + 3] = __builtin_amdgcn_rsqf(x);
  }
}
int main(int argc, char** argv) {
  if (argc != 2)
    return 2;
  const std::filesystem::path root(argv[1]);
  std::ifstream input(root / "stabilized.f32",
                      std::ios::binary | std::ios::ate);
  if (!input)
    return 2;
  std::vector<float> x(static_cast<std::size_t>(input.tellg()) / 4);
  input.seekg(0);
  input.read(reinterpret_cast<char*>(x.data()), x.size() * 4);
  float *device, *output;
  if (hipMalloc(&device, x.size() * 4) != hipSuccess ||
      hipMalloc(&output, x.size() * 16) != hipSuccess)
    return 3;
  if (hipMemcpy(device, x.data(), x.size() * 4, hipMemcpyHostToDevice) !=
      hipSuccess)
    return 5;
  Candidates<<<(x.size() + 255) / 256, 256>>>(device, output, x.size());
  std::vector<float> result(x.size() * 4);
  if (hipMemcpy(result.data(), output, result.size() * 4,
                hipMemcpyDeviceToHost) != hipSuccess)
    return 4;
  std::ofstream file(root / "inverse-candidates.f32", std::ios::binary);
  file.write(reinterpret_cast<const char*>(result.data()), result.size() * 4);
  if (hipFree(device) != hipSuccess || hipFree(output) != hipSuccess)
    return 6;
  return 0;
}
