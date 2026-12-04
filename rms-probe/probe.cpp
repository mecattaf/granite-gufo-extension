#include <bit>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

#include "granite/native_ops.hpp"

using granite::native::Check;
using granite::native::DeviceBuffer;
using Bf16 = std::uint16_t;

static std::vector<Bf16> Download(const DeviceBuffer& device) {
  std::vector<Bf16> values(device.size() / sizeof(Bf16));
  Check(hipMemcpy(values.data(), device.data(), device.size(),
                  hipMemcpyDeviceToHost), "download comparison");
  return values;
}

static void One(std::size_t rows, std::size_t width, bool canonical) {
  std::vector<Bf16> left(rows * width), right(left.size()), weight(width);
  std::uint32_t random = 0x68b4c71U;
  const auto next = [&]() {
    random ^= random << 13;
    random ^= random >> 17;
    random ^= random << 5;
    return random;
  };
  for (std::size_t i = 0; i < left.size(); ++i) {
    // Signed BF16 values span a broad, finite range; exactly the same bytes
    // reach both independently submitted operation sequences.
    const auto a = next(), b = next();
    left[i] = Bf16((a & 0x807fU) | ((110 + (a % 30)) << 7));
    right[i] = Bf16((b & 0x807fU) | ((110 + (b % 30)) << 7));
  }
  for (auto& value : weight)
    value = Bf16(0x3f00U | (next() & 0x7fU));
  DeviceBuffer l, r, w;
  l.Upload(std::as_bytes(std::span(left)));
  r.Upload(std::as_bytes(std::span(right)));
  w.Upload(std::as_bytes(std::span(weight)));
  DeviceBuffer control(left.size() * sizeof(Bf16));
  DeviceBuffer fused(control.size()), normal_control(control.size());
  DeviceBuffer normal_fused(control.size());
  const auto ordinary = [&]() {
    granite::native::Add(l.data(), r.data(), control.data(), left.size(),
                         .22F, nullptr);
    granite::native::RmsNorm(control.data(), w.data(), normal_control.data(),
                             rows, width, 1e-5F, nullptr, canonical);
  };
  const auto joined = [&]() {
    granite::native::AddRmsNorm(l.data(), r.data(), fused.data(), w.data(),
                                normal_fused.data(), rows, width, .22F,
                                1e-5F, nullptr, canonical);
  };
  ordinary();
  joined();
  Check(hipDeviceSynchronize(), "complete initial primitive comparison");
  if (Download(control) != Download(fused) ||
      Download(normal_control) != Download(normal_fused))
    throw std::runtime_error("residual or normalized output differs");

  // The actual decoder updates the residual in place. Check that aliasing
  // contract independently of the out-of-place case above.
  DeviceBuffer inplace_control, inplace_fused;
  inplace_control.Upload(std::as_bytes(std::span(left)));
  inplace_fused.Upload(std::as_bytes(std::span(left)));
  granite::native::Add(inplace_control.data(), r.data(), inplace_control.data(),
                       left.size(), .22F, nullptr);
  granite::native::RmsNorm(inplace_control.data(), w.data(), normal_control.data(),
                           rows, width, 1e-5F, nullptr, canonical);
  granite::native::AddRmsNorm(inplace_fused.data(), r.data(), inplace_fused.data(),
                              w.data(), normal_fused.data(), rows, width,
                              .22F, 1e-5F, nullptr, canonical);
  Check(hipDeviceSynchronize(), "complete in-place comparison");
  if (Download(inplace_control) != Download(inplace_fused) ||
      Download(normal_control) != Download(normal_fused))
    throw std::runtime_error("in-place residual or normalized output differs");

  for (unsigned repeat = 0; repeat < 32; ++repeat) {
    ordinary();
    joined();
  }
  Check(hipDeviceSynchronize(), "complete warmup");
  const unsigned repetitions = rows < 32 ? 1000 : 100;
  const auto time = [&](const auto& operation) {
    const auto start = std::chrono::steady_clock::now();
    for (unsigned repeat = 0; repeat < repetitions; ++repeat)
      operation();
    Check(hipDeviceSynchronize(), "complete timed operations");
    return std::chrono::duration<double, std::micro>(
               std::chrono::steady_clock::now() - start).count() / repetitions;
  };
  std::cout << "{\"rows\":" << rows << ",\"width\":" << width
            << ",\"canonical\":" << (canonical ? "true" : "false")
            << ",\"byte_equal\":true,\"timing_scope\":\"host launches plus completion; primitive only\""
            << ",\"control_us\":[";
  std::vector<double> controls, fused_times;
  for (unsigned sample = 0; sample < 3; ++sample) {
    if (sample % 2 == 0) {
      controls.push_back(time(ordinary));
      fused_times.push_back(time(joined));
    } else {
      fused_times.push_back(time(joined));
      controls.push_back(time(ordinary));
    }
  }
  for (std::size_t i = 0; i < controls.size(); ++i)
    std::cout << (i ? "," : "") << controls[i];
  std::cout << "],\"fused_us\":[";
  for (std::size_t i = 0; i < fused_times.size(); ++i)
    std::cout << (i ? "," : "") << fused_times[i];
  std::cout << "]}" << std::endl;
}

int main() {
  try {
    for (auto width : {2048U, 2560U})
      for (auto rows : {1U, 2U, 3U, 4U, 17U, 1819U})
        for (auto canonical : {false, true})
          One(rows, width, canonical);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
