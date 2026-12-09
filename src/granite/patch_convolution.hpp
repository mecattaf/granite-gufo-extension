#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <memory>

namespace granite {

// The pinned teacher's native MIOpen Conv2d contract. Vision's 384-pixel
// checkpoint needs this reduction order; Docling's independently qualified
// im2col path stays unchanged. MIOpen is built without user databases, so
// each instance runs Find once per tile count and keeps that selection.
class PatchConvolution {
public:
  PatchConvolution();
  ~PatchConvolution();
  PatchConvolution(const PatchConvolution&) = delete;
  PatchConvolution& operator=(const PatchConvolution&) = delete;
  // BF16 contiguous NCHW input/output; weight is [1152,3,16,16]. Bias is a
  // separate BF16 operation, matching the teacher's convolution dispatch.
  void Forward(const void* input, const void* weight, void* output,
               std::size_t batch, std::size_t side, hipStream_t stream);
  [[nodiscard]] std::size_t WorkspaceBytes() const noexcept;
  // Query-only bound for admission before a cold invocation allocates buffers.
  [[nodiscard]] std::size_t RequiredWorkspace(std::size_t batch,
                                              std::size_t side) const;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace granite
