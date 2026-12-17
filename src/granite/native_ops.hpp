#pragma once

#include <hip/hip_runtime.h>

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>

namespace granite::native {

// Device storage is move-only. Resize requires all preceding users to have
// completed; callers size their buffers before enqueueing work.
class DeviceBuffer {
public:
  DeviceBuffer() = default;
  explicit DeviceBuffer(std::size_t bytes);
  ~DeviceBuffer();
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& other) noexcept;
  DeviceBuffer& operator=(DeviceBuffer&& other) noexcept;
  void Resize(std::size_t bytes);
  void Upload(std::span<const std::byte> bytes);
  void* data() noexcept { return data_; }
  const void* data() const noexcept { return data_; }
  std::size_t size() const noexcept { return bytes_; }

private:
  void* data_ = nullptr;
  std::size_t bytes_ = 0;
};

void Check(hipError_t result, const char* operation);

// All matrix operands are contiguous token-major BF16 unless stated otherwise.
// Each operation preserves the BF16 rounding boundaries of its Torch formula.
void FloatToBf16(const float* input, void* output, std::size_t count,
                 hipStream_t stream);
void Bf16ToFloat(const void* input, float* output, std::size_t count,
                 hipStream_t stream);
void Scale(const void* input, void* output, std::size_t count, float scale,
           hipStream_t stream);
// right*scale is rounded to BF16 before the separately rounded addition.
void Add(const void* left, const void* right, void* output, std::size_t count,
         float right_scale, hipStream_t stream);
void Bias(void* values, const void* bias, std::size_t rows, std::size_t width,
          hipStream_t stream);
void LayerNorm(const void* input, const void* weight, const void* bias,
               void* output, std::size_t rows, std::size_t width, float epsilon,
               hipStream_t stream);
// Granite rounds normalized values before multiplying the BF16 norm weight.
// canonical_single_query reproduces row=1 mean geometry independently for
// every row, as required by grouped target verification and AR batches.
void RmsNorm(const void* input, const void* weight, void* output,
             std::size_t rows, std::size_t width, float epsilon,
             hipStream_t stream, bool canonical_single_query = false);
// A single launch for separately rounded residual addition and RMS. The
// residual remains observable in its original BF16 representation. Both paths
// use the one canonical RMS reducer and dispatch geometry.
void AddRmsNorm(const void* left, const void* right, void* residual,
                const void* weight, void* normalized, std::size_t rows,
                std::size_t width, float scale, float epsilon,
                hipStream_t stream, bool canonical_single_query = false);
void Gelu(const void* input, void* output, std::size_t count,
          bool tanh_approximation, hipStream_t stream);
void SwiGlu(const void* gate, const void* up, void* output, std::size_t count,
            hipStream_t stream);
void Embedding(const void* table, const std::uint32_t* tokens, void* output,
               std::size_t rows, std::size_t width, float scale,
               hipStream_t stream);
// Ordinary split-half RoPE. The individual products and sum round to BF16.
DeviceBuffer RopeFrequencies(std::size_t head_dim, float theta);
void Rope(void* query, void* key, std::size_t rows, std::size_t query_heads,
          std::size_t key_heads, std::size_t head_dim,
          std::size_t start_position, const float* inverse_frequencies,
          hipStream_t stream);
// Independent decode rows have separate KV storage and absolute positions.
// Pass the entire descriptor by value so no asynchronous host copy is needed.
inline constexpr std::size_t kMaxDecodeRows = 8;
struct DecodeCacheBatch {
  struct Lane {
    void* keys;
    void* values;
    std::size_t position;
  };
  Lane lanes[kMaxDecodeRows];
};
void RotateAndAppendBatch(void* query, const void* key, const void* value,
                          std::size_t rows, std::size_t query_heads,
                          std::size_t key_heads, std::size_t dimension,
                          const float* frequencies,
                          const DecodeCacheBatch& cache, hipStream_t stream);
void WriteKv(const void* keys, const void* values, void* cache_keys,
             void* cache_values, std::size_t rows, std::size_t width,
             std::size_t start_position, hipStream_t stream);
void Argmax(const float* logits, std::uint32_t* tokens, std::size_t rows,
            std::size_t vocabulary, hipStream_t stream);

// One handle is shared by sequential operations on one stream. It must not be
// used concurrently. Scratch includes the handle's actual device reservation.
class Blas {
public:
  Blas();
  ~Blas();
  Blas(const Blas&) = delete;
  Blas& operator=(const Blas&) = delete;
  void Linear(const void* input, const void* weight, void* output,
              std::size_t rows, std::size_t output_width,
              std::size_t input_width, hipStream_t stream);
  // Bias is added in FP32 before the only output BF16 round (Torch addmm).
  void LinearBias(const void* input, const void* weight, const void* bias,
                  void* output, std::size_t rows, std::size_t output_width,
                  std::size_t input_width, hipStream_t stream);
  // Q:[queries,QH,D], K/V:[keys,KVH,D], output:[queries,QH,D]. A causal
  // query i sees keys <= start_position+i. Noncausal ignores start_position.
  // Uses the pinned native AOTriton attention contract also used by the
  // teacher's default SDPA backend, without loading Torch or Python.
  void Attention(const void* query, const void* key, const void* value,
                 void* output, std::size_t queries, std::size_t keys,
                 std::size_t query_heads, std::size_t key_heads,
                 std::size_t head_dim, float scale, bool causal,
                 std::size_t start_position, hipStream_t stream,
                 bool transformer_causal_fastpath = false,
                 bool target_verification = false);
  std::size_t ScratchBytes() const noexcept;
  // Pure cold bound for all retained device buffers, including a causal mask
  // and the independent persistent causal counter. No device work is issued.
  static std::size_t ScratchBytesForAttention(std::size_t max_queries,
                                              std::size_t max_keys);
  static constexpr std::size_t kWorkspaceBytes = 80ULL << 20;

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace granite::native
