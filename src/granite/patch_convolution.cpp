#include "patch_convolution.hpp"

#include <miopen/miopen.h>

#include <limits>
#include <map>
#include <stdexcept>
#include <string>

#include "native_ops.hpp"

namespace granite {
namespace {

void CheckMiopen(miopenStatus_t status, const char* operation) {
  if (status != miopenStatusSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             miopenGetErrorString(status));
}
template<typename T, auto Destroy>
struct Object {
  T value{};
  ~Object() {
    if (value)
      (void)Destroy(value);
  }
};
int Int(std::size_t value) {
  if (value > static_cast<std::size_t>(std::numeric_limits<int>::max()))
    throw std::invalid_argument("MIOpen tensor dimension exceeds int range");
  return static_cast<int>(value);
}

}  // namespace

struct PatchConvolution::Impl {
  Object<miopenHandle_t, miopenDestroy> handle;
  Object<miopenTensorDescriptor_t, miopenDestroyTensorDescriptor> input, weight,
      output;
  Object<miopenConvolutionDescriptor_t, miopenDestroyConvolutionDescriptor>
      convolution;
  native::DeviceBuffer workspace;
  // MIOpen's Find result per tile count (side is always 384), kept for the
  // life of the handle, which also keeps each problem's invoker. Later
  // requests with a known tile count skip Find entirely.
  struct Selection {
    miopenConvFwdAlgorithm_t algorithm{};
    std::size_t memory{};
  };
  std::map<std::size_t, Selection> selections;
  miopenConvFwdAlgorithm_t algorithm{};
  std::size_t batch{}, side{};

  Impl() {
    CheckMiopen(miopenCreate(&handle.value), "create native MIOpen handle");
    CheckMiopen(miopenCreateTensorDescriptor(&input.value),
                "create MIOpen input descriptor");
    CheckMiopen(miopenCreateTensorDescriptor(&weight.value),
                "create MIOpen weight descriptor");
    CheckMiopen(miopenCreateTensorDescriptor(&output.value),
                "create MIOpen output descriptor");
    CheckMiopen(miopenCreateConvolutionDescriptor(&convolution.value),
                "create MIOpen convolution descriptor");
    const int padding[2]{0, 0}, stride[2]{16, 16}, dilation[2]{1, 1};
    CheckMiopen(
        miopenInitConvolutionNdDescriptor(convolution.value, 2, padding, stride,
                                          dilation, miopenConvolution),
        "initialize MIOpen patch convolution");
    CheckMiopen(miopenSetConvolutionGroupCount(convolution.value, 1),
                "set MIOpen patch groups");
    CheckMiopen(
        miopenSetConvolutionAttribute(
            convolution.value, MIOPEN_CONVOLUTION_ATTRIB_DETERMINISTIC, 0),
        "set pinned MIOpen determinism mode");
    CheckMiopen(miopenSet4dTensorDescriptor(weight.value, miopenBFloat16, 1152,
                                            3, 16, 16),
                "describe MIOpen patch weights");
  }
};

PatchConvolution::PatchConvolution() : impl_(std::make_unique<Impl>()) {}
PatchConvolution::~PatchConvolution() = default;

void PatchConvolution::Forward(const void* input, const void* weight,
                               void* output, std::size_t batch,
                               std::size_t side, hipStream_t stream) {
  if (!batch || side != 384)
    throw std::invalid_argument(
        "MIOpen patch convolution expects Vision 384-pixel tiles");
  auto& state = *impl_;
  CheckMiopen(miopenSetStream(state.handle.value, stream),
              "select MIOpen patch stream");
  if (state.batch != batch || state.side != side) {
    CheckMiopen(
        miopenSet4dTensorDescriptor(state.input.value, miopenBFloat16,
                                    Int(batch), 3, Int(side), Int(side)),
        "describe MIOpen patch input");
    CheckMiopen(miopenSet4dTensorDescriptor(state.output.value, miopenBFloat16,
                                            Int(batch), 1152, Int(side / 16),
                                            Int(side / 16)),
                "describe MIOpen patch output");
    std::size_t required{};
    CheckMiopen(miopenConvolutionForwardGetWorkSpaceSize(
                    state.handle.value, state.weight.value, state.input.value,
                    state.convolution.value, state.output.value, &required),
                "measure MIOpen patch workspace");
    state.workspace.Resize(required);
    auto selected = state.selections.find(batch);
    if (selected == state.selections.end()) {
      int returned{};
      miopenConvAlgoPerf_t performance{};
      // Exactly the pinned Torch defaults: immediate=False, benchmark=False,
      // deterministic=False. MIOpen owns its solver selection and kernels.
      // Find runs once per tile count for the life of this handle (MIOpen's
      // user Find database makes it cheap in later processes);
      // ConvolutionForward then reuses its registered invoker.
      CheckMiopen(miopenFindConvolutionForwardAlgorithm(
                      state.handle.value, state.input.value, input,
                      state.weight.value, weight, state.convolution.value,
                      state.output.value, output, 1, &returned, &performance,
                      state.workspace.data(), state.workspace.size(), false),
                  "select native MIOpen patch algorithm");
      if (returned != 1 || performance.memory > state.workspace.size())
        throw std::runtime_error(
            "MIOpen returned an invalid patch convolution workspace contract");
      selected = state.selections
                     .emplace(batch, Impl::Selection{performance.fwd_algo,
                                                     performance.memory})
                     .first;
    } else if (selected->second.memory > state.workspace.size()) {
      throw std::runtime_error(
          "MIOpen returned an invalid patch convolution workspace contract");
    }
    state.algorithm = selected->second.algorithm;
    state.batch = batch;
    state.side = side;
  }
  constexpr float one = 1.F, zero = 0.F;
  CheckMiopen(miopenConvolutionForward(
                  state.handle.value, &one, state.input.value, input,
                  state.weight.value, weight, state.convolution.value,
                  state.algorithm, &zero, state.output.value, output,
                  state.workspace.data(), state.workspace.size()),
              "execute native MIOpen patch convolution");
}

std::size_t PatchConvolution::WorkspaceBytes() const noexcept {
  return impl_->workspace.size();
}

std::size_t PatchConvolution::RequiredWorkspace(std::size_t batch,
                                                std::size_t side) const {
  if (!batch || side != 384)
    throw std::invalid_argument("invalid MIOpen workspace geometry");
  Object<miopenTensorDescriptor_t, miopenDestroyTensorDescriptor> input, output;
  CheckMiopen(miopenCreateTensorDescriptor(&input.value),
              "create MIOpen admission input");
  CheckMiopen(miopenCreateTensorDescriptor(&output.value),
              "create MIOpen admission output");
  CheckMiopen(miopenSet4dTensorDescriptor(input.value, miopenBFloat16,
                                          Int(batch), 3, Int(side), Int(side)),
              "describe MIOpen admission input");
  CheckMiopen(
      miopenSet4dTensorDescriptor(output.value, miopenBFloat16, Int(batch),
                                  1152, Int(side / 16), Int(side / 16)),
      "describe MIOpen admission output");
  std::size_t required{};
  CheckMiopen(miopenConvolutionForwardGetWorkSpaceSize(
                  impl_->handle.value, impl_->weight.value, input.value,
                  impl_->convolution.value, output.value, &required),
              "query MIOpen admission workspace");
  return required;
}

}  // namespace granite
