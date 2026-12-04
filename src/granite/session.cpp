#include "session.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <gufo/ext/snapshot_copy.hpp>
#include <gufo/ext/transfer_pool.hpp>
#include <limits>
#include <stdexcept>
#include <string>

#include "native_ops.hpp"

namespace granite {
namespace c = gufo::cache;
namespace {

class Completed final : public c::CompletionSignal {
public:
  bool Ready() const noexcept override { return true; }
  c::TransferResult Wait() noexcept override {
    return c::TransferResult::kSucceeded;
  }
};
c::Completion Done() {
  return c::Completion(std::make_unique<Completed>());
}

GraniteSlot& Slot(c::Slot& slot) {
  return dynamic_cast<GraniteSlot&>(slot);
}
const GraniteSlot& Slot(const c::Slot& slot) {
  return dynamic_cast<const GraniteSlot&>(slot);
}
std::size_t Index(c::ComponentId id, const SessionLayout& layout) {
  if (!id.value || id.value > layout.components.size())
    throw std::invalid_argument("unknown Granite cache component");
  return id.value - 1;
}
void Put(std::span<std::byte> bytes, std::size_t offset, std::uint64_t value) {
  for (std::size_t i = 0; i < 8; ++i)
    bytes[offset + i] = std::byte((value >> (i * 8)) & 255U);
}
std::uint64_t Get(std::span<const std::byte> bytes, std::size_t offset) {
  std::uint64_t value = 0;
  for (std::size_t i = 0; i < 8; ++i)
    value |= std::uint64_t(std::to_integer<unsigned>(bytes[offset + i]))
             << (i * 8);
  return value;
}
void Bounds(std::size_t first, std::size_t end, std::size_t size) {
  if (first > end || end > size)
    throw std::invalid_argument("invalid Granite cache transfer extent");
}
void Transfer(c::Stream& stream, void* destination, const void* source,
              std::size_t bytes, bool load) {
  auto* native_stream = dynamic_cast<gufo::hip::TransferStream*>(&stream);
  if (!native_stream)
    throw std::invalid_argument("Granite cache requires a HIP transfer stream");
  const auto status =
      load ? gufo::hip::CopySnapshotToDevice(destination, source, bytes,
                                             *native_stream)
           : gufo::hip::CopySnapshotToHost(destination, source, bytes,
                                           native_stream->Native());
  native::Check(status, "copy Granite cache state");
  // Complete before returning: discarded completion handles cannot hide a
  // failed load, and buffers are never touched after a failed transfer.
  if (native_stream->Synchronize() != c::TransferResult::kSucceeded)
    throw std::runtime_error("Granite cache transfer failed");
}
std::size_t StatePosition(const GraniteSlot& slot, std::size_t index) {
  if (index < 2 || index - 2 < 2 * slot.layout->text.layers)
    return slot.position;
  return slot.mtp.positions.at((index - 2 - 2 * slot.layout->text.layers) / 2);
}
void* ComponentData(GraniteSlot& slot, std::size_t index) {
  if (index == 1)
    return slot.memory->data(slot.layout->frontier_buffer);
  const auto layer = (index - 2) / 2;
  return slot.memory->data(
      (index % 2 == 0 ? slot.layout->key_buffers : slot.layout->value_buffers)
          .at(layer));
}
const void* ComponentData(const GraniteSlot& slot, std::size_t index) {
  return ComponentData(const_cast<GraniteSlot&>(slot), index);
}
}  // namespace

struct ExecutionStream {
  hipStream_t handle{};
  ExecutionStream() {
    native::Check(hipStreamCreateWithFlags(&handle, hipStreamNonBlocking),
                  "create Granite execution stream");
  }
  ~ExecutionStream() {
    const auto settled = hipStreamSynchronize(handle);
    if (settled != hipSuccess)
      std::fprintf(stderr,
                   "Granite shared execution cleanup failed to settle: %s\n",
                   hipGetErrorString(settled));
    const auto destroyed = hipStreamDestroy(handle);
    if (destroyed != hipSuccess)
      std::fprintf(stderr,
                   "Granite shared execution stream cleanup failed: %s\n",
                   hipGetErrorString(destroyed));
  }
};

SessionLayout::SessionLayout(TextConfig config, std::size_t max_context,
                             std::size_t mtp_heads)
    : text(std::move(config)),
      context(max_context),
      heads(mtp_heads),
      logits_offset(text.hidden * 2),
      pending_offset(logits_offset + text.vocabulary * 4),
      frontier_bytes(pending_offset + heads * text.hidden * 2) {
  if (!context || heads > 3)
    throw std::invalid_argument("invalid Granite session geometry");
  components.push_back(
      {{1}, 1, c::ComponentKind::kPrivateState, 0, 0, kMetadataBytes});
  components.push_back(
      {{2}, 1, c::ComponentKind::kPrivateState, 0, 0, frontier_bytes});
  frontier_buffer = declaration.Fixed(frontier_bytes);
  for (std::size_t i = 0; i < text.layers + heads; ++i) {
    const gufo::mem::RegionShape shape{RowBytes(), context + 8, 1, 0};
    key_buffers.push_back(declaration.Context(shape));
    value_buffers.push_back(declaration.Context(shape));
    for (unsigned plane = 0; plane < 2; ++plane)
      components.push_back({{static_cast<std::uint32_t>(components.size() + 1)},
                            1,
                            c::ComponentKind::kAppendRows,
                            RowBytes(),
                            256,
                            0});
  }
}

GraniteSlot::GraniteSlot(std::shared_ptr<const SessionLayout> value,
                         c::MutationGuard& guard,
                         std::shared_ptr<ExecutionStream> owner)
    : layout(std::move(value)),
      execution(std::move(owner)),
      stream(execution ? execution->handle : nullptr),
      guard_(guard) {
  if (!execution)
    throw std::invalid_argument(
        "Granite session has no execution stream owner");
  std::string error;
  memory = gufo::mem::SessionState::Create(layout->declaration, &error);
  if (!memory)
    throw std::runtime_error("allocate Granite session: " + error);
  for (std::size_t i = 0; i < layout->text.layers + layout->heads; ++i) {
    LayerKv pair{memory->data(layout->key_buffers[i]),
                 memory->data(layout->value_buffers[i])};
    (i < layout->text.layers ? target_kv : draft_kv).push_back(pair);
  }
  mtp =
      MtpState({draft_kv, layout->context + 8},
               static_cast<std::byte*>(memory->data(layout->frontier_buffer)) +
                   layout->pending_offset,
               layout->heads);
}
GraniteSlot::~GraniteSlot() {
  if (stream) {
    const auto result = hipStreamSynchronize(stream);
    if (result != hipSuccess)
      std::fprintf(stderr, "Granite session cleanup failed to settle: %s\n",
                   hipGetErrorString(result));
  }
  for (const auto& descriptor : layout->components)
    guard_.BeforeRelease(descriptor.id, 0, layout->context + 8);
}
bool GraniteSlot::ExecutionComplete() const noexcept {
  return !stream || hipStreamQuery(stream) == hipSuccess;
}
KvView GraniteSlot::TargetKv() const {
  return {target_kv, layout->context + 8};
}
void* GraniteSlot::Hidden() const {
  return memory->data(layout->frontier_buffer);
}
float* GraniteSlot::Logits() const {
  return reinterpret_cast<float*>(static_cast<std::byte*>(Hidden()) +
                                  layout->logits_offset);
}
std::shared_ptr<gufo::mem::StateAccount> GraniteSlot::Account() const {
  return memory->account();
}
void GraniteSlot::Ensure(std::size_t end) {
  if (!IsValid() || end > layout->context + 8)
    throw std::logic_error("Granite execution on an invalid session");
  std::string error;
  if (Account() && !Account()->Claim(end))
    throw std::runtime_error("Granite session memory admission refused");
  for (const auto id : layout->key_buffers)
    if (!memory->region(id)->Ensure(end, &error))
      throw std::runtime_error(error);
  for (const auto id : layout->value_buffers)
    if (!memory->region(id)->Ensure(end, &error))
      throw std::runtime_error(error);
}
void GraniteSlot::GuardExecution(std::size_t first, std::size_t end) {
  for (const auto& descriptor : layout->components)
    guard_.BeforeOverwrite(descriptor.id,
                           c::HasRows(descriptor.kind) ? first : 0,
                           c::HasRows(descriptor.kind) ? end : 1);
  Ensure(end);
}

std::array<std::byte, SessionLayout::kMetadataBytes> GraniteSlot::Metadata()
    const {
  std::array<std::byte, SessionLayout::kMetadataBytes> result{};
  Put(result, 0, 0x31564b4554494e47ULL);
  Put(result, 8, position);
  Put(result, 16, mtp_feed_position);
  Put(result, 24, logits_ready ? 1 : 0);
  Put(result, 32, layout->heads);
  Put(result, 96, prompt_tokens);
  for (std::size_t i = 0; i < layout->heads; ++i) {
    Put(result, 40 + i * 8, mtp.positions[i]);
    Put(result, 64 + i * 8, mtp.draft_positions[i]);
    result[88 + i] = std::byte(mtp.pending_valid[i]);
  }
  return result;
}
void GraniteSlot::RestoreMetadata(std::span<const std::byte> bytes) {
  if (bytes.size() != SessionLayout::kMetadataBytes ||
      Get(bytes, 0) != 0x31564b4554494e47ULL ||
      Get(bytes, 32) != layout->heads || Get(bytes, 8) > layout->context ||
      Get(bytes, 16) > Get(bytes, 8) || Get(bytes, 96) > Get(bytes, 8) ||
      Get(bytes, 24) > 1)
    throw std::invalid_argument("invalid Granite checkpoint metadata");
  position = Get(bytes, 8);
  prompt_tokens = Get(bytes, 96);
  mtp_feed_position = Get(bytes, 16);
  logits_ready = Get(bytes, 24) != 0;
  for (std::size_t i = 0; i < layout->heads; ++i) {
    const auto count = Get(bytes, 40 + i * 8);
    const auto draft = Get(bytes, 64 + i * 8);
    if (count > layout->context + 8 || draft > count ||
        std::to_integer<unsigned>(bytes[88 + i]) > 1)
      throw std::invalid_argument("invalid Granite MTP checkpoint metadata");
    mtp.positions[i] = count;
    mtp.draft_positions[i] = draft;
    mtp.pending_valid[i] = std::to_integer<unsigned>(bytes[88 + i]);
  }
}

GraniteAdapter::GraniteAdapter(std::shared_ptr<const SessionLayout> layout,
                               c::Identity identity)
    : layout_(std::move(layout)),
      identity_(std::move(identity)),
      execution_(std::make_shared<ExecutionStream>()) {}
std::vector<c::BackingClass> GraniteAdapter::BackingPlan(
    std::size_t ram) const {
  // Same bounded pinned-backing geometry used by Gufo's LFM3 extension.
  constexpr std::size_t page = 65536, metadata_per_block = 1024, header = 4096;
  const auto payload = ram > (4U << 20U) ? (ram - (4U << 20U)) / 10 * 9 : 0;
  const auto blocks =
      payload > header ? (payload - header) / (page + metadata_per_block) : 0;
  return blocks
             ? std::vector<c::BackingClass>{{page, blocks,
                                             header +
                                                 blocks * metadata_per_block}}
             : std::vector<c::BackingClass>{};
}
c::Capabilities GraniteAdapter::GetCapabilities() const {
  return {.continuation = true, .persistent_encoding = true};
}
std::span<const c::ComponentDescriptor> GraniteAdapter::Components() const {
  return layout_->components;
}
c::Identity GraniteAdapter::CompatibilityIdentity() const {
  return identity_;
}
std::unique_ptr<c::Slot> GraniteAdapter::CreateSlot(c::MutationGuard& guard) {
  return std::make_unique<GraniteSlot>(layout_, guard, execution_);
}
std::vector<c::ComponentPosition> GraniteAdapter::Positions(
    const c::Slot& value) const {
  const auto& slot = Slot(value);
  if (!slot.IsValid())
    throw std::logic_error("Granite checkpoint from invalid session");
  std::vector<c::ComponentPosition> positions;
  for (std::size_t i = 0; i < layout_->components.size(); ++i)
    positions.push_back({layout_->components[i].id, StatePosition(slot, i)});
  return positions;
}
std::vector<c::Rows> GraniteAdapter::PlanPrefill(const c::Slot&, c::Rows first,
                                                 c::Rows end) const {
  Bounds(first, end, layout_->context);
  std::vector<c::Rows> result;
  while (first < end) {
    first = std::min(first + 256, end);
    result.push_back(first);
  }
  return result;
}
void GraniteAdapter::BeginRestore(
    c::Slot& value, std::span<const c::ComponentPosition> positions) {
  auto& slot = Slot(value);
  std::lock_guard lock(slot.restore_mutex);
  if (slot.failed || slot.restoring ||
      positions.size() != layout_->components.size())
    throw std::logic_error("invalid Granite restore state");
  for (std::size_t i = 0; i < positions.size(); ++i) {
    if (positions[i].id != layout_->components[i].id ||
        positions[i].valid_rows > layout_->context + 8)
      throw std::invalid_argument("invalid Granite restore position");
  }
  native::Check(hipStreamSynchronize(slot.stream),
                "drain Granite before restore");
  for (const auto& descriptor : layout_->components)
    slot.guard_.BeforeOverwrite(descriptor.id, 0, layout_->context + 8);
  std::size_t needed = 0;
  for (const auto& position : positions)
    needed = std::max<std::size_t>(needed, position.valid_rows);
  slot.Ensure(needed);
  slot.expected.assign(positions.begin(), positions.end());
  slot.coverage.assign(positions.size(), {});
  slot.restoring = true;
}
c::Completion GraniteAdapter::CapturePrivate(const c::Slot& value,
                                             c::ComponentId id,
                                             std::span<std::byte> bytes,
                                             c::Stream& stream) {
  return CapturePrivatePiece(value, id, 0, bytes, stream);
}
c::Completion GraniteAdapter::CapturePrivatePiece(const c::Slot& value,
                                                  c::ComponentId id,
                                                  std::size_t offset,
                                                  std::span<std::byte> bytes,
                                                  c::Stream& stream) {
  const auto& slot = Slot(value);
  const auto index = Index(id, *layout_);
  if (!slot.IsValid() || index > 1)
    throw std::logic_error("invalid Granite private capture");
  Bounds(offset, offset + bytes.size(), layout_->components[index].state_bytes);
  native::Check(hipStreamSynchronize(slot.stream), "drain Granite checkpoint");
  if (index == 0) {
    const auto metadata = slot.Metadata();
    std::copy_n(metadata.begin() + offset, bytes.size(), bytes.begin());
  } else {
    Transfer(stream, bytes.data(),
             static_cast<const std::byte*>(ComponentData(slot, index)) + offset,
             bytes.size(), false);
  }
  return Done();
}
c::Completion GraniteAdapter::CopyRowsOut(const c::Slot& value,
                                          c::ComponentId id, c::Rows first,
                                          c::Rows end,
                                          std::span<std::byte> bytes,
                                          c::Stream& stream) {
  const auto& slot = Slot(value);
  const auto index = Index(id, *layout_);
  if (!slot.IsValid() || index < 2)
    throw std::logic_error("invalid Granite row capture");
  Bounds(first, end, StatePosition(slot, index));
  const auto row = layout_->RowBytes();
  if (bytes.size() != (end - first) * row)
    throw std::invalid_argument("wrong Granite row capture size");
  native::Check(hipStreamSynchronize(slot.stream), "drain Granite row capture");
  Transfer(
      stream, bytes.data(),
      static_cast<const std::byte*>(ComponentData(slot, index)) + first * row,
      bytes.size(), false);
  return Done();
}
c::Completion GraniteAdapter::CopyRowsIn(c::Slot& value, c::ComponentId id,
                                         c::Rows first, c::Rows end,
                                         std::span<const std::byte> bytes,
                                         c::Stream& stream) {
  auto& slot = Slot(value);
  std::lock_guard lock(slot.restore_mutex);
  try {
    const auto index = Index(id, *layout_);
    if (!slot.restoring || slot.failed || index < 2)
      throw std::logic_error("Granite row load outside restore");
    Bounds(first, end, slot.expected.at(index).valid_rows);
    const auto row = layout_->RowBytes();
    if (bytes.size() != (end - first) * row)
      throw std::invalid_argument("wrong Granite row restore size");
    Transfer(stream,
             static_cast<std::byte*>(ComponentData(slot, index)) + first * row,
             bytes.data(), bytes.size(), true);
    slot.coverage[index].emplace_back(first * row, end * row);
    return Done();
  } catch (...) {
    slot.failed = true;
    throw;
  }
}
c::Completion GraniteAdapter::LoadPrivate(c::Slot& value, c::ComponentId id,
                                          std::span<const std::byte> bytes,
                                          c::Stream& stream) {
  return LoadPrivatePiece(value, id, 0, bytes, stream);
}
c::Completion GraniteAdapter::LoadPrivatePiece(c::Slot& value,
                                               c::ComponentId id,
                                               std::size_t offset,
                                               std::span<const std::byte> bytes,
                                               c::Stream& stream) {
  auto& slot = Slot(value);
  std::lock_guard lock(slot.restore_mutex);
  try {
    const auto index = Index(id, *layout_);
    if (!slot.restoring || slot.failed || index > 1)
      throw std::logic_error("Granite private load outside restore");
    Bounds(offset, offset + bytes.size(),
           layout_->components[index].state_bytes);
    if (index == 0)
      std::copy(bytes.begin(), bytes.end(),
                slot.restored_metadata.begin() + offset);
    else
      Transfer(stream,
               static_cast<std::byte*>(ComponentData(slot, index)) + offset,
               bytes.data(), bytes.size(), true);
    slot.coverage[index].emplace_back(offset, offset + bytes.size());
    return Done();
  } catch (...) {
    slot.failed = true;
    throw;
  }
}
bool GraniteAdapter::Validate(c::Slot& value,
                              std::span<const c::ComponentPosition> positions) {
  auto& slot = Slot(value);
  std::lock_guard lock(slot.restore_mutex);
  try {
    if (!slot.restoring || slot.failed ||
        !std::equal(positions.begin(), positions.end(), slot.expected.begin(),
                    slot.expected.end()))
      throw std::logic_error("incomplete Granite restore");
    for (std::size_t i = 0; i < positions.size(); ++i) {
      auto pieces = slot.coverage[i];
      std::sort(pieces.begin(), pieces.end());
      std::size_t covered = 0;
      for (const auto& [first, end] : pieces) {
        if (first > covered)
          throw std::logic_error("hole in Granite restore");
        covered = std::max(covered, end);
      }
      const auto required = i < 2
                                ? layout_->components[i].state_bytes
                                : positions[i].valid_rows * layout_->RowBytes();
      if (covered != required)
        throw std::logic_error("incomplete Granite component restore");
    }
    slot.RestoreMetadata(slot.restored_metadata);
    for (std::size_t i = 0; i < positions.size(); ++i)
      if (StatePosition(slot, i) != positions[i].valid_rows)
        throw std::logic_error("Granite metadata disagrees with restored rows");
    slot.restoring = false;
    return true;
  } catch (...) {
    slot.failed = true;
    return false;
  }
}
bool GraniteAdapter::Invalidate(c::Slot& value) noexcept {
  auto& slot = Slot(value);
  std::lock_guard lock(slot.restore_mutex);
  if (hipStreamSynchronize(slot.stream) != hipSuccess)
    return false;
  for (const auto& descriptor : layout_->components)
    slot.guard_.BeforeRelease(descriptor.id, 0, layout_->context + 8);
  slot.position = slot.prompt_tokens = slot.mtp_feed_position = 0;
  slot.logits_ready = false;
  slot.mtp.Reset();
  slot.restoring = false;
  slot.failed = false;
  slot.expected.clear();
  slot.coverage.clear();
  slot.guard_.AfterReset();
  return true;
}

}  // namespace granite
