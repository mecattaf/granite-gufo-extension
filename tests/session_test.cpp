#include "granite/session.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <gufo/ext/transfer_pool.hpp>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

#include "granite/native_ops.hpp"

namespace {
namespace c = gufo::cache;
void Check(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}
struct Guard final : c::MutationGuard {
  void BeforeOverwrite(c::ComponentId, c::Rows, c::Rows) override { ++writes; }
  void BeforeRelease(c::ComponentId, c::Rows, c::Rows) noexcept override {
    ++releases;
  }
  void AfterReset() noexcept override { ++resets; }
  std::size_t writes{}, releases{}, resets{};
};
void Settled(c::Completion completion) {
  Check(completion.Wait() == c::TransferResult::kSucceeded,
        "cache transfer failed");
}
std::vector<std::vector<std::byte>> Capture(granite::GraniteAdapter& adapter,
                                            granite::GraniteSlot& slot,
                                            c::Stream& stream) {
  const auto positions = adapter.Positions(slot);
  std::vector<std::vector<std::byte>> payloads;
  for (std::size_t i = 0; i < adapter.Components().size(); ++i) {
    const auto& d = adapter.Components()[i];
    const auto size = c::HasRows(d.kind) ? positions[i].valid_rows * d.row_bytes
                                         : d.state_bytes;
    auto& bytes = payloads.emplace_back(size);
    if (c::HasRows(d.kind))
      Settled(adapter.CopyRowsOut(slot, d.id, 0, positions[i].valid_rows, bytes,
                                  stream));
    else
      Settled(adapter.CapturePrivate(slot, d.id, bytes, stream));
  }
  return payloads;
}
void Restore(granite::GraniteAdapter& adapter, granite::GraniteSlot& slot,
             std::span<const c::ComponentPosition> positions,
             const std::vector<std::vector<std::byte>>& payloads,
             c::Stream& stream, bool omit_metadata_tail = false) {
  adapter.BeginRestore(slot, positions);
  // Reverse component and piece order exercises the adapter's independent
  // coverage accounting, rather than replaying its own capture order.
  for (std::size_t i = positions.size(); i-- > 0;) {
    const auto& d = adapter.Components()[i];
    const auto bytes = std::span(payloads[i]);
    if (c::HasRows(d.kind)) {
      const auto mid = positions[i].valid_rows / 2;
      Settled(adapter.CopyRowsIn(slot, d.id, mid, positions[i].valid_rows,
                                 bytes.subspan(mid * d.row_bytes), stream));
      Settled(adapter.CopyRowsIn(slot, d.id, 0, mid,
                                 bytes.first(mid * d.row_bytes), stream));
    } else {
      const auto mid = bytes.size() / 2;
      const auto end = bytes.size() - (omit_metadata_tail && i == 0 ? 1 : 0);
      Settled(adapter.LoadPrivatePiece(slot, d.id, mid,
                                       bytes.subspan(mid, end - mid), stream));
      Settled(
          adapter.LoadPrivatePiece(slot, d.id, 0, bytes.first(mid), stream));
    }
  }
}
}  // namespace

int main() {
  try {
    granite::TextConfig config;
    config.hidden = 64;
    config.vocabulary = 32;
    config.layers = 2;
    config.query_heads = 4;
    config.key_heads = 2;
    config.head_dim = 16;
    auto layout = std::make_shared<granite::SessionLayout>(config, 64, 3);
    granite::GraniteAdapter adapter(layout, {1, 2, 3, 4});
    Guard guard;
    auto owned = adapter.CreateSlot(guard);
    auto& slot = dynamic_cast<granite::GraniteSlot&>(*owned);
    Guard peer_guard;
    auto peer_owned = adapter.CreateSlot(peer_guard);
    auto& peer = dynamic_cast<granite::GraniteSlot&>(*peer_owned);
    Check(peer.stream == slot.stream,
          "peer execution stream does not track the batch");
    Check(peer.TargetKv().layers.front().key !=
              slot.TargetKv().layers.front().key,
          "peer KV storage aliases the first slot");
    gufo::hip::TransferPool pool(1);
    auto stream = pool.TryAcquire();
    Check(stream != nullptr, "no transfer stream");
    peer.GuardExecution(0, 8);
    peer.position = 3;
    peer.prompt_tokens = 3;
    peer.mtp_feed_position = 2;
    peer.logits_ready = true;
    peer.mtp.positions = {3, 2, 1};
    peer.mtp.draft_positions = {1, 0, 1};
    peer.mtp.pending_valid = {1, 0, 1};
    for (const auto id : layout->key_buffers)
      granite::native::Check(
          hipMemsetAsync(peer.memory->data(id), 163, 8 * layout->RowBytes(),
                         peer.stream),
          "initialize peer keys");
    for (const auto id : layout->value_buffers)
      granite::native::Check(
          hipMemsetAsync(peer.memory->data(id), 211, 8 * layout->RowBytes(),
                         peer.stream),
          "initialize peer values");
    granite::native::Check(
        hipMemsetAsync(peer.Hidden(), 93, layout->frontier_bytes, peer.stream),
        "initialize peer private state");
    granite::native::Check(hipStreamSynchronize(peer.stream),
                           "finish peer initialization");
    const auto peer_expected = Capture(adapter, peer, *stream);
    const auto peer_writes = peer_guard.writes;
    slot.GuardExecution(0, 8);
    slot.position = 5;
    slot.prompt_tokens = 4;
    slot.mtp_feed_position = 4;
    slot.logits_ready = true;
    slot.mtp.positions = {5, 4, 3};
    slot.mtp.draft_positions = {0, 1, 2};
    slot.mtp.pending_valid = {0, 1, 1};
    for (std::size_t i = 0; i < layout->key_buffers.size(); ++i) {
      granite::native::Check(
          hipMemset(slot.memory->data(layout->key_buffers[i]),
                    static_cast<int>(17 + i), 8 * layout->RowBytes()),
          "initialize keys");
      granite::native::Check(
          hipMemset(slot.memory->data(layout->value_buffers[i]),
                    static_cast<int>(81 + i), 8 * layout->RowBytes()),
          "initialize values");
    }
    std::vector<std::byte> frontier(layout->frontier_bytes);
    for (std::size_t i = 0; i < frontier.size(); ++i)
      frontier[i] = std::byte((i * 13 + 19) & 255U);
    granite::native::Check(hipMemcpy(slot.Hidden(), frontier.data(),
                                     frontier.size(), hipMemcpyHostToDevice),
                           "initialize private state");
    const auto positions = adapter.Positions(slot);
    const auto metadata = slot.Metadata();
    const auto expected = Capture(adapter, slot, *stream);

    Check(adapter.Invalidate(slot), "invalidate failed");
    slot.GuardExecution(0, 8);
    for (const auto id : layout->key_buffers)
      granite::native::Check(
          hipMemset(slot.memory->data(id), 0, 8 * layout->RowBytes()),
          "clear keys");
    for (const auto id : layout->value_buffers)
      granite::native::Check(
          hipMemset(slot.memory->data(id), 0, 8 * layout->RowBytes()),
          "clear values");
    granite::native::Check(hipMemset(slot.Hidden(), 0, layout->frontier_bytes),
                           "clear private state");
    // Test corruption uses HIP's default stream, whereas production execution
    // and cache transfers use distinct nonblocking streams. Finish these
    // deliberately external writes before beginning the restore transaction.
    granite::native::Check(hipDeviceSynchronize(),
                           "finish test corruption writes");
    Restore(adapter, slot, positions, expected, *stream);
    Check(adapter.Validate(slot, positions), "complete restore refused");
    Check(slot.Metadata() == metadata,
          "MTP counters or pending flags changed on restore");
    const auto restored = Capture(adapter, slot, *stream);
    for (std::size_t component = 0; component < expected.size(); ++component) {
      if (restored[component] != expected[component]) {
        const auto difference = std::mismatch(
            expected[component].begin(), expected[component].end(),
            restored[component].begin(), restored[component].end());
        std::cerr << "component " << component + 1 << ", first changed byte "
                  << (difference.first - expected[component].begin()) << '\n';
        throw std::runtime_error("checkpoint bytes changed on restore");
      }
    }

    Check(adapter.Invalidate(slot), "reset before negative control failed");
    Restore(adapter, slot, positions, expected, *stream, true);
    Check(!adapter.Validate(slot, positions),
          "partial metadata restore was accepted");
    Check(!slot.IsValid(), "failed restore remains executable");
    Check(!adapter.Validate(slot, positions), "failed restore latch was lost");
    Check(adapter.Invalidate(slot), "failed restore could not reset");
    Restore(adapter, slot, positions, expected, *stream);
    Check(adapter.Validate(slot, positions), "restore after reset failed");
    Check(Capture(adapter, slot, *stream) == expected,
          "repeated restore differs");
    Check(peer.IsValid() && Capture(adapter, peer, *stream) == peer_expected &&
              peer_guard.writes == peer_writes && peer_guard.resets == 0,
          "restoring a slot changed its live peer state or mutation guards");
    Check(guard.writes > 0 && guard.releases > 0 && guard.resets >= 2,
          "cache mutation guards were bypassed");
    Guard detached_guard;
    std::unique_ptr<c::Slot> detached;
    {
      auto owner =
          std::make_unique<granite::GraniteAdapter>(layout, c::Identity{5});
      detached = owner->CreateSlot(detached_guard);
    }
    auto& detached_slot = dynamic_cast<granite::GraniteSlot&>(*detached);
    granite::native::Check(hipStreamSynchronize(detached_slot.stream),
                           "stream owner did not outlive adapter");
    detached.reset();
    std::cout
        << "{\"status\":\"pass\",\"checks\":[\"shared_execution_stream\","
           "\"stream_owner_outlives_adapter\",\"live_peer_cache_isolation\","
           "\"target_kv\",\"mtp_kv\","
           "\"pending_hidden\",\"pending_metadata\",\"piece_order\","
           "\"incomplete_restore_negative_control\",\"failure_latch\","
           "\"repeated_restore\",\"mutation_guards\"]}\n";
    return 0;
  } catch (const std::exception& failure) {
    std::cerr << failure.what() << '\n';
    return 1;
  }
}
