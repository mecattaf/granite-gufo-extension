// Production-runner correctness probe. Logprobs retain the actual EOS ID;
// its instrumented timings are not headline serving benchmarks.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <gufo/ext/adapter.hpp>
#include <gufo/ext/crypto.hpp>
#include <gufo/ext/families/qwen/vision/prompt.hpp>
#include <gufo/ext/json.hpp>
#include <gufo/ext/ledger.hpp>
#include <gufo/ext/sampling.hpp>
#include <gufo/ext/transfer_pool.hpp>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "granite/model_files.hpp"
#include "granite/runner.hpp"
#include "granite/session.hpp"

namespace {
namespace e = gufo::ext;
namespace j = gufo::json;
namespace c = gufo::cache;
using Token = e::TextRunnerToken;
void Require(bool condition, const char* message) {
  if (!condition)
    throw std::runtime_error(message);
}
struct Guard final : c::MutationGuard {
  std::size_t writes{};
  void BeforeOverwrite(c::ComponentId, c::Rows, c::Rows) override { ++writes; }
  void BeforeRelease(c::ComponentId, c::Rows, c::Rows) noexcept override {}
};
template<typename T>
j::Value Array(const std::vector<T>& values) {
  auto result = j::Value::array();
  for (const auto value : values)
    result.push_back(j::Value(static_cast<unsigned long long>(value)));
  return result;
}
double Seconds(std::chrono::steady_clock::time_point begin) {
  return std::chrono::duration<double>(std::chrono::steady_clock::now() - begin)
      .count();
}
std::vector<Token> Ids(const j::Value& row, const std::string& field) {
  const auto* values = row.find(field);
  Require(values && values->is_array(), "reference omits token IDs");
  std::vector<Token> result;
  for (const auto& value : values->items())
    result.push_back(static_cast<Token>(value.as_size()));
  return result;
}
struct Case {
  std::string id;
  std::filesystem::path image;
  std::string prompt;
  std::optional<j::Value> reference;
};
struct Instance {
  Guard guard;  // Outlives its slot and mutation callbacks.
  e::TextPreparedPrompt prompt;
  std::unique_ptr<c::Slot> slot;
  std::unique_ptr<e::TextRunnerState> state;
  std::unique_ptr<gufo::sampling::SamplerState> sampler;
  std::vector<Token> generated;
  bool eos{};
  std::size_t batched_steps{};
  std::size_t draft_rounds{}, draft_tokens{}, draft_accepted{};
  std::array<std::size_t, 9> width_steps{};
};
std::unique_ptr<Instance> Prepare(e::TextModelRunner& runner,
                                  e::ComponentCacheResources& resources,
                                  const Case& input, std::size_t maximum) {
  auto result = std::make_unique<Instance>();
  e::ChatRequest request;
  request.messages.emplace_back(e::ChatRole::kUser, input.prompt);
  if (!input.image.empty()) {
    auto encoded = std::make_shared<const std::vector<std::uint8_t>>(
        gufo::core::ReadImageFile(input.image));
    request.messages.back().images.push_back({0, encoded});
  }
  auto prompt = runner.PreparePrompt(request);
  Require(prompt.has_value(), "runner refused prompt");
  result->prompt = std::move(*prompt);
  Require(
      result->prompt.tokens.size() + maximum <= runner.Descriptor().max_context,
      "probe context cannot fit requested generation");
  result->slot = resources.adapter->CreateSlot(result->guard);
  result->state = runner.BindComponentState(*resources.adapter, *result->slot);
  runner.SetPromptContext(*result->state, result->prompt.context);
  result->state->SetPrefillPromptEnd(result->prompt.tokens.size());
  const auto step = runner.Prefill(*result->state, result->prompt.tokens, 0,
                                   result->prompt.tokens.size());
  Require(
      step.decode_ready && step.consumed_tokens == result->prompt.tokens.size(),
      "whole-prompt prefill failed");
  gufo::sampling::SamplingConfig sampling;
  sampling.temperature = 0;
  sampling.seed = 0;
  sampling.logprobs = 1;
  result->sampler = std::make_unique<gufo::sampling::SamplerState>(
      sampling, result->prompt.tokens);
  return result;
}

struct Snapshot {
  std::vector<c::ComponentPosition> positions;
  std::vector<std::vector<std::byte>> payloads;
};
void Settled(c::Completion completion) {
  Require(completion.Wait() == c::TransferResult::kSucceeded,
          "hybrid checkpoint transfer failed");
}
Snapshot Capture(granite::GraniteAdapter& adapter, granite::GraniteSlot& slot,
                 c::Stream& stream) {
  Snapshot result{adapter.Positions(slot), {}};
  for (std::size_t i = 0; i < adapter.Components().size(); ++i) {
    const auto& d = adapter.Components()[i];
    auto& bytes = result.payloads.emplace_back(
        c::HasRows(d.kind) ? result.positions[i].valid_rows * d.row_bytes
                           : d.state_bytes);
    if (c::HasRows(d.kind))
      Settled(adapter.CopyRowsOut(slot, d.id, 0, result.positions[i].valid_rows,
                                  bytes, stream));
    else
      Settled(adapter.CapturePrivate(slot, d.id, bytes, stream));
  }
  return result;
}
void Restore(granite::GraniteAdapter& adapter, granite::GraniteSlot& slot,
             const Snapshot& saved, c::Stream& stream) {
  Require(adapter.Invalidate(slot), "hybrid checkpoint reset failed");
  adapter.BeginRestore(slot, saved.positions);
  for (std::size_t i = saved.positions.size(); i-- > 0;) {
    const auto& d = adapter.Components()[i];
    if (c::HasRows(d.kind))
      Settled(adapter.CopyRowsIn(slot, d.id, 0, saved.positions[i].valid_rows,
                                 saved.payloads[i], stream));
    else
      Settled(adapter.LoadPrivate(slot, d.id, saved.payloads[i], stream));
  }
  Require(adapter.Validate(slot, saved.positions),
          "hybrid checkpoint restore refused");
  Require(Capture(adapter, slot, stream).payloads == saved.payloads,
          "hybrid checkpoint bytes changed on restore");
}
void FeedAligned(const granite::GraniteSlot& slot) {
  Require(slot.mtp_feed_position + 1 == slot.position,
          "hybrid MTP feed lost the target frontier");
  for (std::size_t head = 0; head < slot.layout->heads; ++head)
    if (slot.mtp_feed_position >= head) {
      Require(slot.mtp.draft_positions[head] <= slot.mtp.positions[head],
              "hybrid MTP rollback exceeds its head position");
      Require(slot.mtp.positions[head] - slot.mtp.draft_positions[head] ==
                  slot.mtp_feed_position - head,
              "hybrid MTP committed history lost a head");
    }
}
j::Value HybridTransition(e::TextModelRunner& runner,
                          e::ComponentCacheResources& resources,
                          Instance& control, Instance& lane, Instance& peer,
                          const j::Value& reference) {
  auto& adapter = dynamic_cast<granite::GraniteAdapter&>(*resources.adapter);
  auto& a = dynamic_cast<granite::GraniteSlot&>(*lane.slot);
  auto& b = dynamic_cast<granite::GraniteSlot&>(*peer.slot);
  auto& serial = dynamic_cast<granite::GraniteSlot&>(*control.slot);
  gufo::hip::TransferPool pool(1);
  auto transfer = pool.TryAcquire();
  Require(transfer != nullptr, "hybrid checkpoint has no transfer stream");
  const auto original_a = Capture(adapter, a, *transfer);
  const auto original_b = Capture(adapter, b, *transfer);
  const auto original_control = Capture(adapter, serial, *transfer);
  const auto sampler_a = *lane.sampler;
  const auto sampler_b = *peer.sampler;
  const auto sampler_control = *control.sampler;
  const auto teacher = Ids(reference, "generated_ids");
  Require(teacher.size() >= 20, "hybrid transition needs a nonterminal prefix");
  for (std::size_t round = 0; round < 4; ++round) {
    auto first = runner.SelectNext(*lane.state, *lane.sampler);
    auto second = runner.SelectNext(*peer.state, *peer.sampler);
    Require(!first.stop && !second.stop,
            "hybrid transition prefix stopped too early");
    Require(first.token == teacher[round],
            "hybrid anchor differs from the independent teacher");
    if (round == 0) {
      auto expected = runner.SelectNext(*control.state, *control.sampler);
      Require(!expected.stop && expected.token == first.token,
              "hybrid first anchor differs from serial");
      runner.Advance(*control.state, expected.token);
      control.sampler->Accept(expected.token);
    }
    std::array<std::exception_ptr, 2> failures;
    const std::array<e::TextRunnerAdvance, 2> advances{
        {{*lane.state, first.token, &failures[0]},
         {*peer.state, second.token, &failures[1]}}};
    runner.AdvanceBatch(advances);
    for (const auto& failure : failures)
      if (failure)
        std::rethrow_exception(failure);
    lane.sampler->Accept(first.token);
    peer.sampler->Accept(second.token);
    FeedAligned(a);
    FeedAligned(b);
    if (round == 0) {
      // Both first feeds see the identical prefill hidden and chosen token.
      // Compare only MTP state: a target batch may use a different GEMM
      // geometry, but must never feed that NEW hidden to the MTP heads.
      const auto expected = Capture(adapter, serial, *transfer);
      const auto actual = Capture(adapter, a, *transfer);
      const auto begin = 2 + 2 * a.layout->text.layers;
      for (std::size_t i = begin; i < expected.payloads.size(); ++i)
        Require(expected.payloads[i] == actual.payloads[i],
                "hybrid first MTP KV differs from serial Advance");
      const auto bytes = a.layout->text.hidden * 2;
      for (std::size_t head = 0; head < a.layout->heads; ++head) {
        if (!a.mtp.pending_valid[head])
          continue;
        const auto offset = a.layout->pending_offset + head * bytes;
        Require(std::equal(expected.payloads[1].begin() + offset,
                           expected.payloads[1].begin() + offset + bytes,
                           actual.payloads[1].begin() + offset),
                "hybrid first MTP pending hidden differs from serial Advance");
      }
      Require(serial.mtp.positions == a.mtp.positions &&
                  serial.mtp.draft_positions == a.mtp.draft_positions &&
                  serial.mtp.pending_valid == a.mtp.pending_valid,
              "hybrid first MTP rollback metadata differs from serial");
    }
  }
  const auto checkpoint = Capture(adapter, a, *transfer);
  const auto peer_checkpoint = Capture(adapter, b, *transfer);
  const auto peer_writes = peer.guard.writes;
  const auto checkpoint_sampler = *lane.sampler;
  const auto alone = [&](bool teacher_prefix) {
    std::vector<Token> tokens;
    std::size_t rounds = 0, drafts = 0;
    while (tokens.size() < 16) {
      auto step =
          runner.DecodeStep(*lane.state, 16 - tokens.size(), *lane.sampler);
      if (step.failure)
        std::rethrow_exception(step.failure);
      Require(step.stop || !step.selections.empty(),
              "hybrid singleton made no progress");
      for (const auto& selection : step.selections) {
        tokens.push_back(selection.token);
        lane.sampler->Accept(selection.token);
      }
      rounds += step.draft_rounds;
      drafts += step.draft_tokens;
      FeedAligned(a);
      if (step.stop) {
        Require(step.terminal_logprobs.has_value(),
                "hybrid singleton omitted the actual EOS");
        tokens.push_back(step.terminal_logprobs->selected.token);
        break;
      }
    }
    Require(rounds > 0 && drafts > 0,
            "hybrid singleton did not execute trained MTP heads");
    if (teacher_prefix)
      Require(tokens.size() == 16 &&
                  std::equal(tokens.begin(), tokens.end(), teacher.begin() + 4),
              "hybrid singleton differs from the independent teacher");
    return std::pair{std::move(tokens), rounds};
  };
  const auto first = alone(true);
  Restore(adapter, a, checkpoint, *transfer);
  *lane.sampler = checkpoint_sampler;
  const auto replay = alone(true);
  Require(first == replay, "hybrid MTP replay changed after cache restore");

  // The target teacher is greedy. A separate seeded replay checks the same
  // restored mixed-mode frontier without pretending sampled IDs are that
  // teacher, or requiring equality across different scheduling algorithms.
  auto config = lane.sampler->config();
  config.temperature = 0.7F;
  config.seed = 443;
  auto history = lane.prompt.tokens;
  history.insert(history.end(), teacher.begin(), teacher.begin() + 4);
  const gufo::sampling::SamplerState sampled_sampler(config, history);
  Restore(adapter, a, checkpoint, *transfer);
  *lane.sampler = sampled_sampler;
  const auto sampled = alone(false);
  const auto sampled_draw = lane.sampler->SaveDrawState();
  Restore(adapter, a, checkpoint, *transfer);
  *lane.sampler = sampled_sampler;
  const auto sampled_replay = alone(false);
  const auto replay_draw = lane.sampler->SaveDrawState();
  Require(sampled == sampled_replay && sampled_draw.rng == replay_draw.rng &&
              sampled_draw.pending == replay_draw.pending,
          "hybrid sampled MTP or RNG changed after cache restore");
  Require(Capture(adapter, b, *transfer).payloads == peer_checkpoint.payloads &&
              peer.guard.writes == peer_writes,
          "hybrid restore or singleton MTP changed its live peer");
  Restore(adapter, a, original_a, *transfer);
  Restore(adapter, b, original_b, *transfer);
  Restore(adapter, serial, original_control, *transfer);
  *lane.sampler = sampler_a;
  *peer.sampler = sampler_b;
  *control.sampler = sampler_control;
  auto result = j::Value::object();
  result["ordinary_advance_batch_calls"] = 4;
  result["first_anchor_mtp_bytes_match_serial_advance"] = true;
  result["singleton_mtp_rounds"] =
      static_cast<unsigned long long>(first.second);
  result["singleton_teacher_prefix_exact"] = true;
  result["mtp_cache_replay_exact"] = true;
  result["sampled_cache_rng_replay_exact"] = true;
  result["live_peer_bytes_unchanged"] = true;
  result["original_prefill_restored"] = true;
  return result;
}

void Run(e::TextModelRunner& runner,
         std::vector<std::unique_ptr<Instance>>& states, std::size_t maximum,
         bool batched) {
  for (;;) {
    std::vector<e::TextRunnerDecode> requests;
    std::vector<std::size_t> indices;
    for (std::size_t i = 0; i < states.size(); ++i)
      if (!states[i]->eos && states[i]->generated.size() < maximum) {
        requests.push_back({*states[i]->state,
                            maximum - states[i]->generated.size(),
                            *states[i]->sampler});
        indices.push_back(i);
      }
    if (requests.empty())
      break;
    std::vector<e::TextDecodeStep> steps;
    if (batched) {
      steps = runner.DecodeBatch(requests);
    } else {
      for (const auto& request : requests)
        steps.push_back(runner.DecodeStep(
            request.state.get(), request.max_tokens, request.sampler.get()));
    }
    Require(steps.size() == requests.size(), "batch result count changed");
    for (std::size_t i = 0; i < steps.size(); ++i) {
      const auto& step = steps[i];
      auto& state = *states[indices[i]];
      if (step.failure)
        std::rethrow_exception(step.failure);
      state.draft_rounds += step.draft_rounds;
      state.draft_tokens += step.draft_tokens;
      state.draft_accepted += step.draft_accepted_tokens;
      for (const auto& selection : step.selections) {
        state.generated.push_back(selection.token);
        state.sampler->Accept(selection.token);
      }
      if (step.execution_plan.kind == e::TextExecutionPlanKind::kBatched) {
        Require(step.execution_plan.physical_width >= 2 &&
                    step.execution_plan.physical_width <= requests.size(),
                "batch reported impossible physical width");
        ++state.batched_steps;
      }
      if (!step.selections.empty()) {
        const auto width =
            step.execution_plan.kind == e::TextExecutionPlanKind::kBatched
                ? step.execution_plan.physical_width
                : 1;
        Require(width >= 1 && width < state.width_steps.size(),
                "decode reported an invalid executed width");
        ++state.width_steps[width];
      }
      if (step.stop) {
        Require(step.terminal_logprobs.has_value(), "actual EOS ID is missing");
        state.generated.push_back(step.terminal_logprobs->selected.token);
        state.eos = true;
      } else {
        Require(!step.selections.empty(), "decode made no progress");
      }
    }
  }
}
j::Value Isolation(e::TextModelRunner& runner,
                   e::ComponentCacheResources& resources, Token eos) {
  const Case text{"isolation", {}, "Return a single digit.", std::nullopt};
  auto cancelled = Prepare(runner, resources, text, 4);
  auto peer = Prepare(runner, resources, text, 4);
  cancelled->state->SetStopAtEos(false);
  peer->state->SetStopAtEos(false);
  auto& first = dynamic_cast<granite::GraniteSlot&>(*cancelled->slot);
  auto& second = dynamic_cast<granite::GraniteSlot&>(*peer->slot);
  Require(first.stream == second.stream,
          "slots do not share actual execution stream");
  const auto first_position = first.position;
  const auto first_metadata = first.Metadata();
  const auto first_writes = cancelled->guard.writes;
  const auto second_position = second.position;
  cancelled->state->SetCancellationCheck([] { return true; });
  gufo::sampling::SamplingConfig filtered_config;
  filtered_config.temperature = 0.7F;
  filtered_config.seed = 443;
  filtered_config.logprobs = 1;
  *peer->sampler =
      gufo::sampling::SamplerState(filtered_config, peer->prompt.tokens);
  peer->sampler->DeferSample(7);
  auto expected_sampler = *peer->sampler;
  const auto expected_selection =
      runner.SelectNext(*peer->state, expected_sampler);
  const auto expected_draw = expected_sampler.SaveDrawState();
  const std::array<e::TextRunnerDecode, 2> requests{
      {{*cancelled->state, 1, *cancelled->sampler},
       {*peer->state, 8, *peer->sampler}}};
  const auto steps = runner.DecodeBatch(requests);
  Require(steps[0].failure && steps[0].selections.empty(),
          "cancelled row was executed");
  Require(!steps[1].failure && steps[1].selections.size() == 1,
          "cancelled row prevented a valid peer");
  const auto filtered_draw = peer->sampler->SaveDrawState();
  Require(steps[1].selections.front().token == expected_selection.token &&
              filtered_draw.rng == expected_draw.rng &&
              filtered_draw.pending == expected_draw.pending,
          "filtered singleton sampled more than its ordinary anchor");
  Require(first.position == first_position &&
              cancelled->guard.writes == first_writes,
          "cancelled state or mutation guard was touched");
  Require(second.position == second_position + 1, "valid peer did not advance");
  peer->sampler->Accept(steps[1].selections.front().token);
  cancelled->state->SetCancellationCheck([] { return false; });
  std::array<std::exception_ptr, 2> failures;
  const auto peer_token = runner.SelectNext(*peer->state, *peer->sampler).token;
  const auto before_bad_token = second.position;
  const std::array<e::TextRunnerAdvance, 2> advances{
      {{*cancelled->state, runner.VocabularySize(), &failures[0]},
       {*peer->state, peer_token, &failures[1]}}};
  runner.AdvanceBatch(advances);
  Require(failures[0] && !failures[1], "invalid token failure escaped its row");
  Require(first.position == first_position &&
              cancelled->guard.writes == first_writes,
          "invalid token touched state");
  Require(second.position == before_bad_token + 1,
          "valid token peer did not advance");
  peer->sampler->Accept(peer_token);
  failures = {};
  const std::array<e::TextRunnerAdvance, 2> duplicates{
      {{*cancelled->state, 0, &failures[0]},
       {*cancelled->state, 0, &failures[1]}}};
  runner.AdvanceBatch(duplicates);
  Require(failures[0] && failures[1] && first.position == first_position &&
              cancelled->guard.writes == first_writes,
          "duplicate requests were not refused before mutation");
  gufo::sampling::SamplingConfig stochastic;
  stochastic.temperature = 0.7F;
  stochastic.seed = 443;
  stochastic.logprobs = 1;
  gufo::sampling::SamplerState duplicate_sampler(stochastic,
                                                 cancelled->prompt.tokens);
  duplicate_sampler.DeferSample(7);
  const auto draw_before = duplicate_sampler.SaveDrawState();
  const auto before_duplicate_peer = second.position;
  const std::array<e::TextRunnerDecode, 3> duplicate_decodes{
      {{*cancelled->state, 1, duplicate_sampler},
       {*cancelled->state, 1, duplicate_sampler},
       {*peer->state, 8, *peer->sampler}}};
  const auto duplicate_steps = runner.DecodeBatch(duplicate_decodes);
  const auto draw_after = duplicate_sampler.SaveDrawState();
  Require(duplicate_steps[0].failure && duplicate_steps[1].failure &&
              duplicate_steps[0].selections.empty() &&
              duplicate_steps[1].selections.empty(),
          "duplicate decode states were selected");
  Require(draw_before.rng == draw_after.rng &&
              draw_before.pending == draw_after.pending,
          "duplicate decode consumed sampled RNG or deferred token");
  Require(first.position == first_position &&
              cancelled->guard.writes == first_writes,
          "duplicate decode touched state");
  Require(!duplicate_steps[2].failure &&
              duplicate_steps[2].selections.size() == 1 &&
              duplicate_steps[2].draft_rounds == 0 &&
              second.position == before_duplicate_peer + 1,
          "duplicate decode prevented an unaffected peer");
  peer->sampler->Accept(duplicate_steps[2].selections.front().token);
  const auto before_fallback_peer = second.position;
  const std::array<e::TextRunnerDecode, 9> fallback_duplicates{
      {{*cancelled->state, 1, duplicate_sampler},
       {*cancelled->state, 1, duplicate_sampler},
       {*cancelled->state, 1, duplicate_sampler},
       {*cancelled->state, 1, duplicate_sampler},
       {*cancelled->state, 1, duplicate_sampler},
       {*cancelled->state, 1, duplicate_sampler},
       {*cancelled->state, 1, duplicate_sampler},
       {*cancelled->state, 1, duplicate_sampler},
       {*peer->state, 1, *peer->sampler}}};
  const auto fallback_steps = runner.DecodeBatch(fallback_duplicates);
  const auto fallback_draw = duplicate_sampler.SaveDrawState();
  for (std::size_t i = 0; i < 8; ++i)
    Require(fallback_steps[i].failure && fallback_steps[i].selections.empty(),
            "serial fallback selected a duplicate state");
  Require(draw_before.rng == fallback_draw.rng &&
              draw_before.pending == fallback_draw.pending &&
              first.position == first_position &&
              cancelled->guard.writes == first_writes,
          "serial fallback mutated duplicate state or sampler");
  Require(!fallback_steps[8].failure &&
              fallback_steps[8].selections.size() == 1 &&
              second.position == before_fallback_peer + 1,
          "serial fallback lost the independent peer");
  peer->sampler->Accept(fallback_steps[8].selections.front().token);
  cancelled->state->SetStopAtEos(true);
  cancelled->sampler->DeferSample(eos);
  const auto before_eos_peer = second.position;
  const auto eos_steps = runner.DecodeBatch(requests);
  Require(eos_steps[0].stop && eos_steps[0].selections.empty() &&
              eos_steps[0].terminal_logprobs &&
              eos_steps[0].terminal_logprobs->selected.token == eos,
          "EOS row did not retain the actual terminal token");
  Require(first.position == first_position &&
              cancelled->guard.writes == first_writes &&
              first.Metadata() == first_metadata,
          "EOS row advanced or touched guards");
  Require(!eos_steps[1].failure && second.position == before_eos_peer + 1,
          "EOS row prevented a valid peer");
  auto result = j::Value::object();
  result["shared_stream"] = true;
  result["cancelled_row_untouched"] = true;
  result["filtered_singleton_preserves_single_selection_rng"] = true;
  result["invalid_token_isolation"] = true;
  result["duplicate_request_rejection"] = true;
  result["duplicate_decode_preserves_rng_and_pending"] = true;
  result["duplicate_fallback_preserves_rng_and_pending"] = true;
  result["eos_peer_isolation"] = true;
  return result;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 6 && argc != 7) {
    std::cerr << "usage: granite_batch_runner_probe MODEL_DIR MANIFEST "
                 "MAX_TOKENS WIDTH OUTPUT_JSON [MTP_0_OR_1]\n";
    return 2;
  }
  const std::filesystem::path output(argv[5]);
  if (std::filesystem::exists(output)) {
    std::cerr << "refusing existing output\n";
    return 2;
  }
  auto report = j::Value::object();
  report["schema"] = "granite.batch-runner-reference.v1";
  report["status"] = "running";
  report["correctness_probe_not_headline_timing"] = true;
  report["oracle"] =
      "serial native control plus independent teacher when reference_json is "
      "supplied";
  const auto save = [&] {
    if (!output.parent_path().empty())
      std::filesystem::create_directories(output.parent_path());
    std::ofstream file(output);
    file << report.dump() << '\n';
    Require(static_cast<bool>(file), "cannot write batch evidence");
  };
  try {
    const auto maximum = std::stoull(argv[3]);
    const auto width = std::stoull(argv[4]);
    const std::string mtp_flag = argc == 7 ? argv[6] : "0";
    Require(mtp_flag == "0" || mtp_flag == "1", "invalid MTP flag");
    const bool hybrid = mtp_flag == "1";
    Require(maximum && maximum <= 16384 && width >= 2 && width <= 8,
            "invalid batch probe dimensions");
    report["executable_sha256"] = gufo::crypto::Sha256FileHex(argv[0]);
    report["max_new_tokens"] = static_cast<unsigned long long>(maximum);
    report["temperature"] = 0;
    report["logprobs"] = 1;
    report["speculative"] = hybrid ? "hybrid-mtp" : "disabled";
    const auto manifest = granite::ReadJson(argv[2]);
    Require(manifest.is_array() && manifest.size(), "empty case manifest");
    const auto manifest_root = std::filesystem::path(argv[2]).parent_path();
    std::vector<Case> cases;
    for (std::size_t i = 0; i < width; ++i) {
      const auto& value = manifest.items()[i % manifest.size()];
      Case input{value.member_str("id"), value.member_str("image"),
                 value.member_str("prompt"), std::nullopt};
      if (input.image.is_relative())
        input.image = manifest_root / input.image;
      const auto reference = value.member_str("reference_json");
      if (!reference.empty()) {
        auto path = std::filesystem::path(reference);
        input.reference =
            granite::ReadJson(path.is_absolute() ? path : manifest_root / path);
      }
      cases.push_back(std::move(input));
    }
    const auto kind = granite::ReadModelKind(argv[1]);
    Require(!hybrid || kind == granite::ModelKind::kDocling2B,
            "hybrid MTP requires the trained Docling checkpoint");
    e::TextRunnerOptions options;
    options.model_path = argv[1];
    options.max_context = 32768;
    options.session_count = width;
    options.speculative.backend = hybrid ? e::TextSpeculativeBackend::kMtp
                                         : e::TextSpeculativeBackend::kDisabled;
    options.speculative.max_draft_tokens = 3;
    options.speculative.min_draft_tokens = 1;
    std::string error;
    auto runner = kind == granite::ModelKind::kDocling2B
                      ? granite::CreateDoclingRunner(options, &error)
                      : granite::CreateVisionRunner(options, &error);
    Require(static_cast<bool>(runner), error.c_str());
    report["model"] = std::string(granite::ModelId(kind));
    report["width"] = static_cast<unsigned long long>(width);
    report["max_context"] =
        static_cast<unsigned long long>(options.max_context);
    report["independent_teacher_cases"] = static_cast<unsigned long long>(
        std::count_if(cases.begin(), cases.end(), [](const Case& input) {
          return input.reference.has_value();
        }));
    const std::size_t gib = std::size_t{1} << 30U;
    c::ResourceLedger ledger({32 * gib, 32 * gib, gib, 32 * gib});
    auto resources =
        runner->CreateComponentCacheResourcesForSessions(ledger, 0, width);
    std::vector<std::unique_ptr<Instance>> serial, batched;
    // Keep both groups alive until comparison, avoiding allocator address
    // reuse between control and candidate on the deployed host.
    for (const auto& input : cases)
      serial.push_back(Prepare(*runner, *resources, input, maximum));
    for (const auto& input : cases)
      batched.push_back(Prepare(*runner, *resources, input, maximum));
    if (hybrid) {
      Require(maximum >= 32 && cases.front().reference.has_value(),
              "hybrid probe needs >=32 tokens and an independent teacher");
      report["transition"] =
          HybridTransition(*runner, *resources, *serial[0], *batched[0],
                           *batched[1], *cases.front().reference);
    }
    auto begin = std::chrono::steady_clock::now();
    Run(*runner, serial, maximum, false);
    report["instrumented_seconds_serial"] = Seconds(begin);
    begin = std::chrono::steady_clock::now();
    Run(*runner, batched, maximum, true);
    report["instrumented_seconds_batched"] = Seconds(begin);
    auto outcomes = j::Value::array();
    bool complete_match = true;
    bool reached_eos = true;
    for (std::size_t i = 0; i < cases.size(); ++i) {
      auto item = j::Value::object();
      const auto matched =
          serial[i]->generated == batched[i]->generated &&
          serial[i]->prompt.tokens == batched[i]->prompt.tokens;
      item["id"] = cases[i].id;
      item["serial_ids"] = Array(serial[i]->generated);
      item["batched_ids"] = Array(batched[i]->generated);
      item["input_ids"] = Array(batched[i]->prompt.tokens);
      item["serial_finish"] = serial[i]->eos ? "eos" : "length";
      item["batched_finish"] = batched[i]->eos ? "eos" : "length";
      item["serial_match"] = matched;
      item["batched_steps"] =
          static_cast<unsigned long long>(batched[i]->batched_steps);
      item["draft_rounds"] =
          static_cast<unsigned long long>(batched[i]->draft_rounds);
      item["draft_tokens"] =
          static_cast<unsigned long long>(batched[i]->draft_tokens);
      item["draft_accepted_tokens"] =
          static_cast<unsigned long long>(batched[i]->draft_accepted);
      const auto widths = [](const Instance& state) {
        auto counts = j::Value::object();
        for (std::size_t width = 1; width < state.width_steps.size(); ++width)
          counts[std::to_string(width)] =
              static_cast<unsigned long long>(state.width_steps[width]);
        return counts;
      };
      item["physical_width_steps"] = widths(*batched[i]);
      item["serial_width_steps"] = widths(*serial[i]);
      if (cases[i].reference) {
        const auto teacher = Ids(*cases[i].reference, "generated_ids");
        const auto teacher_match =
            batched[i]->generated == teacher &&
            batched[i]->prompt.tokens == Ids(*cases[i].reference, "input_ids");
        item["teacher_match"] = teacher_match;
        const auto teacher_prefix =
            batched[i]->generated.size() <= teacher.size() &&
            std::equal(batched[i]->generated.begin(),
                       batched[i]->generated.end(), teacher.begin()) &&
            batched[i]->prompt.tokens == Ids(*cases[i].reference, "input_ids");
        item["teacher_prefix_match"] = teacher_prefix;
        complete_match = complete_match &&
                         (batched[i]->eos ? teacher_match : teacher_prefix);
      }
      complete_match = complete_match && matched;
      reached_eos = reached_eos && serial[i]->eos && batched[i]->eos;
      outcomes.push_back(std::move(item));
    }
    report["cases"] = std::move(outcomes);
    const auto config =
        granite::ReadJson(std::filesystem::path(argv[1]) / "config.json");
    const auto* text = config.find("text_config");
    Require(text != nullptr, "model text configuration is missing");
    report["isolation"] =
        Isolation(*runner, *resources,
                  static_cast<Token>(text->member_size("eos_token_id")));
    report["status"] =
        complete_match ? (reached_eos ? "pass" : "prefix_only") : "mismatch";
    save();
    std::cout << "batch correctness: " << report.member_str("status") << '\n';
    return complete_match ? 0 : 1;
  } catch (const std::exception& failure) {
    report["status"] = "failed";
    report["error"] = failure.what();
    save();
    std::cerr << failure.what() << '\n';
    return 1;
  }
}
