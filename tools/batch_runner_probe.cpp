// Production-runner correctness probe. Logprobs retain the actual EOS ID;
// its instrumented timings are not headline serving benchmarks.
#include <algorithm>
#include <array>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <gufo/ext/adapter.hpp>
#include <gufo/ext/crypto.hpp>
#include <gufo/ext/families/qwen/vision/prompt.hpp>
#include <gufo/ext/json.hpp>
#include <gufo/ext/ledger.hpp>
#include <gufo/ext/sampling.hpp>
#include <iostream>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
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
  const auto first_writes = cancelled->guard.writes;
  const auto second_position = second.position;
  cancelled->state->SetCancellationCheck([] { return true; });
  const std::array<e::TextRunnerDecode, 2> requests{
      {{*cancelled->state, 1, *cancelled->sampler},
       {*peer->state, 1, *peer->sampler}}};
  const auto steps = runner.DecodeBatch(requests);
  Require(steps[0].failure && steps[0].selections.empty(),
          "cancelled row was executed");
  Require(!steps[1].failure && steps[1].selections.size() == 1,
          "cancelled row prevented a valid peer");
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
       {*peer->state, 1, *peer->sampler}}};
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
              second.position == before_duplicate_peer + 1,
          "duplicate decode prevented an unaffected peer");
  peer->sampler->Accept(duplicate_steps[2].selections.front().token);
  const auto before_fallback_peer = second.position;
  const std::array<e::TextRunnerDecode, 5> fallback_duplicates{
      {{*cancelled->state, 1, duplicate_sampler},
       {*cancelled->state, 1, duplicate_sampler},
       {*cancelled->state, 1, duplicate_sampler},
       {*cancelled->state, 1, duplicate_sampler},
       {*peer->state, 1, *peer->sampler}}};
  const auto fallback_steps = runner.DecodeBatch(fallback_duplicates);
  const auto fallback_draw = duplicate_sampler.SaveDrawState();
  for (std::size_t i = 0; i < 4; ++i)
    Require(fallback_steps[i].failure && fallback_steps[i].selections.empty(),
            "serial fallback selected a duplicate state");
  Require(draw_before.rng == fallback_draw.rng &&
              draw_before.pending == fallback_draw.pending &&
              first.position == first_position &&
              cancelled->guard.writes == first_writes,
          "serial fallback mutated duplicate state or sampler");
  Require(!fallback_steps[4].failure &&
              fallback_steps[4].selections.size() == 1 &&
              second.position == before_fallback_peer + 1,
          "serial fallback lost the independent peer");
  peer->sampler->Accept(fallback_steps[4].selections.front().token);
  cancelled->state->SetStopAtEos(true);
  cancelled->sampler->DeferSample(eos);
  const auto before_eos_peer = second.position;
  const auto eos_steps = runner.DecodeBatch(requests);
  Require(eos_steps[0].stop && eos_steps[0].selections.empty() &&
              eos_steps[0].terminal_logprobs &&
              eos_steps[0].terminal_logprobs->selected.token == eos,
          "EOS row did not retain the actual terminal token");
  Require(first.position == first_position &&
              cancelled->guard.writes == first_writes,
          "EOS row advanced or touched guards");
  Require(!eos_steps[1].failure && second.position == before_eos_peer + 1,
          "EOS row prevented a valid peer");
  auto result = j::Value::object();
  result["shared_stream"] = true;
  result["cancelled_row_untouched"] = true;
  result["invalid_token_isolation"] = true;
  result["duplicate_request_rejection"] = true;
  result["duplicate_decode_preserves_rng_and_pending"] = true;
  result["duplicate_fallback_preserves_rng_and_pending"] = true;
  result["eos_peer_isolation"] = true;
  return result;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc != 6) {
    std::cerr << "usage: granite_batch_runner_probe MODEL_DIR MANIFEST "
                 "MAX_TOKENS WIDTH OUTPUT_JSON\n";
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
    Require(maximum && maximum <= 16384 && width >= 2 && width <= 8,
            "invalid batch probe dimensions");
    report["executable_sha256"] = gufo::crypto::Sha256FileHex(argv[0]);
    report["max_new_tokens"] = static_cast<unsigned long long>(maximum);
    report["temperature"] = 0;
    report["logprobs"] = 1;
    report["speculative"] = "disabled";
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
    e::TextRunnerOptions options;
    options.model_path = argv[1];
    options.max_context = 32768;
    options.session_count = width;
    options.speculative.backend = e::TextSpeculativeBackend::kDisabled;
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
