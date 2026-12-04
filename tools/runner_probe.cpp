// Exercise the production Gufo runner, prompt preparation and state binding.
// Token IDs (including the actual sampled EOS) are retained for independent
// batch-1 reference comparison. This logprobs-enabled tool is a correctness
// probe, not the headline performance harness.
#include <chrono>
#include <filesystem>
#include <fstream>
#include <gufo/ext/adapter.hpp>
#include <gufo/ext/families/qwen/vision/prompt.hpp>
#include <gufo/ext/json.hpp>
#include <gufo/ext/ledger.hpp>
#include <gufo/ext/sampling.hpp>
#include <iostream>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "granite/model_files.hpp"
#include "granite/runner.hpp"

namespace {
namespace e = gufo::ext;
namespace j = gufo::json;
namespace c = gufo::cache;
struct Guard final : c::MutationGuard {
  void BeforeOverwrite(c::ComponentId, c::Rows, c::Rows) override {}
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
}  // namespace

int main(int argc, char** argv) {
  if (argc != 7) {
    std::cerr << "usage: granite_runner_probe MODEL_DIR IMAGE PROMPT "
                 "MAX_TOKENS MTP_0_OR_1 OUTPUT_JSON\n";
    return 2;
  }
  const std::filesystem::path output(argv[6]);
  if (std::filesystem::exists(output)) {
    std::cerr << "refusing existing output: " << output << '\n';
    return 2;
  }
  auto report = j::Value::object();
  report["schema"] = "granite.runner-reference.v1";
  report["status"] = "running";
  report["logprobs_enabled_for_actual_eos_id"] = true;
  const auto save = [&] {
    if (!output.parent_path().empty())
      std::filesystem::create_directories(output.parent_path());
    std::ofstream file(output);
    if (!file)
      throw std::runtime_error("cannot create correctness evidence");
    file << report.dump() << '\n';
  };
  try {
    const auto kind = granite::ReadModelKind(argv[1]);
    const auto maximum = std::stoull(argv[4]);
    const std::string mtp_flag(argv[5]);
    if (!maximum || maximum > 131072 || (mtp_flag != "0" && mtp_flag != "1"))
      throw std::invalid_argument("invalid generation dimensions");
    e::TextRunnerOptions options;
    options.model_path = argv[1];
    options.max_context = 32768;
    options.session_count = 1;
    options.speculative.backend = mtp_flag == "1"
                                      ? e::TextSpeculativeBackend::kMtp
                                      : e::TextSpeculativeBackend::kDisabled;
    options.speculative.max_draft_tokens = 3;
    options.speculative.min_draft_tokens = 1;
    report["mtp"] = mtp_flag == "1";
    report["model"] = std::string(granite::ModelId(kind));
    report["max_new_tokens"] = static_cast<unsigned long long>(maximum);
    const auto load_begin = std::chrono::steady_clock::now();
    std::string error;
    auto runner = kind == granite::ModelKind::kDocling2B
                      ? granite::CreateDoclingRunner(options, &error)
                      : granite::CreateVisionRunner(options, &error);
    if (!runner)
      throw std::runtime_error(error);
    report["seconds_load"] = Seconds(load_begin);
    auto encoded = std::make_shared<const std::vector<std::uint8_t>>(
        gufo::core::ReadImageFile(argv[2]));
    e::ChatRequest request;
    request.messages.emplace_back(e::ChatRole::kUser, argv[3]);
    request.messages.back().images.push_back({0, encoded});
    const auto prepare_begin = std::chrono::steady_clock::now();
    auto prepared = runner->PreparePrompt(request);
    if (!prepared)
      throw std::runtime_error("runner refused prompt");
    report["seconds_prepare"] = Seconds(prepare_begin);
    report["input_ids"] = Array(prepared->tokens);
    const auto pass_tokens = runner->Descriptor().scheduling.pass_tokens;
    report["prefill_pass_tokens"] =
        static_cast<unsigned long long>(pass_tokens);
    if (prepared->tokens.size() + maximum > options.max_context)
      throw std::invalid_argument(
          "probe context cannot fit requested generation");
    const std::size_t gib = std::size_t{1} << 30U;
    c::ResourceLedger ledger({8 * gib, 8 * gib, gib, 8 * gib});
    auto resources = runner->CreateComponentCacheResources(ledger, 0);
    Guard guard;
    auto slot = resources->adapter->CreateSlot(guard);
    auto state = runner->BindComponentState(*resources->adapter, *slot);
    runner->SetPromptContext(*state, prepared->context);
    state->SetPrefillPromptEnd(prepared->tokens.size());
    const auto prefill_begin = std::chrono::steady_clock::now();
    std::size_t offset = 0;
    while (offset < prepared->tokens.size()) {
      const auto step =
          runner->Prefill(*state, prepared->tokens, offset, pass_tokens);
      if (!step.consumed_tokens || step.interrupted)
        throw std::runtime_error("prefill did not complete");
      offset += step.consumed_tokens;
    }
    report["seconds_prefill"] = Seconds(prefill_begin);
    gufo::sampling::SamplingConfig sampling;
    sampling.temperature = 0;
    sampling.seed = 0;
    sampling.logprobs = 1;
    gufo::sampling::SamplerState sampler(sampling, prepared->tokens);
    std::vector<e::TextRunnerToken> generated;
    std::size_t drafts = 0, accepted = 0;
    bool eos = false;
    const auto decode_begin = std::chrono::steady_clock::now();
    while (generated.size() < maximum) {
      const auto step =
          runner->DecodeStep(*state, maximum - generated.size(), sampler);
      for (const auto& selection : step.selections) {
        generated.push_back(selection.token);
        sampler.Accept(selection.token);
      }
      drafts += step.draft_tokens;
      accepted += step.draft_accepted_tokens;
      if (step.stop) {
        if (!step.terminal_logprobs)
          throw std::runtime_error(
              "terminal selection omitted the actual EOS token ID");
        generated.push_back(step.terminal_logprobs->selected.token);
        eos = true;
        break;
      }
      if (step.selections.empty())
        throw std::runtime_error("decode made no progress");
    }
    report["seconds_decode"] = Seconds(decode_begin);
    report["generated_ids"] = Array(generated);
    report["decoded_with_special_tokens"] = runner->Decode(generated);
    report["finish"] = eos ? "eos" : "length";
    report["draft_tokens"] = static_cast<unsigned long long>(drafts);
    report["draft_accepted_tokens"] = static_cast<unsigned long long>(accepted);
    report["status"] = "complete";
    save();
    return 0;
  } catch (const std::exception& failure) {
    report["status"] = "failed";
    report["error"] = failure.what();
    save();
    std::cerr << failure.what() << '\n';
    return 1;
  }
}
