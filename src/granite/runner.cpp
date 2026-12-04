#include "runner.hpp"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <gufo/ext/component_cache_resources.hpp>
#include <gufo/ext/crypto.hpp>
#include <gufo/ext/experimental/admission_query.hpp>
#include <gufo/ext/families/qwen/vision/prompt.hpp>
#include <gufo/ext/host_budget.hpp>
#include <gufo/ext/sampling.hpp>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <utility>

#include "image.hpp"
#include "model_files.hpp"
#include "native_ops.hpp"
#include "session.hpp"
#include "tokenizer.hpp"
#include "vision.hpp"

namespace granite {
namespace e = gufo::ext;
namespace s = gufo::sampling;
namespace {

constexpr std::size_t kMtpPrefillRows = 256;
constexpr std::size_t kMaxBatchWidth = 8;
using Token = e::TextRunnerToken;

TextConfig Config(const ModelFiles& files) {
  TextConfig result;
  const auto* text = files.config().find("text_config");
  result.hidden = text->member_size("hidden_size");
  result.intermediate = text->member_size("intermediate_size");
  result.layers = text->member_size("num_hidden_layers");
  result.query_heads = text->member_size("num_attention_heads");
  result.key_heads = text->member_size("num_key_value_heads");
  result.head_dim = result.hidden / result.query_heads;
  result.vocabulary = text->member_size("vocab_size");
  result.epsilon = text->member_double("rms_norm_eps", 1e-5);
  result.embedding_scale = text->member_double("embedding_multiplier", 12);
  result.residual_scale = text->member_double("residual_multiplier", .22);
  result.attention_scale =
      text->member_double("attention_multiplier", 1.0 / result.head_dim);
  result.logits_divisor = text->member_double("logits_scaling", 1);
  const auto* rope = text->find("rope_parameters");
  result.rope_theta =
      rope ? rope->member_double("rope_theta", 10000000) : 10000000;
  if (files.kind() == ModelKind::kVision4B) {
    result.tensor_prefix = "model.language_model";
    result.output_head_key = result.tensor_prefix + ".embed_tokens.weight";
  } else {
    // The pinned checkpoint publishes both names for the tied table. Verify
    // all bytes before sharing its device allocation rather than assuming a
    // checkpoint with contradictory tied tensors has defined load semantics.
    const auto embedding =
        files.Find(result.tensor_prefix + ".embed_tokens.weight");
    const auto head = files.Find(result.output_head_key);
    if (embedding.bytes.size() != head.bytes.size() ||
        !std::equal(embedding.bytes.begin(), embedding.bytes.end(),
                    head.bytes.begin()))
      throw std::invalid_argument(
          "Granite Docling tied embedding/head tensors disagree");
    result.output_head_key = result.tensor_prefix + ".embed_tokens.weight";
  }
  return result;
}

std::vector<Token> CheckedTokens(const std::vector<std::int32_t>& ids) {
  std::vector<Token> result;
  result.reserve(ids.size());
  for (const auto id : ids) {
    if (id < 0)
      throw std::invalid_argument("negative Granite token ID");
    result.push_back(static_cast<Token>(id));
  }
  return result;
}

struct PromptImage {
  PreparedImage image;
  std::vector<std::size_t> positions;
};
struct ImageContext final : e::TextPromptContext {
  std::vector<PromptImage> images;
};

struct RunnerState final : e::TextRunnerState {
  explicit RunnerState(GraniteSlot& value, GraniteAdapter& owner)
      : slot(value), adapter(owner) {}
  void Invalidate() noexcept override {
    if (!adapter.Invalidate(slot))
      std::fprintf(
          stderr,
          "Granite state invalidation failed: device work did not settle\n");
  }
  std::shared_ptr<gufo::mem::StateAccount> state_account() const override {
    return slot.Account();
  }
  void SetCancellationCheck(const CancellationCheck& check) override {
    cancelled = check;
  }
  e::TextRunnerMeasuredResources MeasuredResources() const noexcept override {
    std::size_t visual = 0;
    if (input)
      for (const auto& image : input->images)
        visual += image.image.pixels.size() * sizeof(float);
    for (const auto& image : encoded)
      if (image)
        visual += image->ResidentBytes();
    return {.per_request_state_bytes = slot.memory->allocated_bytes() + visual};
  }
  GraniteSlot& slot;
  GraniteAdapter& adapter;
  CancellationCheck cancelled;
  std::shared_ptr<const ImageContext> input;
  std::vector<std::shared_ptr<const VisionEmbeddings>> encoded;
};
RunnerState& State(e::TextRunnerState& state) {
  return dynamic_cast<RunnerState&>(state);
}
const RunnerState& State(const e::TextRunnerState& state) {
  return dynamic_cast<const RunnerState&>(state);
}

class Runner final : public e::HipTextModelRunner {
public:
  Runner(const e::TextRunnerOptions& options, ModelKind expected)
      : files_(std::make_shared<ModelFiles>(options.model_path)),
        tokenizer_(options.model_path),
        text_(files_->Lookup(), Config(*files_)),
        vision_(files_->Lookup(), files_->kind() == ModelKind::kDocling2B
                                      ? VisionConfig::Docling()
                                      : VisionConfig::Vision()) {
    if (files_->kind() != expected)
      throw std::invalid_argument(
          "Granite provider does not match model directory");
    if (options.enable_yarn)
      throw std::invalid_argument(
          "Granite document models do not implement YaRN");
    const auto* config = files_->config().find("text_config");
    const auto native_context = config->member_size("max_position_embeddings");
    context_ = options.max_context ? options.max_context : native_context;
    if (!context_ || context_ > native_context)
      throw std::invalid_argument(
          "Granite context exceeds the model's trained configuration");
    if (tokenizer_.VocabularySize() != text_.config().vocabulary)
      throw std::invalid_argument(
          "Granite tokenizer vocabulary differs from checkpoint");
    const auto backend = options.speculative.backend;
    if (backend != e::TextSpeculativeBackend::kDisabled &&
        backend != e::TextSpeculativeBackend::kMtp)
      throw std::invalid_argument(
          "Granite supports its checkpoint MTP heads only");
    if (backend == e::TextSpeculativeBackend::kMtp) {
      if (files_->kind() != ModelKind::kDocling2B)
        throw std::invalid_argument(
            "Granite Vision checkpoint has no trained MTP heads");
      max_draft_ =
          std::min<std::size_t>(options.speculative.max_draft_tokens, 3);
      min_draft_ = options.speculative.min_draft_tokens;
      if (!max_draft_ || !min_draft_ || min_draft_ > max_draft_)
        throw std::invalid_argument(
            "Granite MTP requires a draft range within one to three tokens");
      mtp_ = std::make_unique<MtpDecoder>(files_->Lookup(), text_, max_draft_);
    }
    layout_ = std::make_shared<SessionLayout>(text_.config(), context_,
                                              mtp_ ? mtp_->heads() : 0);
    const auto material = std::string("granite-bf16-whole-prompt-v1\n") +
                          files_->Identity() +
                          "\ncontext=" + std::to_string(context_) +
                          "\nmtp=" + std::to_string(layout_->heads) +
                          "\npreprocess=torchvision-v1\n";
    identity_.assign(material.begin(), material.end());
    image_token_ = tokenizer_.TokenId("<image>");
    device_tokens_.Resize((kMtpPrefillRows + 8) * sizeof(Token));
    device_argmax_.Resize(sizeof(Token));
    host_logits_.resize(text_.config().vocabulary);
  }

  e::TextRunnerDescriptor Descriptor() const override {
    s::TextSamplingValues greedy;
    greedy.temperature = 0.F;
    return {
        .model_id = std::string(ModelId(files_->kind())),
        .state_abi = "granite-bf16-whole-prompt-v1",
        .max_context = static_cast<std::uint32_t>(context_),
        .capabilities = {.supports_vision = true,
                         .incremental_prefill = false,
                         .final_token_advance_required = true,
                         .incremental_text_is_exact = true,
                         .multi_token_decode = mtp_ != nullptr,
                         // Peers consume ordinary shared target anchors;
                         // only a lone request takes the trained MTP burst.
                         // DecodeBatch carries each actual cohort width,
                         // including rows removed by EOS or cancellation.
                         .batched_multi_token_decode = mtp_ != nullptr,
                         .batched_multi_token_decode_max_width =
                             mtp_ ? kMaxBatchWidth : 0,
                         .prefill_alignment = context_},
        .sampling_defaults = s::TextSamplingDefaults{greedy, greedy, greedy},
        .scheduling = {context_, 1, 1}};
  }
  e::TextRunnerResourceClaim ResourceClaim() const override {
    const auto state =
        layout_->declaration.Bytes(gufo::mem::StateBytes::kPages);
    const auto demand =
        gufo::mem::DemandMapped()
            ? layout_->declaration.ContextBytes(gufo::mem::StateBytes::kPages)
            : 0;
    const bool docling = files_->kind() == ModelKind::kDocling2B;
    const auto streams = docling ? 4U : 8U;
    const auto hidden = text_.config().hidden;
    // Include both immutable image features and CPU preprocessed pixels.
    // Docling emits 256 tokens per tile. Vision always keeps 144 overview
    // tokens even when unpadding removes nearly all other image positions.
    const auto pixels_per_token = docling ? 512U * 512U * 3U * 4U / 256U
                                          : 11U * 384U * 384U * 3U * 4U / 144U;
    const auto visual = context_ * (hidden * 2 * streams + pixels_per_token);
    const auto verification_rows =
        std::min(context_, mtp_ ? max_draft_ + 1 : 1);
    const auto logit_rows = std::max(verification_rows, kMaxBatchWidth);
    // These are independently owned, retained allocations. Serial execution
    // does not permit taking their maximum as though they shared an arena.
    const auto scratch =
        text_.ScratchBytesForRows(std::max(context_, logit_rows), context_ + 8,
                                  logit_rows, verification_rows) +
        (mtp_ ? mtp_->ScratchBytesForRows(std::min(context_, kMtpPrefillRows),
                                          context_ + 8)
              : 0) +
        vision_.ScratchBytesForTiles(docling ? 55 : 11) +
        context_ * hidden * 2 * (docling ? 3 : 8) + context_ * sizeof(Token) +
        sizeof(Token) + host_logits_.size() * sizeof(float);
    const auto memory = gufo::hip::QueryAdmissionMemory();
    const std::optional<std::size_t> capacity =
        memory ? std::optional<std::size_t>(memory->free_bytes) : std::nullopt;
    return {
        .resident_weights_bytes = text_.ResidentBytes() +
                                  vision_.ResidentBytes() +
                                  (mtp_ ? mtp_->ResidentBytes() : 0),
        .state_capacity_bytes = capacity,
        .per_request_state_bytes = state + visual,
        .temporary_scratch_bytes = scratch,
        .retained_snapshot_capacity_bytes = std::size_t{1} << 30U,
        .retained_snapshot_ceiling_bytes = std::size_t{8} << 30U,
        .requires_device_runtime_lock = true,
        .prompt_state_bytes_per_token =
            layout_->RowBytes() * 2 * (text_.config().layers + layout_->heads),
        .demand_mapped_state_bytes = demand};
  }
  std::vector<e::TextExecutionPlan> SupportedPlans() const override {
    std::vector<e::TextExecutionPlan> plans{
        {e::TextExecutionPlanKind::kSerial, 1}};
    for (std::size_t width = 2; width <= kMaxBatchWidth; ++width)
      plans.push_back({e::TextExecutionPlanKind::kBatched, width});
    return plans;
  }
  std::shared_ptr<const s::ConstraintVocabulary> BuildConstraintVocabulary()
      const override {
    return std::make_shared<s::ConstraintVocabulary>(
        tokenizer_.VocabularySize(), [&](std::uint32_t id) {
          return s::ConstraintVocabulary::Piece{tokenizer_.Pieces().at(id),
                                                tokenizer_.IsStop(id)};
        });
  }
  std::uint32_t VocabularySize() const override {
    return tokenizer_.VocabularySize();
  }
  std::vector<Token> Tokenize(std::string_view text) const override {
    return CheckedTokens(tokenizer_.Encode(text, false));
  }
  std::optional<std::vector<Token>> RenderAndTokenize(
      const e::ChatRequest& request) const override {
    auto prepared = PreparePrompt(request);
    return std::move(prepared->tokens);
  }
  std::optional<std::string> RenderPrompt(
      const e::ChatRequest& request) const override {
    return tokenizer_.RenderChat(request);
  }
  e::InitialOutputState InitialOutputState(
      const e::ChatRequest&) const override {
    return e::InitialOutputState::kText;
  }
  std::string Decode(std::span<const Token> tokens) const override {
    std::vector<std::int32_t> ids(tokens.begin(), tokens.end());
    return tokenizer_.Decode(ids, false);
  }

  std::optional<e::TextPreparedPrompt> PreparePrompt(
      const e::ChatRequest& request) const override {
    if (!request.tools.empty())
      throw std::invalid_argument(
          "Granite document providers do not advertise tool calling");
    auto context = std::make_shared<ImageContext>();
    std::vector<std::string> expansions;
    std::vector<std::array<std::uint8_t, 32>> image_hashes;
    for (const auto& message : request.messages) {
      for (const auto& input : message.images) {
        if (!input.bytes)
          throw std::invalid_argument("missing Granite image bytes");
        // Gufo's shared bounded codec is exposed through the public family
        // facade in API 0.3.65; no Qwen image preprocessing is used here.
        const auto image = gufo::core::DecodeImage(*input.bytes);
        const RgbImage rgb{image.width, image.height, image.pixels};
        auto prepared = files_->kind() == ModelKind::kDocling2B
                            ? PrepareDoclingImage(rgb)
                            : PrepareVisionImage(rgb);
        expansions.push_back(prepared.prompt_expansion);
        gufo::crypto::Sha256Hasher digest;
        const auto geometry = std::to_string(image.width) + "x" +
                              std::to_string(image.height) + "\n";
        digest.Update(
            std::span(reinterpret_cast<const std::uint8_t*>(geometry.data()),
                      geometry.size()));
        digest.Update(image.pixels);
        image_hashes.push_back(digest.Finish());
        context->images.push_back({std::move(prepared), {}});
      }
    }
    const auto rendered = tokenizer_.RenderChat(request, expansions);
    auto tokens = CheckedTokens(tokenizer_.Encode(rendered, false));
    if (tokens.empty() || tokens.size() > context_)
      throw std::invalid_argument(
          "Granite prompt does not fit configured context");
    std::vector<std::size_t> image_positions;
    for (std::size_t i = 0; i < tokens.size(); ++i)
      if (tokens[i] == static_cast<Token>(image_token_))
        image_positions.push_back(i);
    std::size_t consumed = 0;
    gufo::crypto::Sha256Hasher digest;
    for (std::size_t i = 0; i < context->images.size(); ++i) {
      auto& image = context->images[i];
      const auto count = image.image.ImageTokenCount();
      if (count > image_positions.size() - consumed)
        throw std::invalid_argument(
            "Granite processor image-token count mismatch");
      image.positions.assign(image_positions.begin() + consumed,
                             image_positions.begin() + consumed + count);
      const auto previous =
          i ? digest.Digest() : std::array<std::uint8_t, 32>{};
      context->cache_prefixes.push_back(
          {image.positions.front(),
           i ? std::vector<std::uint8_t>(previous.begin(), previous.end())
             : std::vector<std::uint8_t>{}});
      digest.Update(image_hashes[i]);
      const auto placement = std::to_string(image.positions.front()) + ":" +
                             std::to_string(count) + "\n";
      digest.Update(
          std::span(reinterpret_cast<const std::uint8_t*>(placement.data()),
                    placement.size()));
      consumed += count;
    }
    if (consumed != image_positions.size())
      throw std::invalid_argument("unbound image token in Granite prompt");
    if (!context->images.empty()) {
      const auto complete = digest.Finish();
      context->cache_identity.assign(complete.begin(), complete.end());
    }
    return e::TextPreparedPrompt{std::move(tokens), context};
  }

  void SetPromptContext(
      e::TextRunnerState& value,
      std::shared_ptr<const e::TextPromptContext> context) const override {
    auto& state = State(value);
    auto image = std::dynamic_pointer_cast<const ImageContext>(context);
    if (context && !image)
      throw std::invalid_argument("invalid Granite prompt context");
    state.input = std::move(image);
    state.encoded.clear();
    if (state.input)
      state.encoded.resize(state.input->images.size());
  }
  std::unique_ptr<e::ComponentCacheResources> CreateComponentCacheResources(
      gufo::cache::ResourceLedger& ledger, std::size_t) const override {
    return Resources(ledger, 1);
  }
  std::unique_ptr<e::ComponentCacheResources>
  CreateComponentCacheResourcesForSessions(
      gufo::cache::ResourceLedger& ledger, std::size_t,
      std::size_t sessions) const override {
    return Resources(ledger, sessions);
  }
  std::unique_ptr<e::TextRunnerState> BindComponentState(
      gufo::cache::Adapter& adapter, gufo::cache::Slot& slot) const override {
    return std::make_unique<RunnerState>(
        dynamic_cast<GraniteSlot&>(slot),
        dynamic_cast<GraniteAdapter&>(adapter));
  }
  void ReconcileComponentState(e::TextRunnerState& value,
                               std::size_t position) const override {
    if (State(value).slot.position != position)
      throw std::logic_error("Granite restored checkpoint frontier mismatch");
  }
  bool HasDecodeFrontier(const e::TextRunnerState& value) const override {
    return State(value).slot.logits_ready;
  }
  bool CanContinue(const e::TextRunnerState& value,
                   std::size_t prompt_tokens) const override {
    const auto& slot = State(value).slot;
    // A generated/live frontier may bypass prompt alignment in the host.
    // Only the original whole-prompt snapshot has the exact cold arithmetic;
    // a longer or edited request must let Gufo acquire a fresh state.
    return slot.logits_ready && slot.position == slot.prompt_tokens &&
           prompt_tokens == slot.prompt_tokens;
  }
  std::size_t CheckpointPosition(
      const e::TextRunnerState& value) const override {
    return State(value).slot.position;
  }

  e::TextPrefillStep Prefill(e::TextRunnerState& value,
                             std::span<const Token> prompt, std::size_t offset,
                             std::size_t budget) const override {
    auto& state = State(value);
    auto& slot = state.slot;
    if (offset != slot.position || offset >= prompt.size() || !budget)
      throw std::invalid_argument("invalid Granite prefill frontier or budget");
    // The pinned teacher changes its arithmetic dispatch when a prompt is
    // split. Native Gufo capabilities request whole prompts and permit only
    // complete-prompt retry checkpoints; reject a caller that violates that
    // contract rather than silently producing a different numerical history.
    if (offset || budget < prompt.size())
      throw std::invalid_argument("Granite requires a whole-prompt prefill");
    if (state.cancelled && state.cancelled())
      throw std::runtime_error("generation cancelled");
    const auto count = prompt.size();
    std::lock_guard lock(execution_mutex_);
    slot.GuardExecution(offset > 8 ? offset - 8 : 0,
                        offset + count + (mtp_ ? 3 : 0));
    const auto hidden_bytes = text_.config().hidden * 2;
    UploadTokens(prompt.subspan(offset, count), slot.stream);
    const auto* embeddings =
        text_.Embed(static_cast<const Token*>(device_tokens_.data()), count,
                    false, slot.stream);
    const auto additions =
        Images(state, offset, count, const_cast<void*>(embeddings));
    const auto output =
        text_.Forward(embeddings, count, offset, slot.TargetKv(), additions,
                      false, slot.stream);
    SaveFrontier(slot, output, count - 1);
    if (mtp_) {
      // Draft prefill may be chunked independently: it proposes tokens, while
      // the unchanged target distribution verifies every accepted proposal.
      // Bound the explicit draft causal mask without splitting the target.
      // The final target hidden remains pending until its next token is known.
      for (std::size_t first = 0; first + 1 < count;) {
        const auto shifted = std::min(kMtpPrefillRows, count - first - 1);
        UploadTokens(prompt.subspan(first + 1, shifted), slot.stream);
        (void)mtp_->Commit(
            static_cast<const Token*>(device_tokens_.data()),
            static_cast<const std::byte*>(output.normalized_hidden) +
                first * hidden_bytes,
            shifted, slot.mtp, slot.stream);
        slot.mtp_feed_position += shifted;
        first += shifted;
      }
    }
    native::Check(hipStreamSynchronize(slot.stream), "finish Granite prefill");
    slot.position += count;
    slot.prompt_tokens = count;
    slot.logits_ready = true;
    return {count, offset + count == prompt.size()};
  }

  e::TextDecodeSelection SelectNext(e::TextRunnerState& value,
                                    s::SamplerState& sampler) const override {
    std::lock_guard lock(execution_mutex_);
    auto& state = State(value);
    if (!state.slot.logits_ready)
      throw std::logic_error("Granite decode without a logit frontier");
    return Select(state.slot, state.slot.Logits(), sampler,
                  value.stop_at_eos());
  }
  void Advance(e::TextRunnerState& value, Token token) const override {
    auto& slot = State(value).slot;
    std::lock_guard lock(execution_mutex_);
    if (slot.position >= context_)
      throw std::invalid_argument("Granite context exhausted");
    slot.GuardExecution(slot.position > 8 ? slot.position - 8 : 0,
                        slot.position + 1 + (mtp_ ? 3 : 0));
    UploadTokens(std::span(&token, 1), slot.stream);
    if (mtp_) {
      (void)mtp_->Commit(static_cast<const Token*>(device_tokens_.data()),
                         slot.Hidden(), 1, slot.mtp, slot.stream);
      ++slot.mtp_feed_position;
    }
    const auto* embeddings =
        text_.Embed(static_cast<const Token*>(device_tokens_.data()), 1, false,
                    slot.stream);
    const auto output = text_.Forward(embeddings, 1, slot.position,
                                      slot.TargetKv(), {}, false, slot.stream);
    SaveFrontier(slot, output, 0);
    native::Check(hipStreamSynchronize(slot.stream), "finish Granite decode");
    ++slot.position;
    slot.logits_ready = true;
  }

  void AdvanceBatch(
      std::span<const e::TextRunnerAdvance> advances) const override {
    if (advances.size() < 2 || advances.size() > kMaxBatchWidth ||
        !ShareExecutionStream(advances)) {
      const auto references = ReferenceCounts(advances);
      std::vector<e::TextRunnerAdvance> independent;
      std::exception_ptr unreported;
      for (const auto& advance : advances) {
        if (references.at(&advance.state.get()) == 1) {
          independent.push_back(advance);
        } else {
          const auto failure = std::make_exception_ptr(std::invalid_argument(
              "Granite batch contains a duplicate request"));
          if (advance.failure)
            *advance.failure = failure;
          else if (!unreported)
            unreported = failure;
        }
      }
      e::TextModelRunner::AdvanceBatch(independent);
      if (unreported)
        std::rethrow_exception(unreported);
      return;
    }
    (void)AdvanceIndependentRows(advances);
  }

  std::vector<e::TextDecodeStep> DecodeBatch(
      std::span<const e::TextRunnerDecode> decodes) const override {
    std::vector<e::TextDecodeStep> steps(decodes.size());
    const auto references = ReferenceCounts(decodes);
    for (std::size_t i = 0; i < decodes.size(); ++i)
      if (references.at(&decodes[i].state.get()) != 1)
        steps[i].failure = std::make_exception_ptr(std::invalid_argument(
            "Granite batch contains a duplicate request"));
    if (decodes.size() < 2 || decodes.size() > kMaxBatchWidth ||
        !ShareExecutionStream(decodes)) {
      std::vector<e::TextRunnerDecode> independent;
      std::vector<std::size_t> indices;
      for (std::size_t i = 0; i < decodes.size(); ++i)
        if (!steps[i].failure) {
          independent.push_back(decodes[i]);
          indices.push_back(i);
        }
      auto completed = e::TextModelRunner::DecodeBatch(independent);
      for (std::size_t i = 0; i < completed.size(); ++i)
        steps[indices[i]] = std::move(completed[i]);
      return steps;
    }
    std::vector<e::TextRunnerAdvance> advances;
    std::vector<std::size_t> indices;
    advances.reserve(decodes.size());
    indices.reserve(decodes.size());
    for (std::size_t i = 0; i < decodes.size(); ++i) {
      try {
        if (steps[i].failure)
          continue;
        if (!decodes[i].max_tokens)
          continue;
        auto& state = State(decodes[i].state.get());
        if (state.cancelled && state.cancelled())
          throw std::runtime_error("generation cancelled");
        auto selection = SelectNext(state, decodes[i].sampler.get());
        if (selection.stop) {
          steps[i].stop = true;
          steps[i].terminal_logprobs = std::move(selection.logprobs);
          continue;
        }
        const auto token = selection.token;
        steps[i].selections.push_back(std::move(selection));
        advances.push_back({state, token, &steps[i].failure});
        indices.push_back(i);
      } catch (...) {
        std::lock_guard lock(execution_mutex_);
        bool unsettled = false;
        const auto failure = SettleFailure(
            dynamic_cast<RunnerState&>(decodes[i].state.get()).slot.stream,
            std::current_exception(), &unsettled);
        steps[i].failure = failure;
        if (unsettled) {
          for (std::size_t row = 0; row < decodes.size(); ++row) {
            dynamic_cast<RunnerState&>(decodes[row].state.get())
                .slot.logits_ready = false;
            steps[row].selections.clear();
            steps[row].failure = failure;
          }
          return steps;
        }
      }
    }
    const auto widths = AdvanceIndependentRows(advances);
    for (std::size_t row = 0; row < advances.size(); ++row) {
      auto& step = steps[indices[row]];
      if (step.failure) {
        step.selections.clear();
      } else if (widths[row] > 1) {
        step.execution_plan = {e::TextExecutionPlanKind::kBatched, widths[row]};
      }
    }
    return steps;
  }

  e::TextDecodeStep DecodeStep(e::TextRunnerState& value,
                               std::size_t max_tokens,
                               s::SamplerState& sampler) const override {
    if (!mtp_ || max_tokens <= min_draft_ ||
        context_ - State(value).slot.position <= min_draft_)
      return e::TextModelRunner::DecodeStep(value, max_tokens, sampler);
    std::lock_guard lock(execution_mutex_);
    auto& state = State(value);
    auto& slot = state.slot;
    if (slot.position >= context_)
      throw std::invalid_argument("Granite context exhausted");
    auto first = Select(slot, slot.Logits(), sampler, value.stop_at_eos());
    e::TextDecodeStep result;
    if (first.stop) {
      result.stop = true;
      result.terminal_logprobs = std::move(first.logprobs);
      return result;
    }
    const auto depth =
        std::min({max_draft_, max_tokens - 1, context_ - slot.position - 1});
    const auto start = slot.position;
    slot.GuardExecution(start > 8 ? start - 8 : 0, start + depth + 4);
    const Token first_id = first.token;
    UploadTokens(std::span(&first_id, 1), slot.stream);
    auto proposal_sampler = sampler.WithoutConstraint();
    proposal_sampler.Accept(first_id);
    std::vector<s::SamplingDistribution> proposals;
    const auto selector = [&](const float* logits, Token* destination,
                              std::size_t, hipStream_t stream) {
      Download(logits, slot.stream);
      proposals.push_back(proposal_sampler.Distribution(host_logits_));
      const auto token = proposal_sampler.Sample(host_logits_);
      proposal_sampler.Accept(token);
      native::Check(hipMemcpyAsync(destination, &token, sizeof(token),
                                   hipMemcpyHostToDevice, stream),
                    "upload Granite draft token");
      native::Check(hipStreamSynchronize(stream),
                    "commit Granite draft selection");
    };
    const bool sampled = sampler.config().uses_random_sampling();
    const auto draft =
        mtp_->Commit(static_cast<const Token*>(device_tokens_.data()),
                     slot.Hidden(), 1, slot.mtp, slot.stream,
                     sampled ? DraftSelector(selector) : DraftSelector{});
    ++slot.mtp_feed_position;
    std::array<Token, 4> candidates{first_id};
    const auto offered = std::min(depth, draft.depth);
    native::Check(hipMemcpyAsync(candidates.data() + 1, draft.tokens,
                                 offered * sizeof(Token), hipMemcpyDeviceToHost,
                                 slot.stream),
                  "read Granite MTP proposal");
    native::Check(hipStreamSynchronize(slot.stream),
                  "finish Granite MTP proposal");
    UploadTokens(std::span(candidates).first(offered + 1), slot.stream);
    const auto* embeddings =
        text_.Embed(static_cast<const Token*>(device_tokens_.data()),
                    offered + 1, false, slot.stream);
    const auto output = text_.Forward(embeddings, offered + 1, start,
                                      slot.TargetKv(), {}, true, slot.stream);
    auto tentative = sampler;
    if (sampled)
      tentative.SetRngState(proposal_sampler.rng_state());
    tentative.Accept(first_id);
    result.selections.push_back(std::move(first));
    std::size_t accepted = 0;
    for (; accepted < offered; ++accepted) {
      const auto* logits = output.logits + accepted * text_.config().vocabulary;
      const auto candidate = candidates[accepted + 1];
      e::TextDecodeSelection selection;
      if (sampled) {
        Download(logits, slot.stream);
        const auto target = tentative.Distribution(host_logits_);
        const auto& proposal = proposals.at(accepted);
        const bool keep =
            tentative.Uniform() * proposal.probability(candidate) <
            target.probability(candidate);
        if (!keep) {
          std::vector<Token> ids;
          std::vector<float> probabilities;
          for (const auto& entry : proposal.entries()) {
            ids.push_back(entry.token);
            probabilities.push_back(static_cast<float>(entry.value));
          }
          const auto corrected = target.SampleResidual(
              ids, probabilities, tentative.mutable_rng_state());
          tentative.DeferSample(corrected);
          break;
        }
        selection =
            Selection(candidate, host_logits_, tentative, value.stop_at_eos());
      } else {
        selection = Select(slot, logits, tentative, value.stop_at_eos());
        if (selection.token != candidate)
          break;
      }
      if (selection.stop) {
        result.stop = true;
        result.terminal_logprobs = std::move(selection.logprobs);
        break;
      }
      tentative.Accept(candidate);
      result.selections.push_back(std::move(selection));
    }
    // KV rows past the accepted frontier are overwritten on the next step;
    // append-only target state never reads those speculative tails.
    slot.position = start + 1 + accepted;
    SaveFrontier(slot, output, accepted);
    if (accepted) {
      UploadTokens(std::span(candidates).subspan(1, accepted), slot.stream);
      (void)mtp_->Commit(static_cast<const Token*>(device_tokens_.data()),
                         output.normalized_hidden, accepted, slot.mtp,
                         slot.stream);
      slot.mtp_feed_position += accepted;
    }
    native::Check(hipStreamSynchronize(slot.stream),
                  "finish Granite verified decode");
    sampler.CopyDrawStateFrom(tentative);
    slot.logits_ready = true;
    result.draft_rounds = 1;
    result.draft_tokens = offered;
    result.draft_accepted_tokens = accepted;
    return result;
  }

private:
  static std::exception_ptr SettleFailure(hipStream_t stream,
                                          std::exception_ptr failure,
                                          bool* unsettled = nullptr) {
    const auto status = hipStreamSynchronize(stream);
    if (status == hipSuccess)
      return failure;
    if (unsettled)
      *unsettled = true;
    std::fprintf(stderr, "Granite failed batch did not settle: %s\n",
                 hipGetErrorString(status));
    try {
      native::Check(status, "settle failed Granite batch");
    } catch (...) {
      return std::current_exception();
    }
    return failure;
  }

  template<typename Row>
  static std::map<const e::TextRunnerState*, std::size_t> ReferenceCounts(
      std::span<const Row> rows) {
    std::map<const e::TextRunnerState*, std::size_t> references;
    for (const auto& row : rows)
      ++references[&row.state.get()];
    return references;
  }

  template<typename Row>
  bool ShareExecutionStream(std::span<const Row> rows) const {
    hipStream_t stream = nullptr;
    for (const auto& row : rows) {
      const auto* state = dynamic_cast<const RunnerState*>(&row.state.get());
      if (!state || (stream && state->slot.stream != stream))
        return false;
      stream = state->slot.stream;
    }
    return true;
  }

  std::vector<std::size_t> AdvanceIndependentRows(
      std::span<const e::TextRunnerAdvance> advances) const {
    std::vector<std::size_t> widths(advances.size());
    if (advances.empty())
      return widths;
    std::lock_guard lock(execution_mutex_);
    const auto stream =
        dynamic_cast<RunnerState&>(advances.front().state.get()).slot.stream;
    std::exception_ptr unreported;
    std::exception_ptr settlement_failure;
    const auto fail = [&](std::size_t index, std::exception_ptr failure) {
      if (advances[index].failure)
        *advances[index].failure = failure;
      else if (!unreported)
        unreported = failure;
    };
    std::map<const e::TextRunnerState*, std::size_t> references;
    for (const auto& advance : advances)
      ++references[&advance.state.get()];
    std::vector<std::size_t> active;
    std::vector<Token> tokens;
    std::vector<DecodeRow> requests;
    active.reserve(advances.size());
    tokens.reserve(advances.size());
    requests.reserve(advances.size());
    for (std::size_t i = 0; i < advances.size(); ++i) {
      try {
        auto& state = State(advances[i].state.get());
        auto& slot = state.slot;
        if (references[&state] != 1)
          throw std::invalid_argument(
              "Granite batch contains a duplicate request");
        if (state.cancelled && state.cancelled())
          throw std::runtime_error("generation cancelled");
        if (!slot.logits_ready || slot.position >= context_)
          throw std::invalid_argument(
              "Granite batch decode has no valid frontier");
        if (advances[i].token >= tokenizer_.VocabularySize())
          throw std::invalid_argument("Granite batch token exceeds vocabulary");
        slot.GuardExecution(slot.position > 8 ? slot.position - 8 : 0,
                            slot.position + 1 + (mtp_ ? 3 : 0));
        active.push_back(i);
        tokens.push_back(advances[i].token);
        requests.push_back({slot.position, slot.TargetKv()});
      } catch (...) {
        bool unsettled = false;
        const auto failure =
            SettleFailure(stream, std::current_exception(), &unsettled);
        fail(i, failure);
        if (unsettled) {
          settlement_failure = failure;
          break;
        }
      }
    }
    if (settlement_failure) {
      for (std::size_t i = 0; i < advances.size(); ++i) {
        dynamic_cast<RunnerState&>(advances[i].state.get()).slot.logits_ready =
            false;
        fail(i, settlement_failure);
      }
      if (unreported)
        std::rethrow_exception(unreported);
      return widths;
    }
    if (!active.empty()) {
      for (const auto index : active)
        State(advances[index].state.get()).slot.logits_ready = false;
      try {
        UploadTokens(tokens, stream);
        if (mtp_) {
          // Preserve exactly Advance's per-sequence MTP history. Each chosen
          // token belongs to the PRE-advance target hidden, before Embed and
          // ForwardBatch reuse target scratch or SaveFrontier replaces it.
          // Commit is deliberately eager and unchanged: its discarded draft
          // work is a cost to measure, not a claimed batching improvement.
          for (std::size_t row = 0; row < active.size(); ++row) {
            auto& slot = State(advances[active[row]].state.get()).slot;
            (void)mtp_->Commit(
                static_cast<const Token*>(device_tokens_.data()) + row,
                slot.Hidden(), 1, slot.mtp, stream);
            ++slot.mtp_feed_position;
          }
        }
        const auto* embeddings =
            text_.Embed(static_cast<const Token*>(device_tokens_.data()),
                        active.size(), false, stream);
        const auto output = text_.ForwardBatch(embeddings, requests, stream);
        for (std::size_t row = 0; row < active.size(); ++row)
          SaveFrontier(State(advances[active[row]].state.get()).slot, output,
                       row);
        native::Check(hipStreamSynchronize(stream),
                      "finish Granite batch decode");
        for (const auto index : active) {
          auto& slot = State(advances[index].state.get()).slot;
          ++slot.position;
          slot.logits_ready = true;
          widths[index] = active.size();
        }
      } catch (...) {
        const auto failure = SettleFailure(stream, std::current_exception());
        for (const auto index : active)
          fail(index, failure);
      }
    }
    if (unreported)
      std::rethrow_exception(unreported);
    return widths;
  }

  std::unique_ptr<e::ComponentCacheResources> Resources(
      gufo::cache::ResourceLedger& ledger, std::size_t sessions) const {
    gufo::hip::ComponentCacheHooks hooks;
    hooks.host_ceiling = [] { return e::HostSnapshotCeilingBytes(); };
    const auto transfers = gufo::hip::PlanComponentTransfers(sessions);
    hooks.transfer_streams = transfers.native_streams;
    hooks.transfer_leases = transfers.leases;
    hooks.warn = [](std::string_view message) {
      std::fprintf(stderr, "[granite cache] %.*s\n", int(message.size()),
                   message.data());
    };
    hooks.info = hooks.warn;
    return gufo::hip::CreateHipComponentCacheResources(
        std::make_unique<GraniteAdapter>(layout_, identity_), ledger,
        std::move(hooks));
  }
  void UploadTokens(std::span<const Token> tokens, hipStream_t stream) const {
    device_tokens_.Resize(tokens.size_bytes());
    native::Check(
        hipMemcpyAsync(device_tokens_.data(), tokens.data(),
                       tokens.size_bytes(), hipMemcpyHostToDevice, stream),
        "upload Granite input tokens");
  }
  void SaveFrontier(GraniteSlot& slot, const TextOutput& output,
                    std::size_t row) const {
    const auto width = text_.config().hidden;
    const auto* hidden =
        static_cast<const std::uint16_t*>(output.normalized_hidden) +
        row * width;
    const auto* logits =
        output.logits +
        (output.logit_rows == 1 ? 0 : row * text_.config().vocabulary);
    native::Check(hipMemcpyAsync(slot.Hidden(), hidden, width * 2,
                                 hipMemcpyDeviceToDevice, slot.stream),
                  "save Granite hidden frontier");
    native::Check(hipMemcpyAsync(slot.Logits(), logits,
                                 text_.config().vocabulary * sizeof(float),
                                 hipMemcpyDeviceToDevice, slot.stream),
                  "save Granite logit frontier");
  }
  void Download(const float* logits, hipStream_t stream) const {
    native::Check(hipMemcpyAsync(host_logits_.data(), logits,
                                 host_logits_.size() * sizeof(float),
                                 hipMemcpyDeviceToHost, stream),
                  "read Granite logits");
    native::Check(hipStreamSynchronize(stream), "finish Granite logit read");
  }
  e::TextDecodeSelection Selection(Token token, std::span<const float> logits,
                                   const s::SamplerState& sampler,
                                   bool stop_at_eos) const {
    const bool stop = stop_at_eos && tokenizer_.IsStop(token);
    return {.stop = stop,
            .token = token,
            .piece = stop ? std::string{} : tokenizer_.Pieces().at(token),
            .logprobs =
                s::CollectLogprobs(logits, token, sampler.config().logprobs)};
  }
  e::TextDecodeSelection Select(const GraniteSlot& slot, const float* logits,
                                s::SamplerState& sampler,
                                bool stop_at_eos) const {
    if (!sampler.config().logprobs &&
        sampler.config().can_use_unmodified_argmax()) {
      native::Argmax(logits, static_cast<Token*>(device_argmax_.data()), 1,
                     text_.config().vocabulary, slot.stream);
      Token token = 0;
      native::Check(hipMemcpyAsync(&token, device_argmax_.data(), sizeof(token),
                                   hipMemcpyDeviceToHost, slot.stream),
                    "read Granite argmax");
      native::Check(hipStreamSynchronize(slot.stream), "finish Granite argmax");
      if (token < tokenizer_.VocabularySize() &&
          sampler.CanSelectArgmax(token)) {
        const auto stop = stop_at_eos && tokenizer_.IsStop(token);
        return {.stop = stop,
                .token = token,
                .piece = stop ? std::string{} : tokenizer_.Pieces().at(token)};
      }
    }
    Download(logits, slot.stream);
    return Selection(sampler.Sample(host_logits_), host_logits_, sampler,
                     stop_at_eos);
  }
  std::vector<LayerAddition> Images(RunnerState& state, std::size_t offset,
                                    std::size_t rows, void* embeddings) const {
    std::vector<LayerAddition> additions;
    if (!state.input)
      return additions;
    std::map<std::pair<std::size_t, AdditionPosition>, std::size_t> buffers;
    const auto hidden = text_.config().hidden;
    const auto row_bytes = hidden * 2;
    for (std::size_t i = 0; i < state.input->images.size(); ++i) {
      const auto& input = state.input->images[i];
      const auto begin = std::lower_bound(input.positions.begin(),
                                          input.positions.end(), offset);
      const auto end = std::lower_bound(input.positions.begin(),
                                        input.positions.end(), offset + rows);
      if (begin == end)
        continue;
      if (!state.encoded[i])
        state.encoded[i] = vision_.Encode(input.image, state.slot.stream);
      const auto& visual = *state.encoded[i];
      if (visual.rows != input.positions.size() || visual.width != hidden)
        throw std::runtime_error(
            "Granite vision output shape differs from processor tokens");
      // Loom's g_embed/g_deepstack handle image rows in a single device
      // dispatch. Preserve our exact BF16 bytes while similarly avoiding one
      // host-side HIP submission per image token: markers only split a tile
      // stream into a small number of contiguous ranges.
      struct ImageSpan {
        std::size_t source, destination, rows;
      };
      std::vector<ImageSpan> spans;
      for (auto at = begin; at != end;) {
        auto finish = at + 1;
        while (finish != end && *finish == *(finish - 1) + 1)
          ++finish;
        spans.push_back({std::size_t(at - input.positions.begin()),
                         *at - offset, std::size_t(finish - at)});
        at = finish;
      }
      for (const auto& span : spans) {
        auto* destination =
            static_cast<std::byte*>(embeddings) + span.destination * row_bytes;
        if (visual.initial_data)
          native::Check(hipMemcpyAsync(
                            destination,
                            static_cast<const std::byte*>(visual.initial_data) +
                                span.source * row_bytes,
                            span.rows * row_bytes, hipMemcpyDeviceToDevice,
                            state.slot.stream),
                        "insert Granite image embedding");
        else
          native::Check(hipMemsetAsync(destination, 0, span.rows * row_bytes,
                                       state.slot.stream),
                        "zero Granite Vision image embedding");
      }
      for (const auto& layer : visual.additions) {
        const auto position = layer.injection == ImageInjection::kBeforeLayer
                                  ? AdditionPosition::kBeforeLayer
                                  : AdditionPosition::kAfterLayer;
        const auto key = std::make_pair(layer.decoder_layer, position);
        auto found = buffers.find(key);
        if (found == buffers.end()) {
          const auto index = buffers.size();
          if (addition_buffers_.size() <= index)
            addition_buffers_.emplace_back();
          addition_buffers_[index].Resize(rows * row_bytes);
          native::Check(hipMemsetAsync(addition_buffers_[index].data(), 0,
                                       rows * row_bytes, state.slot.stream),
                        "clear Granite layer image additions");
          found = buffers.emplace(key, index).first;
          additions.push_back(
              {layer.decoder_layer, position, addition_buffers_[index].data()});
        }
        for (const auto& span : spans) {
          native::Check(
              hipMemcpyAsync(static_cast<std::byte*>(
                                 addition_buffers_[found->second].data()) +
                                 span.destination * row_bytes,
                             static_cast<const std::byte*>(layer.data) +
                                 span.source * row_bytes,
                             span.rows * row_bytes, hipMemcpyDeviceToDevice,
                             state.slot.stream),
              "insert Granite layer image addition");
        }
      }
    }
    return additions;
  }

  std::shared_ptr<ModelFiles> files_;
  Tokenizer tokenizer_;
  mutable TextDecoder text_;
  mutable VisionEncoder vision_;
  mutable std::unique_ptr<MtpDecoder> mtp_;
  std::shared_ptr<const SessionLayout> layout_;
  std::size_t context_{};
  std::size_t max_draft_{3}, min_draft_{1};
  std::int32_t image_token_{};
  gufo::cache::Identity identity_;
  mutable std::mutex execution_mutex_;
  mutable native::DeviceBuffer device_tokens_, device_argmax_;
  mutable std::vector<native::DeviceBuffer> addition_buffers_;
  mutable std::vector<float> host_logits_;
};

std::shared_ptr<e::TextModelRunner> Create(const e::TextRunnerOptions& options,
                                           ModelKind kind, std::string* error) {
  try {
    return std::make_shared<Runner>(options, kind);
  } catch (const std::exception& failure) {
    if (error)
      *error = failure.what();
    return nullptr;
  }
}

}  // namespace

std::shared_ptr<e::TextModelRunner> CreateDoclingRunner(
    const e::TextRunnerOptions& options, std::string* error) {
  return Create(options, ModelKind::kDocling2B, error);
}
std::shared_ptr<e::TextModelRunner> CreateVisionRunner(
    const e::TextRunnerOptions& options, std::string* error) {
  return Create(options, ModelKind::kVision4B, error);
}

}  // namespace granite
