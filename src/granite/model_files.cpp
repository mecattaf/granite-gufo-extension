#include "model_files.hpp"

#include <algorithm>
#include <array>
#include <fstream>
#include <gufo/ext/crypto.hpp>
#include <iterator>
#include <set>
#include <span>
#include <stdexcept>
#include <utility>

namespace granite {
namespace {

void RequireNumber(const gufo::json::Value& config, const char* name,
                   std::size_t expected) {
  if (config.member_size(name) != expected)
    throw std::invalid_argument(std::string("unsupported Granite ") + name);
}

void RequireValue(const gufo::json::Value& config, const char* name,
                  std::string_view expected) {
  const auto* value = config.find(name);
  if (!value || value->dump() != expected)
    throw std::invalid_argument(std::string("unsupported Granite ") + name);
}

const gufo::json::Value& Object(const gufo::json::Value& parent,
                                const char* name) {
  const auto* value = parent.find(name);
  if (!value || !value->is_object())
    throw std::invalid_argument(std::string("missing Granite ") + name);
  return *value;
}

void RequireVision(const gufo::json::Value& config, bool docling) {
  const auto& vision = Object(config, "vision_config");
  RequireNumber(vision, "hidden_size", 1152);
  RequireNumber(vision, "intermediate_size", 4304);
  RequireNumber(vision, "num_hidden_layers", 27);
  RequireNumber(vision, "num_attention_heads", 16);
  RequireNumber(vision, "patch_size", 16);
  RequireNumber(vision, "num_channels", 3);
  RequireNumber(vision, "image_size", docling ? 512 : 384);
  RequireValue(vision, "hidden_act", "\"gelu_pytorch_tanh\"");
  if (vision.member_double("layer_norm_eps") != 1e-6)
    throw std::invalid_argument("unsupported Granite vision layer_norm_eps");
  if (docling) {
    RequireNumber(vision, "out_hidden_size", 2048);
    RequireNumber(vision, "scale_factor", 2);
    RequireValue(vision, "deepstack_visual_indexes", "[8,16,24]");
    RequireValue(vision, "use_fine_route", "false");
    return;
  }
  const auto& qformer = Object(config, "qformer_config");
  RequireNumber(qformer, "hidden_size", 1152);
  RequireNumber(qformer, "encoder_hidden_size", 1152);
  RequireNumber(qformer, "intermediate_size", 3072);
  RequireNumber(qformer, "num_hidden_layers", 1);
  RequireNumber(qformer, "num_attention_heads", 18);
  RequireValue(qformer, "hidden_act", "\"gelu\"");
  RequireValue(qformer, "use_qformer_text_input", "false");
  if (qformer.member_double("layer_norm_eps") != 1e-12)
    throw std::invalid_argument("unsupported Granite Q-Former layer_norm_eps");
  RequireValue(config, "downsample_rate", "\"4/8\"");
  RequireValue(config, "deepstack_layer_map",
               "[[-19,9],[-13,6],[-7,3],[-1,0]]");
  RequireValue(config, "spatial_target_layers", "[12,15,18,21]");
  RequireValue(config, "spatial_vision_layer", "-1");
  RequireValue(config, "use_spatial_sampling", "true");
  RequireValue(config, "use_image_newline_parameter", "true");
  RequireValue(config, "vision_feature_select_strategy", "\"full\"");
}

bool Probe(std::string_view path, ModelKind expected) {
  try {
    return ReadModelKind(std::filesystem::path(path)) == expected;
  } catch (const std::exception&) {
    return false;
  }
}

}  // namespace

gufo::json::Value ReadJson(const std::filesystem::path& path) {
  std::ifstream input(path, std::ios::binary);
  if (!input)
    throw std::runtime_error("cannot open " + path.string());
  // Config/index metadata is bounded independently of tensor file sizes.
  constexpr std::size_t kLimit = 32U << 20U;
  std::string text;
  std::array<char, 8192> block{};
  while (input.read(block.data(), block.size()) || input.gcount()) {
    if (text.size() + static_cast<std::size_t>(input.gcount()) > kLimit)
      throw std::invalid_argument("oversized model metadata " + path.string());
    text.append(block.data(), static_cast<std::size_t>(input.gcount()));
  }
  if (input.bad())
    throw std::runtime_error("cannot read " + path.string());
  return gufo::json::parse(text);
}

ModelKind ReadModelKind(const std::filesystem::path& directory) {
  const auto config = ReadJson(directory / "config.json");
  const auto* text = config.find("text_config");
  if (!text || !text->is_object())
    throw std::invalid_argument("Granite model has no text_config");
  const auto type = config.member_str("model_type");
  // The graph deliberately supports the two original BF16 profiles. Reject
  // metadata requiring a different graph instead of silently ignoring it.
  RequireValue(*text, "hidden_act", "\"silu\"");
  RequireValue(*text, "attention_bias", "false");
  RequireValue(*text, "mlp_bias", "false");
  RequireValue(*text, "tie_word_embeddings", "true");
  RequireValue(config, "tie_word_embeddings", "true");
  RequireValue(Object(*text, "rope_parameters"), "rope_type", "\"default\"");
  if (type == "granite_docling") {
    RequireNumber(*text, "hidden_size", 2048);
    RequireNumber(*text, "num_hidden_layers", 24);
    RequireNumber(*text, "num_attention_heads", 16);
    RequireNumber(*text, "num_key_value_heads", 4);
    RequireNumber(*text, "intermediate_size", 8192);
    RequireNumber(*text, "vocab_size", 133800);
    RequireNumber(*text, "num_mtp_layers", 3);
    RequireVision(config, true);
    return ModelKind::kDocling2B;
  }
  if (type == "granite4_vision") {
    RequireNumber(*text, "hidden_size", 2560);
    RequireNumber(*text, "num_hidden_layers", 40);
    RequireNumber(*text, "num_attention_heads", 40);
    RequireNumber(*text, "num_key_value_heads", 8);
    RequireNumber(*text, "intermediate_size", 8192);
    RequireNumber(*text, "vocab_size", 100352);
    RequireValue(*text, "tie_word_embeddings", "true");
    RequireVision(config, false);
    return ModelKind::kVision4B;
  }
  throw std::invalid_argument("unsupported Granite model_type " + type);
}

bool ProbeDocling(std::string_view directory) {
  return Probe(directory, ModelKind::kDocling2B);
}

bool ProbeVision(std::string_view directory) {
  return Probe(directory, ModelKind::kVision4B);
}

std::string_view ModelId(ModelKind kind) {
  return kind == ModelKind::kDocling2B ? "granite-docling-v2-2b"
                                       : "granite-vision-5.0-4b";
}

ModelFiles::ModelFiles(std::filesystem::path directory)
    : directory_(std::move(directory)),
      kind_(ReadModelKind(directory_)),
      config_(ReadJson(directory_ / "config.json")) {
  std::set<std::string> files;
  const auto index_path = directory_ / "model.safetensors.index.json";
  if (std::filesystem::exists(index_path)) {
    const auto index = ReadJson(index_path);
    const auto* weights = index.find("weight_map");
    if (!weights || !weights->is_object())
      throw std::invalid_argument("safetensors index has no weight_map");
    for (const auto& [name, value] : weights->members()) {
      if (!value.is_string())
        throw std::invalid_argument("invalid safetensors shard for " + name);
      const auto file = value.str();
      const std::filesystem::path relative(file);
      if (relative.has_parent_path() || relative.extension() != ".safetensors")
        throw std::invalid_argument("invalid safetensors shard name " + file);
      files.insert(file);
    }
  } else {
    files.insert("model.safetensors");
  }
  if (files.empty())
    throw std::invalid_argument("empty safetensors index");
  for (const auto& name : files) {
    std::string error;
    Shard shard;
    shard.path = directory_ / name;
    shard.mapping =
        gufo::platform::ReadOnlyMappedFile::Open(shard.path, &error);
    if (!shard.mapping.valid())
      throw std::runtime_error("cannot map " + shard.path.string() + ": " +
                               error);
    shard.header = gufo::safetensors::Parse(
        std::as_bytes(std::span(shard.mapping.data(), shard.mapping.size())));
    const auto shard_index = shards_.size();
    for (std::size_t i = 0; i < shard.header.tensors.size(); ++i) {
      if (!tensors_
               .emplace(shard.header.tensors[i].name, Location{shard_index, i})
               .second)
        throw std::invalid_argument("duplicate tensor " +
                                    shard.header.tensors[i].name);
    }
    shards_.push_back(std::move(shard));
  }
}

TensorView ModelFiles::Find(std::string_view name) const {
  const auto found = tensors_.find(name);
  if (found == tensors_.end())
    throw std::invalid_argument("missing model tensor " + std::string(name));
  const auto& shard = shards_.at(found->second.shard);
  const auto& tensor = shard.header.tensors.at(found->second.tensor);
  const auto* data =
      shard.mapping.data() + shard.header.payload_offset + tensor.begin;
  return {tensor.dtype, tensor.shape,
          std::as_bytes(std::span(
              data, static_cast<std::size_t>(tensor.end - tensor.begin)))};
}

bool ModelFiles::Contains(std::string_view name) const {
  return tensors_.contains(name);
}

TensorLookup ModelFiles::Lookup() const {
  return [this](std::string_view name) { return Find(name); };
}

const std::string& ModelFiles::Identity() const {
  std::call_once(identity_once_, [&] {
    std::vector<std::filesystem::path> paths;
    for (const auto& shard : shards_)
      paths.push_back(shard.path);
    for (const char* name : {"config.json", "processor_config.json",
                             "tokenizer.json", "tokenizer_config.json",
                             "chat_template.jinja", "generation_config.json"}) {
      const auto path = directory_ / name;
      if (std::filesystem::exists(path))
        paths.push_back(path);
    }
    std::sort(paths.begin(), paths.end());
    gufo::crypto::Sha256Hasher hasher;
    for (const auto& path : paths) {
      const auto record = path.filename().string() + ":" +
                          gufo::crypto::Sha256FileHex(path) + "\n";
      hasher.Update(std::span(
          reinterpret_cast<const std::uint8_t*>(record.data()), record.size()));
    }
    identity_ = hasher.FinishHex();
  });
  return identity_;
}

}  // namespace granite
