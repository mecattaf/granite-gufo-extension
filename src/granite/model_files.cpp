#include "model_files.hpp"

#include <algorithm>
#include <array>
#include <fstream>
#include <iterator>
#include <set>
#include <span>
#include <stdexcept>
#include <utility>

#include <gufo/ext/crypto.hpp>

namespace granite {
namespace {

void RequireNumber(const gufo::json::Value& config, const char* name,
                   std::size_t expected) {
  if (config.member_size(name) != expected)
    throw std::invalid_argument(std::string("unsupported Granite ") + name);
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
  if (type == "granite_docling") {
    RequireNumber(*text, "hidden_size", 2048);
    RequireNumber(*text, "num_hidden_layers", 24);
    RequireNumber(*text, "num_attention_heads", 16);
    RequireNumber(*text, "num_key_value_heads", 4);
    RequireNumber(*text, "intermediate_size", 8192);
    RequireNumber(*text, "vocab_size", 133800);
    return ModelKind::kDocling2B;
  }
  if (type == "granite4_vision") {
    RequireNumber(*text, "hidden_size", 2560);
    RequireNumber(*text, "num_hidden_layers", 40);
    RequireNumber(*text, "num_attention_heads", 40);
    RequireNumber(*text, "num_key_value_heads", 8);
    RequireNumber(*text, "intermediate_size", 8192);
    RequireNumber(*text, "vocab_size", 100352);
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
    : directory_(std::move(directory)), kind_(ReadModelKind(directory_)),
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
    shard.mapping = gufo::platform::ReadOnlyMappedFile::Open(shard.path, &error);
    if (!shard.mapping.valid())
      throw std::runtime_error("cannot map " + shard.path.string() + ": " + error);
    shard.header = gufo::safetensors::Parse(std::as_bytes(std::span(
        shard.mapping.data(), shard.mapping.size())));
    const auto shard_index = shards_.size();
    for (std::size_t i = 0; i < shard.header.tensors.size(); ++i) {
      if (!tensors_.emplace(shard.header.tensors[i].name,
                            Location{shard_index, i}).second)
        throw std::invalid_argument("duplicate tensor " + shard.header.tensors[i].name);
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
  const auto* data = shard.mapping.data() + shard.header.payload_offset + tensor.begin;
  return {tensor.dtype, tensor.shape,
          std::as_bytes(std::span(data, static_cast<std::size_t>(tensor.end - tensor.begin)))};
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
    for (const char* name : {"config.json", "processor_config.json", "tokenizer.json",
                             "tokenizer_config.json", "chat_template.jinja",
                             "generation_config.json"}) {
      const auto path = directory_ / name;
      if (std::filesystem::exists(path))
        paths.push_back(path);
    }
    std::sort(paths.begin(), paths.end());
    gufo::crypto::Sha256Hasher hasher;
    for (const auto& path : paths) {
      const auto record = path.filename().string() + ":" +
                          gufo::crypto::Sha256FileHex(path) + "\n";
      hasher.Update(std::span(reinterpret_cast<const std::uint8_t*>(record.data()),
                              record.size()));
    }
    identity_ = hasher.FinishHex();
  });
  return identity_;
}

}  // namespace granite
