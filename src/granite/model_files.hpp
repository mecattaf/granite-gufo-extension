#pragma once

#include <filesystem>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

#include <gufo/ext/json.hpp>
#include <gufo/ext/platform/mapped_file.hpp>

#include "tensor.hpp"

namespace granite {

enum class ModelKind { kDocling2B, kVision4B };

// Metadata discovery never opens a GPU or reads tensor payloads.
gufo::json::Value ReadJson(const std::filesystem::path& path);
ModelKind ReadModelKind(const std::filesystem::path& directory);
bool ProbeDocling(std::string_view directory);
bool ProbeVision(std::string_view directory);
std::string_view ModelId(ModelKind kind);

class ModelFiles {
public:
  explicit ModelFiles(std::filesystem::path directory);
  ModelFiles(const ModelFiles&) = delete;
  ModelFiles& operator=(const ModelFiles&) = delete;

  TensorView Find(std::string_view name) const;
  bool Contains(std::string_view name) const;
  TensorLookup Lookup() const;
  // Content identity includes all weights, processor/tokenizer and templates.
  // It is computed on the inference host, never in the cheap discovery probe.
  const std::string& Identity() const;
  const gufo::json::Value& config() const { return config_; }
  ModelKind kind() const { return kind_; }
  const std::filesystem::path& directory() const { return directory_; }

private:
  struct Shard {
    std::filesystem::path path;
    gufo::platform::ReadOnlyMappedFile mapping;
    gufo::safetensors::Header header;
  };
  struct Location {
    std::size_t shard;
    std::size_t tensor;
  };
  std::filesystem::path directory_;
  ModelKind kind_;
  gufo::json::Value config_;
  std::vector<Shard> shards_;
  std::map<std::string, Location, std::less<>> tensors_;
  mutable std::once_flag identity_once_;
  mutable std::string identity_;
};

}  // namespace granite
