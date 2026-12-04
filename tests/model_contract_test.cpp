#include <chrono>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "granite/model_files.hpp"

namespace {
namespace j = gufo::json;
struct TemporaryDirectory {
  std::filesystem::path path;
  TemporaryDirectory() {
    path = std::filesystem::temp_directory_path() /
           ("granite-config-test-" +
            std::to_string(
                std::chrono::steady_clock::now().time_since_epoch().count()));
    if (!std::filesystem::create_directory(path))
      throw std::runtime_error("cannot create private metadata-test directory");
  }
  ~TemporaryDirectory() { std::filesystem::remove_all(path); }
};
void Write(const std::filesystem::path& directory, const j::Value& config) {
  std::ofstream file(directory / "config.json");
  file << config.dump();
  if (!file)
    throw std::runtime_error("cannot write metadata-test fixture");
}
}  // namespace

int main(int argc, char** argv) {
  try {
    if (argc != 2)
      throw std::invalid_argument("expected original IBM config fixture path");
    const auto fixtures = granite::ReadJson(argv[1]);
    if (!fixtures.is_object() || fixtures.size() != 2)
      throw std::invalid_argument("expected both original IBM model profiles");
    TemporaryDirectory temporary;
    std::size_t rejected = 0;
    for (const auto& [name, original] : fixtures.members()) {
      const auto expected = name.find("docling") != std::string::npos
                                ? granite::ModelKind::kDocling2B
                                : granite::ModelKind::kVision4B;
      Write(temporary.path, original);
      if (granite::ReadModelKind(temporary.path) != expected)
        throw std::runtime_error("original IBM profile was rejected");
      std::vector<std::pair<std::vector<std::string>, std::string>> changes{
          {{"text_config", "hidden_act"}, "\"gelu\""},
          {{"text_config", "attention_bias"}, "true"},
          {{"text_config", "mlp_bias"}, "true"},
          {{"text_config", "tie_word_embeddings"}, "false"},
          {{"text_config", "rope_parameters", "rope_type"}, "\"linear\""},
          {{"vision_config", "patch_size"}, "14"},
          {{"vision_config", "num_hidden_layers"}, "26"},
          {{"vision_config", "hidden_act"}, "\"gelu\""},
          {{"vision_config", "layer_norm_eps"}, "0.00001"}};
      if (expected == granite::ModelKind::kDocling2B) {
        changes.push_back({{"text_config", "num_mtp_layers"}, "2"});
        changes.push_back({{"vision_config", "use_fine_route"}, "true"});
        changes.push_back(
            {{"vision_config", "deepstack_visual_indexes"}, "[7,15,23]"});
      } else {
        changes.push_back({{"downsample_rate"}, "\"2/4\""});
        changes.push_back({{"qformer_config", "num_attention_heads"}, "16"});
        changes.push_back({{"spatial_target_layers"}, "[11,14,17,20]"});
        changes.push_back(
            {{"deepstack_layer_map"}, "[[-19,0],[-13,3],[-7,6],[-1,9]]"});
        changes.push_back({{"use_image_newline_parameter"}, "false"});
      }
      for (const auto& [path, replacement] : changes) {
        auto changed = original;
        auto* member = &changed;
        for (const auto& key : path)
          member = &(*member)[key];
        *member = j::parse(replacement);
        Write(temporary.path, changed);
        bool refused = false;
        try {
          (void)granite::ReadModelKind(temporary.path);
        } catch (const std::invalid_argument&) {
          refused = true;
        }
        if (!refused)
          throw std::runtime_error("unsupported graph metadata was accepted: " +
                                   path.back());
        ++rejected;
      }
    }
    std::cout << "{\"status\":\"pass\",\"original_profiles\":2,\"unsupported_"
                 "profiles_rejected\":"
              << rejected << "}\n";
    return 0;
  } catch (const std::exception& failure) {
    std::cerr << failure.what() << '\n';
    return 1;
  }
}
