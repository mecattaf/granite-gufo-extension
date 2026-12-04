#include "granite/tokenizer.hpp"

#include <cstdlib>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <gufo/ext/text.hpp>
#include <iostream>
#include <iterator>
#include <stdexcept>

using Json = gufo::json::Value;
namespace {
const Json& Get(const Json& value, const char* key) {
  const auto* found = value.find(key);
  if (!found)
    throw std::runtime_error(std::string("fixture missing ") + key);
  return *found;
}
std::vector<std::int32_t> Ids(const Json& value) {
  std::vector<std::int32_t> out;
  for (const auto& id : value.items())
    out.push_back(static_cast<std::int32_t>(id.as_size()));
  return out;
}
void Require(bool pass, const std::string& message) {
  if (!pass)
    throw std::runtime_error(message);
}
}  // namespace
// CPU-only integration: MODEL_DIR independent-oracle.json [more fixtures...]
int main(int argc, char** argv) {
  try {
    if (argc < 3)
      throw std::runtime_error(
          "usage: granite_tokenizer_test MODEL_DIR FIXTURE...");
    const char* model = argv[1];
    int first_fixture = 2;
    if (argc == 4 && std::string(argv[1]) == "--from-env") {
      model = std::getenv(argv[2]);
      if (!model || !*model) {
        std::cout << "Set " << argv[2]
                  << " to the original BF16 model directory\n";
        return 77;
      }
      first_fixture = 3;
    }
    granite::Tokenizer tokenizer(model);
    std::size_t cases = 0;
    for (int file = first_fixture; file < argc; ++file) {
      std::ifstream in(argv[file]);
      if (!in)
        throw std::runtime_error("cannot read fixture");
      const auto root = gufo::json::parse(
          std::string(std::istreambuf_iterator<char>(in), {}));
      for (const auto& test : Get(root, "encode").items()) {
        const auto text = Get(test, "text").str();
        const auto ids = tokenizer.Encode(text, Get(test, "special").as_bool());
        Require(ids == Ids(Get(test, "ids")), "encoding mismatch: " + text);
        const auto decoded = Get(test, "decoded").str();
        Require(tokenizer.Decode(ids) == decoded, "decode mismatch: " + text);
        Require(tokenizer.Decode(ids, true) ==
                    Get(test, "decoded_skip_special").str(),
                "skip-special decode mismatch");
        if (decoded == text) {
          std::string pieces;
          for (auto id : ids)
            pieces += tokenizer.Pieces().at(id);
          Require(pieces == text,
                  "raw constraint bytes differ from UTF-8 input");
        }
        ++cases;
      }
      for (const auto& test : Get(root, "chat").items()) {
        const auto rendered = tokenizer.RenderChatJson(
            Get(test, "context").dump(Json::Numbers::kAsParsed));
        Require(rendered == Get(test, "rendered").str(),
                "template mismatch: " + Get(test, "name").str());
        if (const auto* ids = test.find("ids"))
          Require(tokenizer.Encode(rendered, false) == Ids(*ids),
                  "chat encoding mismatch");
        if (Get(test, "name").str() == "text") {
          gufo::ext::ChatMessage message(gufo::ext::ChatRole::kUser, "Hel");
          message.framing_suffix = "lo";
          Require(tokenizer.RenderChat(gufo::ext::ChatRequest({message})) ==
                      rendered,
                  "server-authored framing suffix was not rendered");
        }
        if (Get(test, "name").str() == "blocks") {
          gufo::ext::ChatMessage message(gufo::ext::ChatRole::kUser,
                                         "beforeafter");
          message.images.push_back(
              {6, {}, gufo::ext::ChatMessage::ImageDetail::kAuto});
          gufo::ext::ChatRequest request({std::move(message)});
          Require(tokenizer.RenderChat(request) == rendered,
                  "Gufo image part ordering mismatch");
          const std::vector<std::string> replacements{
              "<fake_token_around_image><row_1_col_1><image><image>\n"};
          const auto expanded = tokenizer.RenderChat(request, replacements);
          Require(expanded == tokenizer.ExpandImages(rendered, replacements),
                  "image expansion mismatch");
          request.messages[0].content = "beforeaf";
          request.messages[0].framing_suffix = "ter";
          Require(tokenizer.RenderChat(request) == rendered,
                  "framing suffix after image text mismatch");
          request.messages[0].content = "before";
          request.messages[0].framing_suffix = "after";
          Require(tokenizer.RenderChat(request) == rendered,
                  "framing suffix after final image mismatch");
        }
        ++cases;
      }
    }
    const auto eos = tokenizer.TokenId("<|end_of_text|>");
    Require(eos >= 0 && tokenizer.IsStop(eos), "missing EOS stop");
    Require(
        tokenizer.Decode(std::vector<std::int32_t>{eos}) == "<|end_of_text|>",
        "EOS was stripped");
    std::cout << cases << " independent tokenizer/template cases passed\n";
    return 0;
  } catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
  }
}
