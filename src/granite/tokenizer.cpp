#include "tokenizer.hpp"

#include <algorithm>
#include <gufo/ext/json.hpp>
#include <gufo/ext/text.hpp>
#include <mutex>
#include <stdexcept>
#include <utility>

#include "tokenizer_bridge.h"

namespace granite {
namespace {
using Json = gufo::json::Value;

std::string Take(GraniteBytes bytes) {
  std::string result;
  if (bytes.len)
    result.assign(reinterpret_cast<const char*>(bytes.data), bytes.len);
  granite_bytes_free(bytes);
  return result;
}
void Check(int code, GraniteBytes error) {
  auto message = Take(error);
  if (code != 0)
    throw std::runtime_error("Granite tokenizer: " + message);
}
const std::uint8_t* Bytes(std::string_view value) {
  return reinterpret_cast<const std::uint8_t*>(value.data());
}
std::string Role(gufo::ext::ChatRole role) {
  switch (role) {
    case gufo::ext::ChatRole::kSystem:
      return "system";
    case gufo::ext::ChatRole::kDeveloper:
      return "developer";
    case gufo::ext::ChatRole::kUser:
      return "user";
    case gufo::ext::ChatRole::kAssistant:
      return "assistant";
    case gufo::ext::ChatRole::kTool:
      return "tool";
  }
  throw std::invalid_argument("Granite: invalid chat role");
}
Json Content(const gufo::ext::ChatMessage& message) {
  if (!message.thought.empty())
    throw std::invalid_argument(
        "Granite templates do not support separate thought parts");
  if (message.images.empty() && message.parts.empty())
    return Json(message.content + message.framing_suffix);
  const auto content = message.content + message.framing_suffix;
  Json result = Json::array();
  auto text = [&](std::size_t begin, std::size_t end) {
    if (begin == end)
      return;
    Json part = Json::object();
    part["type"] = "text";
    part["text"] = content.substr(begin, end - begin);
    result.push_back(std::move(part));
  };
  std::size_t cursor = 0;
  std::size_t image = 0;
  auto through = [&](std::size_t end) {
    if (end < cursor || end > content.size())
      throw std::invalid_argument("Granite: invalid text part offset");
    while (image < message.images.size() &&
           message.images[image].offset <= end) {
      const auto offset = message.images[image].offset;
      if (offset < cursor || offset > message.content.size())
        throw std::invalid_argument("Granite: unordered image offset");
      text(cursor, offset);
      Json part = Json::object();
      part["type"] = "image";
      result.push_back(std::move(part));
      cursor = offset;
      ++image;
    }
    text(cursor, end);
    cursor = end;
  };
  for (const auto& part : message.parts) {
    if (part.thought)
      throw std::invalid_argument("Granite: thought blocks are unsupported");
    if (part.end > message.content.size())
      throw std::invalid_argument("Granite: invalid text part offset");
    through(part.end);
  }
  through(content.size());
  if (image != message.images.size())
    throw std::invalid_argument(
        "Granite: image offset is past message content");
  return result;
}
Json Context(const gufo::ext::ChatRequest& request, bool generation) {
  if (request.messages.empty())
    throw std::invalid_argument("Granite chat has no messages");
  Json context = Json::object();
  context["add_generation_prompt"] = generation;
  Json messages = Json::array();
  for (const auto& message : request.messages) {
    Json item = Json::object();
    item["role"] = Role(message.role);
    item["content"] = Content(message);
    if (!message.name.empty())
      item["name"] = message.name;
    if (!message.tool_call_id.empty())
      item["tool_call_id"] = message.tool_call_id;
    if (!message.tool_calls.empty()) {
      Json calls = Json::array();
      for (const auto& call : message.tool_calls) {
        Json c = Json::object(), f = Json::object(), args = Json::object();
        c["id"] = call.id;
        c["type"] = "function";
        f["name"] = call.name;
        if (call.partial_arguments)
          f["arguments"] = *call.partial_arguments;
        else {
          for (const auto& arg : call.arguments)
            args[arg.name] =
                arg.is_string ? Json(arg.value) : gufo::json::parse(arg.value);
          f["arguments"] = args;
        }
        c["function"] = std::move(f);
        calls.push_back(std::move(c));
      }
      item["tool_calls"] = std::move(calls);
    }
    messages.push_back(std::move(item));
  }
  context["messages"] = std::move(messages);
  if (!request.tools.empty()) {
    Json tools = Json::array();
    for (const auto& tool : request.tools) {
      if (!tool.definition_json.empty())
        tools.push_back(gufo::json::parse(tool.definition_json));
      else {
        Json t = Json::object(), f = Json::object();
        t["type"] = "function";
        f["name"] = tool.name;
        f["description"] = tool.description;
        f["parameters"] = gufo::json::parse(tool.parameters_json);
        t["function"] = std::move(f);
        tools.push_back(std::move(t));
      }
    }
    context["tools"] = std::move(tools);
  }
  return context;
}
}  // namespace

struct Tokenizer::Impl {
  GraniteTokenizerHandle* handle = nullptr;
  mutable std::once_flag pieces_once;
  mutable std::vector<std::string> pieces;
  ~Impl() { granite_tokenizer_close(handle); }
};
Tokenizer::Tokenizer(const std::filesystem::path& model_dir)
    : impl_(std::make_unique<Impl>()) {
  GraniteBytes error{};
  const auto path = model_dir.string();
  impl_->handle = granite_tokenizer_open(Bytes(path), path.size(), &error);
  Check(impl_->handle ? 0 : -1, error);
}
Tokenizer::~Tokenizer() = default;
Tokenizer::Tokenizer(Tokenizer&&) noexcept = default;
Tokenizer& Tokenizer::operator=(Tokenizer&&) noexcept = default;
std::vector<std::int32_t> Tokenizer::Encode(std::string_view text,
                                            bool special) const {
  GraniteIds ids{};
  GraniteBytes error{};
  const auto code = granite_tokenizer_encode(
      impl_->handle, Bytes(text), text.size(), special, &ids, &error);
  Check(code, error);
  std::vector<std::int32_t> result;
  if (ids.len)
    result.assign(ids.data, ids.data + ids.len);
  granite_ids_free(ids);
  return result;
}
std::string Tokenizer::Decode(std::span<const std::int32_t> ids,
                              bool skip_special) const {
  GraniteBytes out{}, error{};
  const auto code = granite_tokenizer_decode(
      impl_->handle, ids.data(), ids.size(), skip_special, &out, &error);
  Check(code, error);
  return Take(out);
}
std::uint32_t Tokenizer::VocabularySize() const {
  return granite_tokenizer_vocab_size(impl_->handle);
}
std::int32_t Tokenizer::TokenId(std::string_view spelling) const {
  return granite_tokenizer_token_id(impl_->handle, Bytes(spelling),
                                    spelling.size());
}
bool Tokenizer::IsStop(std::int32_t id) const {
  return granite_tokenizer_is_stop(impl_->handle, id) != 0;
}
const std::vector<std::string>& Tokenizer::Pieces() const {
  std::call_once(impl_->pieces_once, [&] {
    std::vector<std::string> pieces;
    pieces.reserve(VocabularySize());
    for (std::uint32_t id = 0; id < VocabularySize(); ++id) {
      GraniteBytes out{}, error{};
      const auto code =
          granite_tokenizer_piece(impl_->handle, id, &out, &error);
      Check(code, error);
      pieces.push_back(Take(out));
    }
    impl_->pieces = std::move(pieces);
  });
  return impl_->pieces;
}
std::string Tokenizer::RenderChatJson(std::string_view json) const {
  GraniteBytes out{}, error{};
  const auto code = granite_tokenizer_render(impl_->handle, Bytes(json),
                                             json.size(), &out, &error);
  Check(code, error);
  return Take(out);
}
std::string Tokenizer::RenderChat(const gufo::ext::ChatRequest& request,
                                  bool generation) const {
  return RenderChatJson(
      Context(request, generation).dump(Json::Numbers::kAsParsed));
}
std::string Tokenizer::RenderChat(const gufo::ext::ChatRequest& request,
                                  std::span<const std::string> expansions,
                                  bool generation) const {
  std::size_t images = 0;
  for (const auto& message : request.messages)
    images += message.images.size();
  if (images != expansions.size())
    throw std::invalid_argument(
        "Granite: image expansion count does not match request");
  return ExpandImages(RenderChat(request, generation), expansions);
}
std::string Tokenizer::ExpandImages(
    std::string_view rendered, std::span<const std::string> expansions) const {
  constexpr std::string_view marker = "<image>";
  std::string output;
  std::size_t cursor = 0, image = 0;
  for (;;) {
    const auto at = rendered.find(marker, cursor);
    if (at == std::string_view::npos)
      break;
    if (image == expansions.size())
      throw std::invalid_argument(
          "Granite: more image markers than image inputs");
    output.append(rendered.substr(cursor, at - cursor));
    output.append(expansions[image++]);
    cursor = at + marker.size();
  }
  if (image != expansions.size())
    throw std::invalid_argument("Granite: image input has no rendered marker");
  output.append(rendered.substr(cursor));
  return output;
}
}  // namespace granite
