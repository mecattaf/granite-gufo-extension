#pragma once

#include <gufo/ext/text.hpp>
#include <memory>
#include <string>

namespace granite {

std::shared_ptr<gufo::ext::TextModelRunner> CreateDoclingRunner(
    const gufo::ext::TextRunnerOptions& options, std::string* error);
std::shared_ptr<gufo::ext::TextModelRunner> CreateVisionRunner(
    const gufo::ext::TextRunnerOptions& options, std::string* error);

}  // namespace granite
