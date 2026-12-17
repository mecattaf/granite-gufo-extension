#include <gufo/ext/registry.hpp>

#if defined(GRANITE_PROVIDER_RUNTIME)
#include <gufo/ext/generated/granite_constants.hpp>
#include <gufo/ext/text.hpp>

#include "model_files.hpp"
#include "runner.hpp"

void granite_docling_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_granite::kProvider_granite_docling_v2_2b);
  registry.AddTextProvider({
      .id = "granite-docling-v2-2b",
      .probe = &granite::ProbeDocling,
      .create = &granite::CreateDoclingRunner,
      .speculative_defaults = {{.backend = "mtp",
                                .max_draft_tokens = 3,
                                .min_draft_tokens = 1,
                                .draft_policy = {},
                                .draft_policies = {}}},
  });
}

void granite_vision_provider_register(gufo::ext::Registry& registry) {
  registry.AddProvider(
      gufo::ext::generated::extension_granite::kProvider_granite_vision_5_0_4b);
  registry.AddTextProvider({
      .id = "granite-vision-5-0-4b",
      .probe = &granite::ProbeVision,
      .create = &granite::CreateVisionRunner,
  });
}
#else
// Always available for generated metadata, including a GPU-free build.
void granite_register(gufo::ext::Registry&) {}
#endif
