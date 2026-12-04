gufo_extension_target(
  NAME gufo_granite
  SOURCES src/granite/provider.cpp
  LINK_LIBRARIES gufo_ext_runtime
)

gufo_extension_target(
  NAME gufo_granite_hip
  SOURCES
    src/granite/provider.cpp
    src/granite/model_files.cpp
    src/granite/tokenizer.cpp
    src/granite/image.cpp
    src/granite/patch_convolution.cpp
    src/granite/session.cpp
    src/granite/runner.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_ext_hip
    gufo::qwen_family
    hip::host
    roc::hipblaslt
    PkgConfig::granite-aotriton
    PkgConfig::granite-miopen
)

gufo_extension_target(
  NAME granite_tokenizer_test
  SOURCES tests/tokenizer_test.cpp src/granite/tokenizer.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET gufo_granite_hip OR TARGET granite_tokenizer_test)
  add_subdirectory("${GUFO_EXTENSION_BUILD_ROOT}/src/granite/tokenizer-rs"
                   "${CMAKE_CURRENT_BINARY_DIR}/tokenizer-rs")
endif()
if(TARGET granite_tokenizer_test)
  target_include_directories(granite_tokenizer_test PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src")
  target_link_libraries(granite_tokenizer_test PRIVATE granite_hf_tokenizer)
  foreach(kind IN ITEMS docling vision)
    string(TOUPPER "${kind}" model_env)
    add_test(NAME "granite.tokenizer.${kind}" COMMAND granite_tokenizer_test
      --from-env "GUFO_GRANITE_${model_env}_MODEL"
      "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/${kind}_tokenizer.json")
    set_tests_properties("granite.tokenizer.${kind}" PROPERTIES
      LABELS "granite;cpu;tokenizer" SKIP_RETURN_CODE 77)
  endforeach()
endif()
if(TARGET gufo_granite_hip)
  target_link_libraries(gufo_granite_hip PRIVATE granite_hf_tokenizer)
  target_compile_definitions(gufo_granite_hip PRIVATE GRANITE_PROVIDER_RUNTIME=1)
  target_include_directories(gufo_granite_hip PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src")
  set_target_properties(gufo_granite_hip PROPERTIES
    HIP_STANDARD 20 HIP_STANDARD_REQUIRED YES)
  gufo_extension_hip_sources(gufo_granite_hip
    SOURCES
      src/granite/native_ops.hip
      src/granite/text.hip
      src/granite/mtp.hip
      src/granite/vision.hip)
endif()

gufo_extension_target(
  NAME granite_model_contract_test
  SOURCES tests/model_contract_test.cpp src/granite/model_files.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)
if(TARGET granite_model_contract_test)
  target_include_directories(granite_model_contract_test PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src")
  add_test(NAME granite.model_contract COMMAND granite_model_contract_test
    "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/model-configs.json")
  set_tests_properties(granite.model_contract PROPERTIES LABELS "granite;cpu;metadata")
endif()

gufo_extension_target(
  NAME granite_session_test
  SOURCES tests/session_test.cpp
  LINK_LIBRARIES
    gufo_granite_hip
    gufo_ext_runtime
    gufo_ext_core
    gufo_ext_cache
    gufo_ext_hip
    hip::host
)
if(TARGET granite_session_test)
  target_include_directories(granite_session_test PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src")
  add_test(NAME granite.session COMMAND granite_session_test)
  set_tests_properties(granite.session PROPERTIES
    LABELS "granite;gpu;hip;gfx1151;cache"
    RESOURCE_LOCK granite_gpu)
endif()

gufo_extension_target(
  NAME granite_runner_probe
  SOURCES tools/runner_probe.cpp
  LINK_LIBRARIES
    gufo_granite_hip
    gufo_ext_runtime
    gufo_ext_core
    gufo_ext_cache
    gufo_ext_hip
    hip::host
)
if(TARGET granite_runner_probe)
  target_include_directories(granite_runner_probe PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src")
endif()

gufo_extension_target(
  NAME granite_decode_probe
  SOURCES tools/decode_probe.cpp
  LINK_LIBRARIES gufo_ext_runtime gufo_ext_core
)

gufo_extension_target(
  NAME granite_batch_runner_probe
  SOURCES tools/batch_runner_probe.cpp
  LINK_LIBRARIES
    gufo_granite_hip
    gufo_ext_runtime
    gufo_ext_core
    gufo_ext_cache
    gufo_ext_hip
    hip::host
)
if(TARGET granite_batch_runner_probe)
  target_include_directories(granite_batch_runner_probe PRIVATE
    "${GUFO_EXTENSION_BUILD_ROOT}/src")
endif()

install(FILES
  "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
  "${GUFO_EXTENSION_BUILD_ROOT}/THIRD_PARTY_NOTICES.md"
  "${GUFO_EXTENSION_BUILD_ROOT}/licenses/aotriton-MIT.txt"
  "${GUFO_EXTENSION_BUILD_ROOT}/licenses/miopen-LICENSE.md"
  "${GUFO_EXTENSION_BUILD_ROOT}/third_party/pytorch-LICENSE"
  "${GUFO_EXTENSION_BUILD_ROOT}/third_party/mlx-vlm-LICENSE"
  DESTINATION share/licenses/gufo/extensions/granite)
