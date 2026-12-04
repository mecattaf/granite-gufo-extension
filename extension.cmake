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
    src/granite/session.cpp
    src/granite/runner.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_ext_hip
    hip::host
    roc::hipblaslt
    PkgConfig::granite-aotriton
)

if(TARGET gufo_granite_hip)
  add_subdirectory("${GUFO_EXTENSION_BUILD_ROOT}/src/granite/tokenizer-rs"
                   "${CMAKE_CURRENT_BINARY_DIR}/tokenizer-rs")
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
      src/granite/vision.hip
    OPTIONS -O3 -fno-fast-math -ffp-contract=off)
endif()

install(FILES
  "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
  "${GUFO_EXTENSION_BUILD_ROOT}/THIRD_PARTY_NOTICES.md"
  "${GUFO_EXTENSION_BUILD_ROOT}/licenses/aotriton-MIT.txt"
  DESTINATION share/licenses/gufo/extensions/granite)
