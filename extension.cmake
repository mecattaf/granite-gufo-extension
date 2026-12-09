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
    gufo_ext_core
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
  # Check the declared native packages before any compile: the qualified
  # versions, the headers this extension includes, and the files the
  # manifest's runtime_libraries and install_data name. The host's
  # pkg_check_modules call cached each module's _VERSION, _INCLUDEDIR and
  # _LIBDIR; this only reads files.
  foreach(_granite_module IN ITEMS granite-aotriton granite-miopen)
    if("${${_granite_module}_INCLUDEDIR}" STREQUAL "" OR
       "${${_granite_module}_LIBDIR}" STREQUAL "")
      message(FATAL_ERROR
        "granite: pkg-config module ${_granite_module} defines no includedir or "
        "libdir; use the flake's dependencies output (nix build .#dependencies)")
    endif()
  endforeach()
  foreach(_granite_pin IN ITEMS granite-aotriton=0.14.50 granite-miopen=3.6.1)
    string(REPLACE "=" ";" _granite_pin "${_granite_pin}")
    list(GET _granite_pin 0 _granite_module)
    list(GET _granite_pin 1 _granite_qualified)
    if(NOT "${${_granite_module}_VERSION}" STREQUAL "${_granite_qualified}")
      message(FATAL_ERROR
        "granite: pkg-config module ${_granite_module} has version "
        "'${${_granite_module}_VERSION}', not ${_granite_qualified}. The numerical "
        "qualification and the manifest's runtime_libraries are bound to "
        "${_granite_qualified}; use the flake's dependencies output.")
    endif()
  endforeach()
  # MIOpen reads its system database at <its library directory>/../share/miopen/db.
  get_filename_component(_granite_miopen_root "${granite-miopen_LIBDIR}" DIRECTORY)
  foreach(_granite_check IN ITEMS
      "FILE|${granite-aotriton_INCLUDEDIR}/aotriton/flash.h|the AOTriton header"
      "FILE|${granite-aotriton_LIBDIR}/libaotriton_v2.so.0.14.50|runtime_libraries"
      "DIRECTORY|${granite-aotriton_LIBDIR}/aotriton.images|install_data lib/aotriton.images"
      "FILE|${granite-aotriton_LIBDIR}/aotriton.images/amd-gfx115x/flash/attn_fwd.zip|install_data lib/aotriton.images"
      "FILE|${granite-miopen_INCLUDEDIR}/miopen/miopen.h|the MIOpen header"
      "FILE|${granite-miopen_INCLUDEDIR}/miopen/config.h|the MIOpen build configuration"
      "FILE|${granite-miopen_LIBDIR}/libMIOpen.so.1|runtime_libraries"
      "FILE|${granite-miopen_LIBDIR}/libMIOpenCKGroupedConv_gfx1151.so|runtime_libraries"
      "DIRECTORY|${_granite_miopen_root}/share/miopen/db|install_data share/miopen/db")
    string(REPLACE "|" ";" _granite_check "${_granite_check}")
    list(GET _granite_check 0 _granite_kind)
    list(GET _granite_check 1 _granite_path)
    list(GET _granite_check 2 _granite_field)
    if(_granite_kind STREQUAL "DIRECTORY")
      if(IS_DIRECTORY "${_granite_path}")
        continue()
      endif()
    elseif(EXISTS "${_granite_path}" AND NOT IS_DIRECTORY "${_granite_path}")
      continue()
    endif()
    message(FATAL_ERROR
      "granite: missing ${_granite_path} (${_granite_field}). The declared "
      "pkg-config modules must describe the flake's dependencies output "
      "(nix build .#dependencies) or an installation with the same files.")
  endforeach()
  # Without user databases MIOpen writes nothing under $HOME; the installed
  # config.h records that build option.
  file(STRINGS "${granite-miopen_INCLUDEDIR}/miopen/config.h" _granite_miopen_userdb
    REGEX "^#define[ \t]+MIOPEN_DISABLE_USERDB[ \t]+1[ \t]*$")
  if(NOT _granite_miopen_userdb)
    message(FATAL_ERROR
      "granite: granite-miopen must be built with -DMIOPEN_DISABLE_USERDB=ON "
      "(nix/miopen-source.nix does this). Otherwise MIOpen keeps its Find "
      "database and kernel cache under $HOME/.config/miopen and "
      "$HOME/.cache/miopen.")
  endif()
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
