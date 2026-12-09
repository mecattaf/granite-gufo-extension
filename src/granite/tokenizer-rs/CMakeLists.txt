# Parent: add_subdirectory(src/granite/tokenizer-rs), then link
# granite_hf_tokenizer together with tokenizer.cpp and gufo_ext_runtime.
# Gufo's SDK records no Rust toolchain. Cargo and rustc come only from the
# declared pkg-config module granite-rust-toolchain, whose prefix is a Rust
# toolchain root; the flake's dependencies output pins the Gufo release's own
# rust-toolchain.toml. The host's pkg_check_modules call caches its
# granite-rust-toolchain_PREFIX and _VERSION, so nothing runs pkg-config here.
# Prepare Cargo.lock dependencies explicitly before configure (or set
# CARGO_HOME to Nix's vendored dependency tree). Build never downloads.
set(_granite_rust_prefix "${granite-rust-toolchain_PREFIX}")
set(_granite_rust_version "${granite-rust-toolchain_VERSION}")
if(_granite_rust_prefix STREQUAL "")
  message(FATAL_ERROR
    "granite: pkg-config module granite-rust-toolchain defines no prefix; use "
    "the flake's dependencies output (nix build .#dependencies) or write a .pc "
    "whose prefix is a Rust toolchain root containing bin/cargo and bin/rustc")
endif()
# Cargo.lock is version 4, which needs Cargo 1.78 or newer.
if(_granite_rust_version VERSION_LESS 1.78)
  message(FATAL_ERROR
    "granite: granite-rust-toolchain has version '${_granite_rust_version}'; "
    "Cargo.lock version 4 needs Rust 1.78 or newer")
endif()
foreach(_granite_tool IN ITEMS cargo rustc)
  string(TOUPPER "GRANITE_${_granite_tool}" _granite_variable)
  # Search the declared toolchain only, on every configure: not PATH, not the
  # SDK profile's prefixes and not a cache entry from an earlier configure.
  unset(${_granite_variable} CACHE)
  find_program(${_granite_variable} ${_granite_tool}
    PATHS "${_granite_rust_prefix}/bin" NO_DEFAULT_PATH NO_CACHE)
  if(NOT ${_granite_variable})
    message(FATAL_ERROR
      "granite: no ${_granite_tool} in ${_granite_rust_prefix}/bin, the prefix of "
      "pkg-config module granite-rust-toolchain. Gufo's SDK provides no Rust "
      "toolchain; point that module at one (nix build .#dependencies)")
  endif()
endforeach()
message(STATUS "granite: Rust ${_granite_rust_version}: ${GRANITE_CARGO}, ${GRANITE_RUSTC}")

# Cargo --frozen never downloads, so check before any compile that the locked
# crates.io packages were prepared. This only reads files. A configured source
# replacement (the flake's vendored CARGO_HOME config, `cargo vendor`, a mirror)
# is trusted as is; cargo itself then reports anything it lacks.
if(NOT "$ENV{CARGO_HOME}" STREQUAL "")
  set(_granite_cargo_home "$ENV{CARGO_HOME}")
else()
  set(_granite_cargo_home "$ENV{HOME}/.cargo")
endif()
set(_granite_cargo_replaced FALSE)
if(NOT "$ENV{CARGO_SOURCE_CRATES_IO_REPLACE_WITH}" STREQUAL "")
  set(_granite_cargo_replaced TRUE)
endif()
# The configuration files cargo reads when run from this directory.
set(_granite_cargo_configs
  "${_granite_cargo_home}/config.toml" "${_granite_cargo_home}/config")
set(_granite_directory "${CMAKE_CURRENT_SOURCE_DIR}")
while(TRUE)
  list(APPEND _granite_cargo_configs
    "${_granite_directory}/.cargo/config.toml" "${_granite_directory}/.cargo/config")
  get_filename_component(_granite_parent "${_granite_directory}" DIRECTORY)
  if("${_granite_parent}" STREQUAL "" OR
     "${_granite_parent}" STREQUAL "${_granite_directory}")
    break()
  endif()
  set(_granite_directory "${_granite_parent}")
endwhile()
foreach(_granite_config IN LISTS _granite_cargo_configs)
  if(EXISTS "${_granite_config}" AND NOT IS_DIRECTORY "${_granite_config}")
    file(STRINGS "${_granite_config}" _granite_replace
      REGEX "^[ \t]*replace-with[ \t]*=")
    if(_granite_replace)
      set(_granite_cargo_replaced TRUE)
      break()
    endif()
  endif()
endforeach()
if(NOT _granite_cargo_replaced)
  # Each [[package]] lists name, version and, for crates.io, its source.
  file(STRINGS "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.lock" _granite_lock
    REGEX "^(name|version|source) = ")
  set(_granite_name "")
  set(_granite_version "")
  set(_granite_missing "")
  foreach(_granite_line IN LISTS _granite_lock)
    if(_granite_line MATCHES "^name = \"([^\"]+)\"$")
      set(_granite_name "${CMAKE_MATCH_1}")
      set(_granite_version "")
    elseif(_granite_line MATCHES "^version = \"([^\"]+)\"$")
      set(_granite_version "${CMAKE_MATCH_1}")
    elseif(_granite_line STREQUAL
             "source = \"registry+https://github.com/rust-lang/crates.io-index\""
           AND NOT "${_granite_name}" STREQUAL ""
           AND NOT "${_granite_version}" STREQUAL "")
      set(_granite_crate "${_granite_name}-${_granite_version}")
      file(GLOB _granite_found
        "${_granite_cargo_home}/registry/cache/*/${_granite_crate}.crate")
      if(NOT _granite_found)
        file(GLOB _granite_found
          "${_granite_cargo_home}/registry/src/*/${_granite_crate}/.cargo-ok")
      endif()
      if(NOT _granite_found)
        list(APPEND _granite_missing "${_granite_crate}")
      endif()
    endif()
  endforeach()
  list(LENGTH _granite_missing _granite_missing_count)
  if(_granite_missing_count GREATER 0)
    list(SUBLIST _granite_missing 0 10 _granite_shown)
    list(JOIN _granite_shown ", " _granite_shown)
    if(_granite_missing_count GREATER 10)
      string(APPEND _granite_shown ", ...")
    endif()
    message(FATAL_ERROR
      "granite: ${_granite_missing_count} crates.io packages locked in Cargo.lock "
      "are not prepared in ${_granite_cargo_home}/registry: ${_granite_shown}.\n"
      "The tokenizer builds offline by design (cargo --frozen). Prepare them "
      "once with the declared toolchain, from the extension's source directory:\n"
      "  RUSTC=${GRANITE_RUSTC} ${GRANITE_CARGO} fetch --locked "
      "--manifest-path src/granite/tokenizer-rs/Cargo.toml\n"
      "(this configure read ${CMAKE_CURRENT_SOURCE_DIR}/Cargo.lock), or "
      "configure a Cargo source replacement such as a vendored directory.")
  endif()
endif()
set(_granite_cargo_dir "${CMAKE_CURRENT_BINARY_DIR}/cargo")
set(_granite_tokenizer_archive "${_granite_cargo_dir}/release/libgranite_tokenizer.a")
set(_granite_cargo_flags --frozen)
add_custom_command(
  OUTPUT "${_granite_tokenizer_archive}"
  COMMAND "${CMAKE_COMMAND}" -E env CARGO_TARGET_DIR=${_granite_cargo_dir}
          RUSTC=${GRANITE_RUSTC}
          CC=${CMAKE_C_COMPILER}
          CXX=${CMAKE_CXX_COMPILER}
          AR=${CMAKE_AR}
          CARGO_TARGET_X86_64_UNKNOWN_LINUX_GNU_LINKER=${CMAKE_C_COMPILER}
          RUSTFLAGS=-Crelocation-model=pic
          "${GRANITE_CARGO}" build --manifest-path "${CMAKE_CURRENT_SOURCE_DIR}/Cargo.toml"
          --release ${_granite_cargo_flags}
  DEPENDS Cargo.toml Cargo.lock src/lib.rs
  WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  COMMENT "Building the Granite tokenizer with cargo --frozen (offline; uses crates prepared by cargo fetch --locked or a vendored source)"
  VERBATIM)
add_custom_target(granite_hf_tokenizer_build DEPENDS "${_granite_tokenizer_archive}")
add_library(granite_hf_tokenizer STATIC IMPORTED GLOBAL)
set_target_properties(granite_hf_tokenizer PROPERTIES IMPORTED_LOCATION "${_granite_tokenizer_archive}")
add_dependencies(granite_hf_tokenizer granite_hf_tokenizer_build)
find_package(Threads REQUIRED)
target_link_libraries(granite_hf_tokenizer INTERFACE Threads::Threads ${CMAKE_DL_LIBS})
if(UNIX)
  target_link_libraries(granite_hf_tokenizer INTERFACE m)
endif()
