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
