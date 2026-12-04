cmake_minimum_required(VERSION 3.27)
set(GRANITE_SDK "/nix/store/vg6c4qn1x998fsi7hp372a2ji6g0gkg2-gufo-0.39.0-sdk/lib/gufo/sdk" CACHE PATH "Exact installed Gufo SDK")
include("${GRANITE_SDK}/profile.cmake")
set(CMAKE_HIP_FLAGS "${CMAKE_HIP_FLAGS} --rocm-path=${CMAKE_HIP_COMPILER_ROCM_ROOT} --rocm-device-lib-path=${GUFO_SDK_HIP_DEVICE_LIB_PATH}")
project(granite_vision_probe LANGUAGES CXX HIP)
add_subdirectory(../native native EXCLUDE_FROM_ALL)
add_executable(vision_probe
  ../../tools/vision_probe.cpp
  ../../src/granite/vision.hip
  ../../src/granite/patch_convolution.cpp
  ../../src/granite/image.cpp)
find_package(PkgConfig REQUIRED)
pkg_check_modules(GRANITE_MIOPEN REQUIRED IMPORTED_TARGET granite-miopen)
target_compile_features(vision_probe PRIVATE cxx_std_20)
set_target_properties(vision_probe PROPERTIES HIP_STANDARD 20 HIP_STANDARD_REQUIRED YES)
target_link_libraries(vision_probe PRIVATE granite_native PkgConfig::GRANITE_MIOPEN)
