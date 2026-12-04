{ lib, python313Packages, fetchFromGitHub, cmake, ninja, gitMinimal, nlohmann_json,
  llvm, deviceLibs }:

python313Packages.buildPythonPackage {
  pname = "granite-aotriton-triton";
  version = "3.8.0+gitaa3cf1a1.aotriton0.14";
  pyproject = true;
  src = fetchFromGitHub {
    owner = "ROCmSoftwarePlatform";
    repo = "triton";
    rev = "aa3cf1a1601f19ac254946bf891a7c002803b30a";
    hash = "sha256-N6z5XnMg1I2VvKQkjTTwpPdLXgH20dPOgULxKhPLuvU=";
  };
  build-system = with python313Packages; [ setuptools wheel pybind11 ];
  nativeBuildInputs = [ cmake ninja gitMinimal ];
  dependencies = with python313Packages; [ filelock setuptools ];
  dontUseCmakeConfigure = true;
  env = {
    TRITON_OFFLINE_BUILD = "1";
    TRITON_BUILD_PROTON = "OFF";
    TRITON_WHEEL_VERSION_SUFFIX = "+gitaa3cf1a1.aotriton0.14";
    LLVM_SYSPATH = "${llvm}";
    JSON_SYSPATH = "${nlohmann_json}";
    TRITON_APPEND_CMAKE_ARGS = "-DLLVM_ENABLE_WERROR=OFF -DLLD_DIR=${llvm}/lib/cmake/lld";
  };
  postPatch = ''
    substituteInPlace pyproject.toml --replace-fail '"cmake==4.0"' '"cmake>=4.0"'
    # This is a build-time AMD compiler, not a general CUDA installation.
    # setup.py otherwise hardcodes both backends even when CMake selects AMD.
    substituteInPlace setup.py \
      --replace-fail 'BackendInstaller.copy(["nvidia", "amd"])' 'BackendInstaller.copy(["amd"])'
    rm third_party/nvidia/backend/lib/*.bc
    # Upstream carries opaque AMD device bitcode in its source archive.
    # Replace it with Gufo's declared source-built ROCm device libraries.
    rm third_party/amd/backend/lib/*.bc
    cp ${deviceLibs}/amdgcn/bitcode/ocml.bc third_party/amd/backend/lib/ocml.bc
    cp ${deviceLibs}/amdgcn/bitcode/ockl.bc third_party/amd/backend/lib/ockl.bc
  '';
  preBuild = ''
    export TRITON_HOME="$TMPDIR/triton"
    export PIP_CACHE_DIR="$TMPDIR/pip-cache"
    export MAX_JOBS="$NIX_BUILD_CORES"
  '';
  pythonRemoveDeps = [ "cmake" "lit" ];
  pythonImportsCheck = [ "triton" "triton.language" ];
  doCheck = false;
  meta = {
    description = "Source-built exact Triton compiler for AOTriton 0.14.50";
    license = lib.licenses.mit;
    platforms = [ "x86_64-linux" ];
    sourceProvenance = [ lib.sourceTypes.fromSource ];
  };
}
