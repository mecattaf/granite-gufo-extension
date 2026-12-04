{ lib, stdenvNoCC, stdenv, fetchurl, unzip, patchelf,
  hipRuntime, rocmRuntime, comgr, rocblas, hipblaslt }:

let
  runtime = [ hipRuntime rocmRuntime comgr rocblas hipblaslt stdenv.cc.cc.lib ];
  wheel = name: hash: fetchurl {
    inherit hash;
    name = "${name}-10.1.0-py3-none-linux_x86_64.whl";
    url = "https://stable.repo.amd.com/rocm/core/whl-next/${builtins.replaceStrings [ "_" ] [ "-" ] name}/${name}-10.1.0-py3-none-linux_x86_64.whl";
  };
  libraries = wheel "rocm_sdk_libraries" "sha256-/7NtXh2X6WwZEFKhDDmhp6TdtNpKiNMWarS/e/25TPY=";
  device = wheel "rocm_sdk_device_gfx1151" "sha256-5OTZuaUCDQuXGuyVbwJFFM7TuoCFeq18Qu9Xvunrul8=";
  core = wheel "rocm_sdk_core" "sha256-oaJDMzSsYaUmxrri9Y9rvJtSX1qeAI52oaSNB/ZPBwM=";
  devel = wheel "rocm_sdk_devel" "sha256-Ba5aId+JCcN+aS3XRHfOWLCDp0C+iz2Fe0OrCAjvSho=";
in
stdenvNoCC.mkDerivation {
  pname = "granite-miopen";
  version = "3.6.1";
  # Native MIOpen only, from the exact ROCm 10.1 wheels used by the independent
  # Torch 2.13 reference. The matching headers live in the devel wheel's tar.
  src = libraries;
  nativeBuildInputs = [ unzip patchelf ];
  dontUnpack = true;
  dontConfigure = true;
  dontBuild = true;
  dontStrip = true;
  dontPatchELF = true;
  installPhase = ''
    runHook preInstall
    unzip -q "$src" '_rocm_sdk_libraries/lib/libMIOpen.so.1' -d extracted
    unzip -q ${device} '_rocm_sdk_libraries/lib/libMIOpenCKGroupedConv_gfx1151.so' \
      '_rocm_sdk_libraries/share/miopen/db/*' \
      '_rocm_sdk_libraries/.kpack/miopen_lib_gfx1151.kpack' -d extracted
    unzip -q ${core} '_rocm_sdk_core/lib/libroctx64.so.4' \
      '_rocm_sdk_core/lib/rocm_sysdeps/lib/librocm_sysdeps_bz2.so' \
      '_rocm_sdk_core/lib/rocm_sysdeps/lib/librocm_sysdeps_zstd.so.1' \
      '_rocm_sdk_core/lib/rocm_sysdeps/lib/librocm_sysdeps_sqlite3.so' -d extracted
    unzip -q ${devel} 'rocm_sdk_devel/_devel.tar' -d extracted
    mkdir headers
    tar -xf extracted/rocm_sdk_devel/_devel.tar -C headers --strip-components=1 \
      _rocm_sdk_devel/include/miopen _rocm_sdk_devel/share/doc/miopen-hip/LICENSE.md
    mkdir -p "$out/include" "$out/lib/pkgconfig" "$out/share/licenses/granite-miopen"
    cp -R headers/include/miopen "$out/include/"
    cp extracted/_rocm_sdk_libraries/lib/libMIOpen*.so* "$out/lib/"
    cp extracted/_rocm_sdk_core/lib/libroctx64.so.4 "$out/lib/"
    cp extracted/_rocm_sdk_core/lib/rocm_sysdeps/lib/*.so* "$out/lib/"
    ln -s libMIOpen.so.1 "$out/lib/libMIOpen.so"
    cp -R extracted/_rocm_sdk_libraries/share/miopen "$out/share/"
    cp -R extracted/_rocm_sdk_libraries/.kpack "$out/"
    cp headers/share/doc/miopen-hip/LICENSE.md "$out/share/licenses/granite-miopen/"
    for library in "$out"/lib/*.so*; do
      if [ ! -L "$library" ]; then
        patchelf --set-rpath "$out/lib:${lib.makeLibraryPath runtime}" "$library"
      fi
    done
    cat > "$out/lib/pkgconfig/granite-miopen.pc" <<EOF
    prefix=$out
    includedir=\''${prefix}/include
    libdir=\''${prefix}/lib
    Name: granite-miopen
    Description: Native MIOpen 3.6.1, rocm-libraries git 39d8d60365d2272a5366f76ccb3bfba24b219eaf, gfx1151
    Version: 3.6.1
    Libs: -L\''${libdir} -lMIOpen
    Cflags: -I\''${includedir}
    EOF
    runHook postInstall
  '';
  meta = {
    description = "Standalone pinned native MIOpen library, headers and gfx1151 convolution kernels";
    homepage = "https://github.com/ROCm/rocm-libraries/tree/39d8d60365d2272a5366f76ccb3bfba24b219eaf/projects/miopen";
    license = [ lib.licenses.mit lib.licenses.asl20 ];
    platforms = [ "x86_64-linux" ];
    sourceProvenance = [ lib.sourceTypes.binaryNativeCode ];
  };
}
