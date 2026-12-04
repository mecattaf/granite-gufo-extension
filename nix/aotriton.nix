{ lib, stdenvNoCC, stdenv, fetchurl, unzip, patchelf, xz, hipRuntime, rocmRuntime }:

let
  runtime = [ hipRuntime rocmRuntime xz stdenv.cc.cc.lib ];
  images = fetchurl {
    name = "amd_torch_device_gfx115x-2.13.0+rocm10.1.0-cp313-cp313-linux_x86_64.whl";
    url = "https://stable.repo.amd.com/rocm/pytorch/whl-next/amd-torch-device-gfx115x/amd_torch_device_gfx115x-2.13.0%2Brocm10.1.0-cp313-cp313-linux_x86_64.whl";
    hash = "sha256-/sAfKmSZuKpjElRAVIn/2OG+5qMVc67VWOa2mIhQ7eA=";
  };
in
stdenvNoCC.mkDerivation {
  pname = "granite-aotriton";
  version = "0.14.50";
  # This is the exact native AOTriton library used by the independent Torch
  # 2.13.0 / ROCm 10.1 reference. No Python or Torch code is installed.
  src = fetchurl {
    name = "torch-2.13.0+rocm10.1.0-cp313-cp313-linux_x86_64.whl";
    url = "https://stable.repo.amd.com/rocm/pytorch/whl-next/torch/torch-2.13.0%2Brocm10.1.0-cp313-cp313-linux_x86_64.whl";
    hash = "sha256-m3Egqm1fvi+EkBEFvjYn023REc+mYCBPi2FJ7I+3AP8=";
  };
  nativeBuildInputs = [ unzip patchelf ];
  dontUnpack = true;
  dontConfigure = true;
  dontBuild = true;
  dontStrip = true;
  dontPatchELF = true;
  installPhase = ''
    runHook preInstall
    unzip -q "$src" 'torch/include/aotriton/*' \
      'torch/lib/libaotriton_v2.so*' \
      'torch-*.dist-info/licenses/*' -d extracted
    unzip -q ${images} \
      'torch/lib/aotriton.images/amd-gfx115x/__signature__' \
      'torch/lib/aotriton.images/amd-gfx115x/flash/attn_fwd.zip' \
      -d extracted
    mkdir -p "$out/include" "$out/lib/pkgconfig" "$out/share/licenses/granite-aotriton"
    cp -R extracted/torch/include/aotriton "$out/include/"
    cp extracted/torch/lib/libaotriton_v2.so.0.14.50 "$out/lib/"
    ln -s libaotriton_v2.so.0.14.50 "$out/lib/libaotriton_v2.so"
    cp -R extracted/torch/lib/aotriton.images "$out/lib/"
    patchelf --set-rpath '${lib.makeLibraryPath runtime}' "$out/lib/libaotriton_v2.so.0.14.50"
    cp ${../licenses/aotriton-MIT.txt} "$out/share/licenses/granite-aotriton/LICENSE"
    cp -R extracted/torch-*.dist-info/licenses "$out/share/licenses/granite-aotriton/wheel-notices"
    cat > "$out/lib/pkgconfig/granite-aotriton.pc" <<EOF
    prefix=$out
    includedir=\''${prefix}/include
    libdir=\''${prefix}/lib
    Name: granite-aotriton
    Description: AOTriton 0.14.50, git 7a6963a7265d2cf0fc48c6a63464386134d32483, native gfx115x
    Version: 0.14.50
    Libs: -L\''${libdir} -laotriton_v2
    Cflags: -I\''${includedir}
    EOF
    runHook postInstall
  '';
  meta = {
    description = "Standalone AOTriton native library and gfx115x kernel images from the pinned AMD wheel";
    homepage = "https://github.com/ROCm/aotriton/tree/7a6963a7265d2cf0fc48c6a63464386134d32483";
    license = lib.licenses.mit;
    platforms = [ "x86_64-linux" ];
    sourceProvenance = [ lib.sourceTypes.binaryNativeCode ];
  };
}
