{ lib, fetchFromGitHub, miopen }:

# Reuse the exact Gufo release's native ROCm recipe and toolchain.  Its
# gfx1151 build does not fetch a precompiled KDB (there is no gfx1151 KDB in
# that recipe), and its ordinary HIPRTC path compiles readable kernel source.
# This is kept separate from the local wheel control until numeric qualification.
miopen.overrideAttrs (old: {
  pname = "granite-miopen-source";
  version = "3.6.1";
  src = fetchFromGitHub {
    owner = "ROCm";
    repo = "rocm-libraries";
    rev = "39d8d60365d2272a5366f76ccb3bfba24b219eaf";
    sparseCheckout = [ "projects/miopen" "shared" ];
    fetchSubmodules = true;
    hash = "sha256-pIo0QeVJ64Abte5u319kd2O6gjHIOtMkBo3h4thpzDo=";
  };
  # The pinned reference config has MIOPEN_USE_MLIR=0.  Do not build an unused
  # second MLIR compiler stack merely because the general Nixpkgs recipe
  # offers that optional dependency.
  buildInputs = lib.filter
    (input: (input.pname or "") != "rocmlir-rock") old.buildInputs;
  cmakeFlags = old.cmakeFlags ++ [ (lib.cmakeBool "MIOPEN_USE_MLIR" false) ];
  # Four jobs is the limit for the shared Strix build host.  Retain the native
  # flags, including CK, rocBLAS, hipBLASLt, HIPRTC, COMGR and RNE bfloat16.
  enableParallelBuilding = true;
  preBuild = (old.preBuild or "") + ''
    export NIX_BUILD_CORES=4
  '';
  postInstall = (old.postInstall or "") + ''
    mkdir -p "$out/lib/pkgconfig" "$out/share/licenses/granite-miopen"
    cp ../LICENSE.md "$out/share/licenses/granite-miopen/"
    cat > "$out/lib/pkgconfig/granite-miopen.pc" <<EOF
    prefix=$out
    includedir=\''${prefix}/include
    libdir=\''${prefix}/lib
    Name: granite-miopen
    Description: Source-built native MIOpen 3.6.1, rocm-libraries 39d8d603, gfx1151
    Version: 3.6.1
    Libs: -L\''${libdir} -lMIOpen
    Cflags: -I\''${includedir}
    EOF
  '';
  meta = old.meta // {
    description = "Source-built MIOpen 3.6.1 for native Granite Vision on Gufo";
    homepage = "https://github.com/ROCm/rocm-libraries/tree/39d8d60365d2272a5366f76ccb3bfba24b219eaf/projects/miopen";
    sourceProvenance = [ lib.sourceTypes.fromSource ];
  };
})
