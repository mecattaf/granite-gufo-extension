# Reference executable for an equal-runtime Gufo/Loom benchmark only.
# This published wheel is not a dependency of the native Granite extension.
let
  source = builtins.fetchTree {
    type = "github";
    owner = "NixOS";
    repo = "nixpkgs";
    rev = "7687e73ff4391c39d61e37f5628756e47bfb0cdf";
    narHash = "sha256-jUnXp3BS27F5TjsJ9xoY1wd+FWLFX8XU2AI+4c2gSBo=";
  };
  pkgs = import source.outPath { system = "x86_64-linux"; };
in
pkgs.stdenv.mkDerivation rec {
  pname = "hrx-loom-reference";
  version = "0.2.0";
  src = pkgs.fetchurl {
    url = "https://files.pythonhosted.org/packages/2a/d5/4bf52ac2c2f4c94530233d6dc19c7247462d9279731f6553e8de15e59d4a/hrx_loom-0.2.0-py3-none-manylinux_2_39_x86_64.whl";
    sha256 = "5148f9e3a264af400ec4bae38bd7b06bf551d28cc33b7a61d67f7bcefa590438";
  };
  nativeBuildInputs = [ pkgs.unzip pkgs.autoPatchelfHook ];
  buildInputs = [ pkgs.stdenv.cc.cc.lib ];
  dontConfigure = true;
  dontBuild = true;
  dontStrip = true;
  unpackPhase = ''
    runHook preUnpack
    unzip -q "$src"
    runHook postUnpack
  '';
  installPhase = ''
    runHook preInstall
    scripts=hrx_loom-${version}.data/scripts
    install -Dm755 -t "$out/lib/hrx-loom" "$scripts"/*
    mkdir -p "$out/bin"
    for tool in "$scripts"/*; do
      name="$(basename "$tool")"
      case "$name" in
        *.so) ;;
        *) ln -s "../lib/hrx-loom/$name" "$out/bin/$name" ;;
      esac
    done
    install -Dm644 -t "$out/share/licenses/hrx-loom" \
      hrx_loom-${version}.dist-info/licenses/LICENSE
    runHook postInstall
  '';
  doInstallCheck = true;
  installCheckPhase = ''
    runHook preInstallCheck
    "$out/bin/loom-serve" --version
    "$out/bin/loom-serve" --help >/dev/null
    runHook postInstallCheck
  '';
  meta.mainProgram = "loom-serve";
}
