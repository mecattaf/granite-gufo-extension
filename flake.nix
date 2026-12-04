{
  description = "Native IBM Granite Docling V2 2B and Vision 5.0 4B for Gufo 0.39.0";
  inputs.gufo.url = "github:gufo-org/gufo/ca42c1761cc900cd823961e58d9c02ee9bf86133";
  inputs.nixpkgs.follows = "gufo/nixpkgs";

  outputs = { self, gufo, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = nixpkgs.legacyPackages.${system};
      engine = gufo.packages.${system}.release;
      cargoDeps = pkgs.rustPlatform.importCargoLock {
        lockFile = ./src/granite/tokenizer-rs/Cargo.lock;
      };
      aotriton = pkgs.callPackage ./nix/aotriton.nix {
        hipRuntime = engine.rocmPackages.clr;
        rocmRuntime = engine.rocmRuntime;
      };
      miopen = pkgs.callPackage ./nix/miopen.nix {
        hipRuntime = engine.rocmPackages.clr;
        rocmRuntime = engine.rocmRuntime;
        comgr = engine.rocmPackages.rocm-comgr;
        inherit (engine.rocmPackages) rocblas hipblaslt;
      };
      dependencies = pkgs.symlinkJoin {
        name = "granite-native-build-dependencies";
        paths = [ aotriton miopen ];
      };
      # Use Gufo's own installer and exact release SDK. The extra setup supplies
      # declared native dependencies and Cargo's locked sources, all offline.
      modules = pkgs.runCommand "gufo-granite-modules-0.1.0" {
        nativeBuildInputs = [ pkgs.pkg-config ];
      } ''
        export HOME="$TMPDIR"
        export CARGO_HOME="$TMPDIR/cargo-home"
        mkdir -p "$CARGO_HOME"
        cat > "$CARGO_HOME/config.toml" <<CARGO_CONFIG
        [source.crates-io]
        replace-with = "vendored-sources"
        [source.vendored-sources]
        directory = "${cargoDeps}"
        [net]
        offline = true
        CARGO_CONFIG
        export PKG_CONFIG_LIBDIR=${dependencies}/lib/pkgconfig
        export GUFO_SDK_DIR=${engine.sdk}/lib/gufo/sdk
        export GUFO_EXTENSIONS_DIR=$out
        ${engine}/bin/gufo extension install ${self} --yes
        rm -f "$out/.lock"
        ${engine}/bin/gufo extension list
      '';
      package = pkgs.runCommand "gufo-granite-0.39.0" {
        nativeBuildInputs = [ pkgs.makeWrapper ];
        passthru = { inherit engine modules aotriton miopen cargoDeps; };
        meta.mainProgram = "gufo";
      } ''
        mkdir -p "$out/bin"
        makeWrapper ${engine}/bin/gufo "$out/bin/gufo" \
          --set-default GUFO_EXTENSIONS_DIR ${modules}
      '';
    in {
      packages.${system} = {
        default = package;
        inherit modules aotriton miopen dependencies;
        cargo-deps = cargoDeps;
      };
      devShells.${system}.default = pkgs.mkShell {
        inputsFrom = [ gufo.devShells.${system}.default ];
        packages = [ aotriton miopen ];
        PKG_CONFIG_LIBDIR = "${dependencies}/lib/pkgconfig";
      };
    };
}
