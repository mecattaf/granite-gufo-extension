{
  description = "Native IBM Granite Docling V2 2B and Vision 5.0 4B for Gufo API 0.3.111";
  inputs.gufo.url = "github:gufo-org/gufo/1669d55ce5bafff8d06dbdddb46647b247c36bf8";
  inputs.nixpkgs.follows = "gufo/nixpkgs";

  outputs = { self, gufo, nixpkgs }:
    let
      system = "x86_64-linux";
      pkgs = nixpkgs.legacyPackages.${system};
      engine = gufo.packages.${system}.release;
      # Gufo's SDK records no Rust toolchain. Use the pinned Gufo release's own
      # rust-toolchain.toml through its locked rust-overlay input, and declare
      # it to the tokenizer as the pkg-config module granite-rust-toolchain.
      rustToolchainFile = "${gufo}/rust-toolchain.toml";
      rustChannel = (builtins.fromTOML (builtins.readFile rustToolchainFile)).toolchain.channel;
      rustToolchain = (import nixpkgs {
        inherit system;
        overlays = [ gufo.inputs.rust-overlay.overlays.default ];
      }).rust-bin.fromRustupToolchainFile rustToolchainFile;
      rustToolchainPkgConfig = pkgs.runCommand "granite-rust-toolchain-${rustChannel}" { } ''
        mkdir -p "$out/lib/pkgconfig"
        cat > "$out/lib/pkgconfig/granite-rust-toolchain.pc" <<EOF
        prefix=${rustToolchain}
        bindir=\''${prefix}/bin
        Name: granite-rust-toolchain
        Description: Rust ${rustChannel} (cargo, rustc) of the pinned Gufo release, for the Granite tokenizer
        Version: ${rustChannel}
        EOF
      '';
      cargoDeps = pkgs.rustPlatform.importCargoLock {
        lockFile = ./src/granite/tokenizer-rs/Cargo.lock;
      };
      aotriton = pkgs.callPackage ./nix/aotriton-source.nix {
        hipRuntime = engine.rocmPackages.clr;
        deviceLibs = engine.rocmPackages.rocm-device-libs;
      };
      miopen = pkgs.callPackage ./nix/miopen-source.nix {
        miopen = engine.rocmPackages.miopen;
      };
      dependencies = pkgs.symlinkJoin {
        name = "granite-native-build-dependencies";
        # The toolchain itself is joined too, so result-dependencies/bin/cargo
        # exists and a --define-prefix lookup still finds bin/cargo.
        paths = [ aotriton miopen rustToolchain rustToolchainPkgConfig ];
      };
      # Use Gufo's own installer and exact release SDK. The extra setup supplies
      # declared native dependencies and Cargo's locked sources, all offline.
      modules = pkgs.runCommand "gufo-granite-modules-0.1.3" {
        nativeBuildInputs = [ pkgs.pkg-config ];
      } ''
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
      package = pkgs.runCommand "gufo-granite-0.1.3" {
        nativeBuildInputs = [ pkgs.makeWrapper ];
        passthru = { inherit engine modules aotriton miopen cargoDeps rustToolchain; };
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
        rust-toolchain = rustToolchain;
      };
      devShells.${system}.default = pkgs.mkShell {
        inputsFrom = [ gufo.devShells.${system}.default ];
        packages = [ aotriton miopen rustToolchain ];
        PKG_CONFIG_LIBDIR = "${dependencies}/lib/pkgconfig";
      };
    };
}
