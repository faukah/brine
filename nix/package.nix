{
  lib,
  stdenv,
  craneLib,
  libx11,
  libxcursor,
  libxi,
  libxkbcommon,
  vulkan-loader,
  wayland,
}: let
  fs = lib.fileset;
  root = ../.;
  src = fs.toSource {
    inherit root;
    fileset = fs.unions [
      ../src
      (fs.maybeMissing ../tests)
      ../Cargo.toml
      ../Cargo.lock
      ../.clippy.toml
      ../.rustfmt.toml
      ../.taplo.toml
      ../.deny.toml
    ];
  };
  commonArgs = {
    inherit src;
    strictDeps = true;
  };
  cargoArtifacts = craneLib.buildDepsOnly commonArgs;
  # winit and wgpu dlopen these rather than linking them.
  runtimeLibs = [
    libx11
    libxcursor
    libxi
    libxkbcommon
    vulkan-loader
    wayland
  ];
in
  craneLib.buildPackage (commonArgs
    // {
      inherit cargoArtifacts;
      postFixup = lib.optionalString stdenv.hostPlatform.isLinux ''
        patchelf --add-rpath ${lib.makeLibraryPath runtimeLibs} $out/bin/brine
      '';
      passthru = {inherit cargoArtifacts runtimeLibs;};
      meta.mainProgram = "brine";
    })
