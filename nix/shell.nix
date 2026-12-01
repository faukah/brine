{
  lib,
  mkShell,
  package,
  toolchain,
  rustfmt,
  cargo-deny,
  taplo,
  imagemagick,
  nushell,
}:
mkShell {
  strictDeps = true;
  inputsFrom = [package];
  nativeBuildInputs = [
    rustfmt
    toolchain
    cargo-deny
    taplo
    # scripts/search.nu reads frames with it
    imagemagick
    nushell
  ];

  env = {
    RUST_SRC_PATH = "${toolchain}/lib/rustlib/src/rust/library";
    # winit and wgpu dlopen these rather than linking them.
    LD_LIBRARY_PATH = lib.makeLibraryPath package.runtimeLibs;
  };
}
