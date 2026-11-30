{
  description = "Rust project with Fenix and Crane";

  inputs = {
    nixpkgs.url = "https://channels.nixos.org/nixos-unstable/nixexprs.tar.zst";
    crane.url = "github:ipetkov/crane";
    fenix = {
      url = "github:nix-community/fenix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs = {
    nixpkgs,
    crane,
    fenix,
    ...
  }: let
    systems = ["x86_64-linux" "aarch64-linux" "aarch64-darwin"];
    forEachSystem = nixpkgs.lib.genAttrs systems;
    perSystem = forEachSystem (system: let
      pkgs = nixpkgs.legacyPackages.${system};
      fenixPackages = fenix.packages.${system};
      toolchain = fenixPackages.stable.withComponents [
        "cargo"
        "clippy"
        "rust-src"
        "rustc"
        "rust-analyzer"
      ];
      rustfmt = fenixPackages.latest.rustfmt;
      craneLib = ((crane.mkLib pkgs).overrideToolchain toolchain).overrideScope (_: _: {
        inherit rustfmt;
      });

      package = pkgs.callPackage ./nix/package.nix {inherit craneLib;};

      commonArgs = {
        inherit (package) src;
        strictDeps = true;
      };

      checks = {
        inherit package;
        clippy = craneLib.cargoClippy (commonArgs
          // {
            inherit (package) cargoArtifacts;
            cargoClippyExtraArgs = "--all-targets --all-features -- --deny warnings";
          });
        rustfmt = craneLib.cargoFmt {inherit (package) src;};
        taplo = craneLib.taploFmt {inherit (package) src;};
        # Advisory fetching requires network access; use `cargo deny check` in the shell.
        deny = craneLib.cargoDeny (commonArgs
          // {
            cargoDenyChecks = "bans licenses sources";
          });
      };
    in {
      packages.default = package;
      inherit checks;
      devShells.default = pkgs.callPackage ./nix/shell.nix {
        inherit package toolchain rustfmt;
      };
      formatter = pkgs.alejandra;
    });
  in {
    packages = forEachSystem (system: perSystem.${system}.packages);
    checks = forEachSystem (system: perSystem.${system}.checks);
    devShells = forEachSystem (system: perSystem.${system}.devShells);
    formatter = forEachSystem (system: perSystem.${system}.formatter);
  };
}
