{
  description = "qwen4-780m: HIP (gfx1103) Qwen4-35B-A3B inference engine";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs =
    { self, nixpkgs }:
    let
      systems = [ "x86_64-linux" ];
      forAllSystems = nixpkgs.lib.genAttrs systems;
    in
    {
      overlays.default = final: _prev: {
        qwen4-engine = final.callPackage ./nix/package.nix { };
      };

      packages = forAllSystems (
        system:
        let
          pkgs = import nixpkgs { inherit system; };
        in
        rec {
          qwen4-engine = pkgs.callPackage ./nix/package.nix { };
          default = qwen4-engine;
        }
      );

      devShells = forAllSystems (
        system:
        let
          pkgs = import nixpkgs { inherit system; };
        in
        {
          default = pkgs.callPackage ./nix/devshell.nix { };
        }
      );

      nixosModules = {
        qwen4-engine = import ./nix/module.nix self;
        default = self.nixosModules.qwen4-engine;
      };

      formatter = forAllSystems (system: (import nixpkgs { inherit system; }).nixfmt);
    };
}
