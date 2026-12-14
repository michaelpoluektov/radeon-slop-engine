# Nix Packaging & NixOS Integration (`qwen4-engine`)

This repository provides a standalone Nix flake targeting `x86_64-linux` on `nixos-unstable` with ROCm 7.x (`gfx1103` default for AMD Radeon 780M).

## Flake Layout

- [`flake.nix`](../flake.nix): Exposes `packages.x86_64-linux.{qwen4-engine, default}`, `devShells.x86_64-linux.default`, `overlays.default`, `nixosModules.{qwen4-engine, default}`, and `formatter.x86_64-linux` (`nixfmt`).
- [`nix/package.nix`](../nix/package.nix): `callPackage`-compatible derivation for `qwen4-engine`.
  - Uses `lib.fileset.toSource` scoped strictly to `engine/{CMakeLists.txt,include,src,tests,third_party}` so multi-GB `models/`, `refs/`, `build/`, and benchmark outputs are never copied into `/nix/store`.
  - Pins `amd_comgr_DIR`, `CMAKE_HIP_COMPILER`, `ROCM_PATH`, `HIP_PATH`, `HIP_CLANG_PATH`, and `HIP_DEVICE_LIB_PATH` against `pkgs.rocmPackages`, disables `ccache` in sandboxed builds (`-DQ4_USE_CCACHE=OFF`), and runs `autoPatchelfHook` so `qwen4-engine` needs neither `LD_LIBRARY_PATH` nor `nix-ld`.
  - Runs the CPU unit-test suite via `ctestCheckHook` (excluding `q4_mem_pool_test`, which requires `/dev/kfd`) plus an `installCheckPhase` smoke check on `--version` and `--features`.
- [`nix/module.nix`](../nix/module.nix): Optional NixOS module (`services.qwen4-engine`, disabled by default) with systemd slice/memory-policy hooks (`memoryMax`, `memoryHigh`, `memoryLow`, `limitMemlock`, `oomScoreAdjust`) and `render`/`video` supplementary groups.
- [`nix/devshell.nix`](../nix/devshell.nix): Development shell with `cmake`, `ninja`, `ccache`, unified `rocmPackages` toolkit, `zstd`, `python3`, `amdgpu_top`, `fio`, `gdb`, and `nixfmt`.

---

## Standalone Usage

```bash
# Build qwen4-engine (defaults to gfx1103)
nix build

# Override target architecture or HIP parallelism
nix build --impure --expr '
  let f = builtins.getFlake (toString ./.);
  in f.packages.x86_64-linux.qwen4-engine.override {
    hipArch = "gfx1151";
    hipCompileJobs = 2;
  }
'

# Format Nix files
nix fmt

# Enter development shell for fast incremental builds with ccache + Ninja
nix develop
cmake -S engine -B build/engine -G Ninja -DCMAKE_BUILD_TYPE=Release \
  -Damd_comgr_DIR="$AMD_COMGR_DIR"
cmake --build build/engine -j
ctest --test-dir build/engine --output-on-failure
```

---

## Consuming from `nixos-config`

### 1. Add the flake input in `nixos-config/flake.nix`

Match the existing `follows` pattern in `/nixos-config/flake.nix`:

```nix
{
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    # ... existing inputs ...

    qwen4-780m = {
      url = "github:<owner>/qwen4-780m"; # or "path:/path/to/qwen4-780m" during local dev
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    inputs@{
      nixpkgs,
      nixos-hardware,
      home-manager,
      qwen4-780m,
      ...
    }:
    let
      # ...
      thinkpadConfig = mkSystem [
        nixos-hardware.nixosModules.lenovo-thinkpad-p14s-amd-gen5
        home-manager.nixosModules.home-manager
        qwen4-780m.nixosModules.default
        ./hosts/thinkpad/configuration.nix
      ];
    in
    {
      # ...
    };
}
```

If you also want `pkgs.qwen4-engine` available everywhere via the overlay, add `nixpkgs.overlays = [ inputs.qwen4-780m.overlays.default ];` in your host configuration.

### 2. Wire into `nixos-config/hosts/thinkpad/configuration.nix`

`hosts/thinkpad/configuration.nix` already configures the host prerequisites for ThinkPad P14s AMD Gen 5:
- Kernel TTM/IOMMU parameters: `ttm.pages_limit=6291456`, `ttm.page_pool_size=6291456`, `iommu=pt` (24 GiB GTT ceiling).
- Memory locking ceiling: `security.pam.loginLimits` (`memlock` = `25165824` KiB) and `systemd.services."user@".serviceConfig.LimitMEMLOCK = "24G"`.
- User groups: `users.users.michael.extraGroups = [ "render" "video" ];`.

#### Option A: Install the binary only (for interactive/harness subprocess runs)

```nix
{ inputs, pkgs, ... }:

{
  environment.systemPackages = [
    inputs.qwen4-780m.packages.${pkgs.stdenv.hostPlatform.system}.qwen4-engine
  ];
}
```

#### Option B: Enable the NixOS module + systemd memory-policy slice

```nix
{ inputs, pkgs, ... }:

{
  services.qwen4-engine = {
    enable = true;
    # Optional: override HIP arch or build flags if needed
    # package = inputs.qwen4-780m.packages.${pkgs.stdenv.hostPlatform.system}.qwen4-engine.override {
    #   hipArch = "gfx1103";
    # };

    # Model files stay outside /nix/store (referenced as plain strings)
    modelPath = "/var/lib/qwen4-engine/Qwen4-35B-A3B-Compact-v3.strata";
    plePath = "/var/lib/qwen4-engine/Qwen4-35B-A3B-PLE-Q4.gguf";
    mtpPath = "/var/lib/qwen4-engine/Qwen4-35B-A3B-MTP.strata";
    visionPath = "/var/lib/qwen4-engine/Qwen4-35B-A3B-Vision.strata";

    # Compact-v3 tuned defaults (~75% of 27.05 GiB OS RAM with 4 GiB BIOS VRAM carveout;
    # raise to 19456-22528 MiB if lowering BIOS UMA carveout to 512 MiB or using a larger checkpoint)
    poolMib = 18432;
    kvFormat = "int8";
    maxContext = 32768;
    chunkSize = 1024;
    spec = 2;
    lookup = 4;

    # Run as dedicated system user (automatically added to render & video),
    # or reuse an existing account with `user = "michael"; group = "users"; createUser = false;`.
    user = "qwen4-engine";
    group = "qwen4-engine";

    # Systemd slice & OS memory policy hooks (qwen4-engine.slice)
    memoryLow = "16G";
    memoryHigh = "19G";
    memoryMax = "20G";
    limitMemlock = "20G";
    oomScoreAdjust = 200;

    # `autoStart` defaults to false because `qwen4-engine --serve` uses stdin/stdout
    # line IPC; set `execStart` + `autoStart = true` once a harness daemon wraps it,
    # or launch the harness inside the slice with `systemd-run --slice=qwen4-engine.slice`.
    # readWritePaths = [ "/var/cache/qwen4-engine" ];
  };
}
```

Then rebuild as usual:

```bash
sudo nixos-rebuild switch --flake path:$HOME/nixos-config#thinkpad
```
