# Nix Packaging & NixOS Integration (`qwen4-engine`)

This repository provides a standalone Nix flake targeting `x86_64-linux` on `nixos-unstable` with a **zero-ROCm runtime closure** (`useKfd = true` / `-DQ4_USE_KFD=ON`, `gfx1103` default for AMD Radeon 780M).

## Flake Layout

- [`flake.nix`](../flake.nix): Exposes `packages.x86_64-linux.{qwen4-engine, default}`, `devShells.x86_64-linux.default`, `overlays.default`, `nixosModules.{qwen4-engine, default}`, and `formatter.x86_64-linux` (`nixfmt`).
- [`nix/package.nix`](../nix/package.nix): `callPackage`-compatible derivation for `qwen4-engine`.
  - Uses `lib.fileset.toSource` scoped strictly to `engine/{CMakeLists.txt,include,src,tests,third_party}` so multi-GB `models/`, `refs/`, `build/`, and benchmark outputs are never copied into `/nix/store`.
  - **Zero-ROCm runtime closure (`useKfd = true`, default):** Assembles a build-time-only AOT HIP toolchain (`hipHeaders` copying only `include/hip` + `share/hip/version`, `rocmPackages.rocm-device-libs` bitcode, `rocmPackages.llvm.{clang,lld,llvm}`). The resulting binary (**`3.7 MiB`**, **`474`** GPU kernels across 33 TUs, **`787.0 KiB`** `.hip_fatbin`, **`2,130.9 KiB`** `.text`, **`0` spills**, max VGPR `128`, max TU `7.99 s`) contains **only** `zstd`, `glibc`, `libstdc++`, and `libgcc_s` in its runtime closure (strictly 5 `DT_NEEDED` libraries: `libzstd.so.1`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`; zero `libamdhip64`, `libhsa-runtime64`, `libamd_comgr`, `libLLVM`, `libX11`, or `libGL`).
  - Runs the 8 CPU unit tests via `ctestCheckHook` (out of 10 total `ctest` tests, excluding the 2 `gpu`-labeled tests `q4_mem_pool_test` and `q4_kfd_replay_test`, which require `/dev/kfd` unavailable inside the pure Nix sandbox), plus an `installCheckPhase` verifying `--version`, `--features`, and `readelf -d` absence of ROCm/X11/GL runtime libraries.
  - Optional legacy ROCm fallback remains available via `.override { useKfd = false; }`.
- [`nix/module.nix`](../nix/module.nix): Optional NixOS module (`services.qwen4-engine`, disabled by default) with systemd slice/memory-policy hooks (`memoryMax`, `memoryHigh`, `memoryLow`, `limitMemlock`, `oomScoreAdjust`) and `render`/`video` supplementary groups.
- [`nix/devshell.nix`](../nix/devshell.nix): Development shell with `cmake`, `ninja`, `ccache`, build-time AOT HIP toolchain (`hipHeaders` + `rocm-device-libs` + Clang/LLD), `zstd`, `python3`, `amdgpu_top`, `fio`, `gdb`, and `nixfmt`.

---

## Standalone Usage

```bash
# Build zero-ROCm qwen4-engine (defaults to gfx1103, useKfd = true)
nix build

# Override target architecture or HIP compile concurrency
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
cmake -S engine -B build/engine -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/engine -j2
ctest --test-dir build/engine --output-on-failure
```

---

## Consuming from `nixos-config`

### 1. Add the flake input in `nixos-config/flake.nix`

Match the existing `follows` pattern in `nixos-config/flake.nix`:

```nix
{
  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
    # ... existing inputs ...

    qwen4-780m = {
      url = "github:michaelpoluektov/radeon-slop-engine";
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

Host prerequisites for ThinkPad P14s AMD Gen 5 (`29.02 GiB` OS RAM, `2.00 GiB` BIOS UMA VRAM carveout):
- Kernel TTM/IOMMU parameters: `ttm.pages_limit=5242880`, `ttm.page_pool_size=5242880`, `iommu=pt` (`20.00 GiB` GTT ceiling).
- Memory locking ceiling: `security.pam.loginLimits` (`memlock` = `20971520` KiB) and `systemd.services."user@".serviceConfig.LimitMEMLOCK = "20G"`.
- User groups: `users.users.<user>.extraGroups = [ "render" "video" ];` (for `/dev/kfd` and `/dev/dri/renderD128`).

#### Option A: Install the binary only (or consume via `chardx` / `services.qwen4-harness`)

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

    # Model files stay outside /nix/store (referenced as plain strings; repacked -g11opt.strata)
    modelPath = "/var/lib/qwen4-engine/Qwen4-35B-A3B-Compact-v3-g11opt.strata";
    plePath = "/var/lib/qwen4-engine/Qwen4-35B-A3B-PLE-Q4.gguf";
    mtpPath = "/var/lib/qwen4-engine/Qwen4-35B-A3B-MTP-g11opt.strata";
    visionPath = "/var/lib/qwen4-engine/Qwen4-35B-A3B-Vision.strata";

    # Runtime flags (poolMib, kvFormat, maxContext, chunkSize, pleIo, embedIo,
    # parallelSlots, mtpTree, mtpMaxN, mtpExpertModel, mtpVocab, lookup)
    # default to `null`, letting `qwen4-engine` dictate its own defaults (18432 MiB
    # pool, int8 KV, 32768 ctx, 2048 chunk, direct PLE, disk embed_tokens, dynamic
    # linear MTP M<=16 + in-place GPU Q4_G64 24K draft head + TierC ExpertCostModel
    # + lookup=4 when mtpPath is set). When `mtpPath` is set, `nix/module.nix`
    # configures `StateDirectory = "qwen4-engine"` and defaults `mtpVocabFile` to
    # `/var/lib/qwen4-engine/mtp_vocab_ema.bin`, and `q4_main.cpp` also auto-defaults
    # to `$STATE_DIRECTORY/mtp_vocab_ema.bin` when systemd sets `STATE_DIRECTORY`
    # (covering external `services.qwen4-harness` too unless `--mtp-vocab-file off`),
    # persisting the zero-alloc `Q4AVEMA2` Global EMA across restarts. Legacy static
    # flags (--spec, --mtp-conf, --lookup-max-t) have been removed. Only set overrides
    # when needed (keep `poolMib` within the host's 20 GiB GTT / `memoryMax` cap).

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
    # line IPC; set `execStart` + `autoStart = true` to wrap a harness daemon,
    # or use `services.qwen4-harness` from the chardx flake.
    # readWritePaths = [ "/var/cache/qwen4-engine" ];
  };
}
```

Then rebuild as usual:

```bash
sudo nixos-rebuild switch --flake path:$HOME/nixos-config#thinkpad
```
