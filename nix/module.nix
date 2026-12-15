self:
{
  config,
  lib,
  pkgs,
  ...
}:

let
  cfg = config.services.qwen4-engine;
  system = pkgs.stdenv.hostPlatform.system;
  defaultPackage =
    self.packages.${system}.qwen4-engine
      or (throw "services.qwen4-engine: unsupported system ${system}");

  engineArgs = [
    "--model"
    cfg.modelPath
    "--serve"
    "--pool-mib"
    (toString cfg.poolMib)
    "--kv"
    cfg.kvFormat
    "--max-ctx"
    (toString cfg.maxContext)
    "--embed-io"
    cfg.embedIo
  ]
  ++ lib.optionals (cfg.chunkSize != null) [
    "--chunk"
    (toString cfg.chunkSize)
  ]
  ++ lib.optionals (cfg.parallelSlots > 1) [
    "--parallel"
    (toString cfg.parallelSlots)
  ]
  ++ lib.optionals (cfg.plePath != null) [
    "--ple-gguf"
    cfg.plePath
    "--ple-io"
    cfg.pleIo
  ]
  ++ lib.optionals (cfg.mtpPath != null) (
    [
      "--mtp"
      cfg.mtpPath
    ]
    ++ lib.optionals cfg.mtpDynamic [
      "--mtp-dynamic"
      (if cfg.mtpTree then "--mtp-tree" else "--no-mtp-tree")
      "--mtp-max-n"
      (toString cfg.mtpMaxN)
      "--mtp-expert-model"
      cfg.mtpExpertModel
    ]
    ++ lib.optionals (!cfg.mtpDynamic && cfg.spec > 0) [
      "--no-mtp-dynamic"
      "--spec"
      (toString cfg.spec)
      "--mtp-conf"
      (toString cfg.mtpConf)
    ]
  )
  ++ lib.optionals (cfg.lookup > 0) (
    [
      "--lookup"
      (toString cfg.lookup)
    ]
    ++ lib.optionals (!cfg.mtpDynamic && cfg.lookupMaxT > 0) [
      "--lookup-max-t"
      (toString cfg.lookupMaxT)
    ]
  )
  ++ lib.optionals (cfg.visionPath != null) [
    "--vision"
    cfg.visionPath
  ]
  ++ cfg.extraArgs;

  sliceName = lib.removeSuffix ".slice" cfg.slice;

  memoryPolicyConfig =
    lib.optionalAttrs (cfg.memoryMax != null) {
      MemoryMax = cfg.memoryMax;
    }
    // lib.optionalAttrs (cfg.memoryHigh != null) {
      MemoryHigh = cfg.memoryHigh;
    }
    // lib.optionalAttrs (cfg.memoryLow != null) {
      MemoryLow = cfg.memoryLow;
    };
in
{
  options.services.qwen4-engine = {
    enable = lib.mkEnableOption "Qwen4-35B-A3B HIP inference engine service";

    package = lib.mkOption {
      type = lib.types.package;
      default = defaultPackage;
      defaultText = lib.literalExpression "inputs.qwen4-780m.packages.\${pkgs.stdenv.hostPlatform.system}.qwen4-engine";
      description = "The qwen4-engine package to run.";
    };

    modelPath = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = null;
      example = "/var/lib/qwen4-engine/Qwen4-35B-A3B-Compact-v3.strata";
      description = "Absolute path to the main Qwen4 `.strata` checkpoint on disk.";
    };

    plePath = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = null;
      example = "/var/lib/qwen4-engine/Qwen4-35B-A3B-PLE-Q4.gguf";
      description = "Optional path to the PLE engram GGUF table (`--ple-gguf`).";
    };

    pleIo = lib.mkOption {
      type = lib.types.enum [
        "auto"
        "direct"
        "ram"
        "mmap"
      ];
      default = "direct";
      description = "I/O mode for the PLE table (`--ple-io`) when `plePath` is set.";
    };

    embedIo = lib.mkOption {
      type = lib.types.enum [
        "auto"
        "disk"
        "host"
        "gpu"
      ];
      default = "disk";
      description = "Storage/placement mode for `embed_tokens` (`--embed-io`).";
    };

    mtpPath = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = null;
      example = "/var/lib/qwen4-engine/Qwen4-35B-A3B-MTP.strata";
      description = "Optional path to the MTP speculative drafter `.strata` checkpoint (`--mtp`).";
    };

    visionPath = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = null;
      example = "/var/lib/qwen4-engine/Qwen4-35B-A3B-Vision.strata";
      description = "Optional path to the on-demand Vision `.strata` checkpoint (`--vision`).";
    };

    poolMib = lib.mkOption {
      type = lib.types.ints.unsigned;
      default = 18432;
      description = ''
        Hard-bounded unified StaticPool memory cap in MiB (`--pool-mib`).
        Defaults to 18432 MiB (18 GiB), sized for Compact-v3 + MTP + up to 64K INT8 KV +
        transient Vision inside a 75% RAM budget on 32 GiB UMA hosts (~27 GiB OS RAM with
        4 GiB BIOS VRAM carveout). Set to 0 to disable the static pool.
      '';
    };

    kvFormat = lib.mkOption {
      type = lib.types.enum [
        "fp16"
        "int8"
        "fp8"
        "k8v4"
        "q4_0"
      ];
      default = "int8";
      description = "KV cache quantization format (`--kv`).";
    };

    maxContext = lib.mkOption {
      type = lib.types.ints.positive;
      default = 8192;
      example = 32768;
      description = "Maximum sequence context length in tokens (`--max-ctx`).";
    };

    chunkSize = lib.mkOption {
      type = lib.types.nullOr lib.types.ints.positive;
      default = 1024;
      description = "Prefill chunk size in tokens (`--chunk`), or `null` to use engine defaults.";
    };

    parallelSlots = lib.mkOption {
      type = lib.types.ints.positive;
      default = 1;
      description = "Number of concurrent continuous-batching slots (`--parallel`).";
    };

    mtpDynamic = lib.mkOption {
      type = lib.types.bool;
      default = true;
      description = "Enable dynamic cost-benefit variable-depth MTP (`--mtp-dynamic`, up to `mtpMaxN`) when `mtpPath` is set; set to `false` for legacy static `--spec` / `--mtp-conf`.";
    };

    mtpTree = lib.mkOption {
      type = lib.types.bool;
      default = false;
      description = "Opt-in branching tree speculative drafting & verification (`--mtp-tree`) when `mtpDynamic` is enabled.";
    };

    mtpMaxN = lib.mkOption {
      type = lib.types.ints.between 2 16;
      default = 16;
      description = "Maximum dynamic verify window size (`--mtp-max-n`) when `mtpDynamic` is enabled.";
    };

    mtpExpertModel = lib.mkOption {
      type = lib.types.enum [
        "auto"
        "tierc"
        "tierb"
        "tiera"
        "uniform"
      ];
      default = "auto";
      description = "Expected-unique-experts predictor tier (`--mtp-expert-model`) used by dynamic MTP.";
    };

    spec = lib.mkOption {
      type = lib.types.ints.between 0 8;
      default = 3;
      description = "Legacy static MTP speculative draft depth (`--spec`), applied when `mtpPath` is set, `mtpDynamic = false`, and `spec > 0`.";
    };

    mtpConf = lib.mkOption {
      type = lib.types.numbers.between 0 1;
      default = 0.5;
      description = "Legacy static MTP cumulative confidence gate threshold (`--mtp-conf`); 0 disables gating.";
    };

    lookup = lib.mkOption {
      type = lib.types.ints.unsigned;
      default = 4;
      description = "Suffix-lookup minimum match length (`--lookup`); 0 disables suffix drafting.";
    };

    lookupMaxT = lib.mkOption {
      type = lib.types.ints.between 0 16;
      default = 8;
      description = "Maximum verify window for legacy static suffix-lookup hits (`--lookup-max-t`, ignored when `mtpDynamic = true`).";
    };

    extraArgs = lib.mkOption {
      type = lib.types.listOf lib.types.str;
      default = [ ];
      example = [
        "--mtp-conf"
        "0.35"
      ];
      description = "Additional command-line arguments passed verbatim to `qwen4-engine`.";
    };

    environment = lib.mkOption {
      type = lib.types.attrsOf lib.types.str;
      default = { };
      example = {
        STRATA_HALO_Q4 = "1";
      };
      description = "Environment variables passed to the `qwen4-engine` systemd service.";
    };

    user = lib.mkOption {
      type = lib.types.str;
      default = "qwen4-engine";
      description = "User account under which `qwen4-engine` runs.";
    };

    group = lib.mkOption {
      type = lib.types.str;
      default = "qwen4-engine";
      description = "Primary group under which `qwen4-engine` runs.";
    };

    createUser = lib.mkOption {
      type = lib.types.bool;
      default = true;
      description = ''
        Whether to create the system user and group specified by `user` and `group`.
        Disable if running as an existing user account.
      '';
    };

    autoStart = lib.mkOption {
      type = lib.types.bool;
      default = false;
      description = ''
        Whether to start `qwen4-engine.service` automatically at boot (`multi-user.target`).
        Disabled by default because `qwen4-engine --serve` uses stdin/stdout line IPC and is
        normally spawned by a harness (or launched via `execStart` wrapping the harness).
      '';
    };

    execStart = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = null;
      description = ''
        Optional custom `ExecStart` command (for example, a harness daemon that spawns
        `qwen4-engine --serve` inside the configured systemd slice and memory policy).
        When `null`, runs `qwen4-engine --serve` with the configured options.
      '';
    };

    readWritePaths = lib.mkOption {
      type = lib.types.listOf lib.types.str;
      default = [ ];
      example = [ "/var/cache/qwen4-engine" ];
      description = "Additional writable paths exposed to the service (e.g. KV/GDN snapshot cache directories).";
    };

    slice = lib.mkOption {
      type = lib.types.str;
      default = "qwen4-engine.slice";
      description = "Systemd slice name owning the engine/harness memory policy.";
    };

    memoryMax = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = null;
      example = "20G";
      description = "Hard cgroup `MemoryMax` limit applied to the systemd slice and service.";
    };

    memoryHigh = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = null;
      example = "19G";
      description = "Throttling cgroup `MemoryHigh` threshold applied to the systemd slice and service.";
    };

    memoryLow = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = null;
      example = "16G";
      description = "Best-effort cgroup `MemoryLow` protection applied to the systemd slice and service.";
    };

    limitMemlock = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = "20G";
      description = "Systemd `LimitMEMLOCK` ceiling for zero-copy UMA / pinned GPU memory.";
    };

    oomScoreAdjust = lib.mkOption {
      type = lib.types.nullOr (lib.types.ints.between (-1000) 1000);
      default = null;
      example = 200;
      description = "Optional `OOMScoreAdjust` value (-1000 to 1000) for the engine service.";
    };
  };

  config = lib.mkIf cfg.enable {
    assertions = [
      {
        assertion = cfg.execStart != null || cfg.modelPath != null;
        message = "services.qwen4-engine.modelPath must be set when services.qwen4-engine.enable is true (unless execStart is overridden).";
      }
    ];

    environment.systemPackages = [ cfg.package ];

    users.users = lib.mkIf (cfg.createUser && cfg.user != "root") {
      ${cfg.user} = {
        isSystemUser = true;
        group = cfg.group;
        extraGroups = [
          "render"
          "video"
        ];
        description = "Qwen4 HIP inference engine service user";
      };
    };

    users.groups = lib.mkIf (cfg.createUser && cfg.group != "root") {
      ${cfg.group} = { };
    };

    systemd.slices.${sliceName} = {
      description = "Resource slice for Qwen4 HIP inference engine and harness";
      sliceConfig = {
        MemoryAccounting = true;
      }
      // memoryPolicyConfig;
    };

    systemd.services.qwen4-engine = {
      description = "Qwen4-35B-A3B HIP inference engine";
      after = [ "local-fs.target" ];
      wantedBy = lib.optionals cfg.autoStart [ "multi-user.target" ];
      environment = cfg.environment;

      serviceConfig = {
        Type = "simple";
        Slice = cfg.slice;
        User = cfg.user;
        Group = cfg.group;
        SupplementaryGroups = [
          "render"
          "video"
        ];
        ExecStart =
          if cfg.execStart != null then
            cfg.execStart
          else
            "${lib.getExe cfg.package} ${lib.escapeShellArgs engineArgs}";
        StateDirectory = "qwen4-engine";
        RuntimeDirectory = "qwen4-engine";
        Restart = "on-failure";
        RestartSec = 5;
        MemoryAccounting = true;
        NoNewPrivileges = true;
        PrivateTmp = true;
        PrivateDevices = false;
        ProtectSystem = "strict";
        ProtectKernelTunables = true;
        ProtectKernelModules = true;
        ProtectControlGroups = true;
      }
      // memoryPolicyConfig
      // lib.optionalAttrs (cfg.limitMemlock != null) {
        LimitMEMLOCK = cfg.limitMemlock;
      }
      // lib.optionalAttrs (cfg.oomScoreAdjust != null) {
        OOMScoreAdjust = cfg.oomScoreAdjust;
      }
      // lib.optionalAttrs (cfg.readWritePaths != [ ]) {
        ReadWritePaths = cfg.readWritePaths;
      };
    };
  };
}
