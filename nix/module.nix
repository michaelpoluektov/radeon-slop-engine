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
  ]
  ++ lib.optionals (cfg.poolMib != null) [
    "--pool-mib"
    (toString cfg.poolMib)
  ]
  ++ lib.optionals (cfg.kvFormat != null) [
    "--kv"
    cfg.kvFormat
  ]
  ++ lib.optionals (cfg.maxContext != null) [
    "--max-ctx"
    (toString cfg.maxContext)
  ]
  ++ lib.optionals (cfg.embedIo != null) [
    "--embed-io"
    cfg.embedIo
  ]
  ++ lib.optionals (cfg.chunkSize != null) [
    "--chunk"
    (toString cfg.chunkSize)
  ]
  ++ lib.optionals (cfg.parallelSlots != null) [
    "--parallel"
    (toString cfg.parallelSlots)
  ]
  ++ lib.optionals (cfg.plePath != null) (
    [
      "--ple-gguf"
      cfg.plePath
    ]
    ++ lib.optionals (cfg.pleIo != null) [
      "--ple-io"
      cfg.pleIo
    ]
  )
  ++ lib.optionals (cfg.mtpPath != null) (
    [
      "--mtp"
      cfg.mtpPath
    ]
    ++ lib.optionals (cfg.mtpTree != null) [
      (if cfg.mtpTree then "--mtp-tree" else "--no-mtp-tree")
    ]
    ++ lib.optionals (cfg.mtpMaxN != null) [
      "--mtp-max-n"
      (toString cfg.mtpMaxN)
    ]
    ++ lib.optionals (cfg.mtpExpertModel != null) [
      "--mtp-expert-model"
      cfg.mtpExpertModel
    ]
    ++ lib.optionals (cfg.mtpScreen != null) [
      (if cfg.mtpScreen then "--mtp-screen" else "--no-mtp-screen")
    ]
    ++ lib.optionals (cfg.mtpVocab != null) [
      "--mtp-vocab"
      (toString cfg.mtpVocab)
    ]
    ++ lib.optionals (cfg.mtpVocabFile != null) [
      "--mtp-vocab-file"
      cfg.mtpVocabFile
    ]
  )
  ++ lib.optionals (cfg.tokenizerPath != null) [
    "--tokenizer"
    cfg.tokenizerPath
  ]
  ++ lib.optionals (cfg.lookup != null) [
    "--lookup"
    (toString cfg.lookup)
  ]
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
      type = lib.types.nullOr (
        lib.types.enum [
          "auto"
          "direct"
          "ram"
          "mmap"
        ]
      );
      default = null;
      description = "Optional I/O mode override for the PLE table (`--ple-io`) when `plePath` is set; `null` lets the engine choose its default (`direct`).";
    };

    embedIo = lib.mkOption {
      type = lib.types.nullOr (
        lib.types.enum [
          "auto"
          "disk"
          "host"
          "gpu"
        ]
      );
      default = null;
      description = "Optional storage/placement override for `embed_tokens` (`--embed-io`); `null` lets the engine choose its default (`disk`).";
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
      type = lib.types.nullOr lib.types.ints.unsigned;
      default = null;
      example = 18432;
      description = ''
        Optional hard-bounded unified StaticPool memory cap override in MiB (`--pool-mib`).
        When `null`, the engine uses its built-in default (18432 MiB / 18 GiB). Set to 0 to disable the static pool.
      '';
    };

    kvFormat = lib.mkOption {
      type = lib.types.nullOr (
        lib.types.enum [
          "fp16"
          "int8"
          "fp8"
          "k8v4"
          "q4_0"
        ]
      );
      default = null;
      description = "Optional KV cache quantization format override (`--kv`); `null` lets the engine choose its default (`int8`).";
    };

    maxContext = lib.mkOption {
      type = lib.types.nullOr lib.types.ints.positive;
      default = null;
      example = 32768;
      description = "Optional maximum sequence context length override in tokens (`--max-ctx`); `null` lets the engine choose its default (`32768`).";
    };

    chunkSize = lib.mkOption {
      type = lib.types.nullOr lib.types.ints.positive;
      default = null;
      example = 2048;
      description = "Optional prefill chunk size override in tokens (`--chunk`); `null` lets the engine choose its default (`2048`).";
    };

    parallelSlots = lib.mkOption {
      type = lib.types.nullOr lib.types.ints.positive;
      default = null;
      example = 2;
      description = "Optional concurrent continuous-batching slots override (`--parallel`); `null` lets the engine choose its default (`1`).";
    };

    mtpTree = lib.mkOption {
      type = lib.types.nullOr lib.types.bool;
      default = null;
      description = "Optional override for branching tree speculative drafting & verification (`--mtp-tree` / `--no-mtp-tree`) when `mtpPath` is set; `null` uses the engine default (`false`).";
    };

    mtpMaxN = lib.mkOption {
      type = lib.types.nullOr (lib.types.ints.between 2 16);
      default = null;
      example = 16;
      description = "Optional override for maximum dynamic verify window size (`--mtp-max-n`) when `mtpPath` is set; `null` uses the engine default (`16`).";
    };

    mtpExpertModel = lib.mkOption {
      type = lib.types.nullOr (
        lib.types.enum [
          "auto"
          "tierc"
          "tierb"
          "tiera"
          "uniform"
        ]
      );
      default = null;
      description = "Optional override for the expected-unique-experts predictor tier (`--mtp-expert-model`) when `mtpPath` is set; `null` uses the engine default (`auto`).";
    };

    mtpScreen = lib.mkOption {
      type = lib.types.nullOr lib.types.bool;
      default = null;
      description = "Optional override for the Section 2 frequency-sorted MTP screen head (`--mtp-screen` / `--no-mtp-screen`) when `mtpPath` is set; `null` uses the engine default (`false`).";
    };

    mtpVocab = lib.mkOption {
      type = lib.types.nullOr lib.types.ints.unsigned;
      default = null;
      example = 24576;
      description = "Optional override for adaptive MTP draft-head active vocabulary size (`--mtp-vocab`, 16..65536); `null` uses the engine default (`24576`).";
    };

    mtpVocabFile = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = "/var/lib/qwen4-engine/mtp_vocab_ema.bin";
      description = "Path to the persistent Q4AVEMA2 global EMA draft-vocabulary state (`--mtp-vocab-file`) when `mtpPath` is set; stored in `StateDirectory` (`qwen4-engine`). Set to `null` to disable.";
    };

    tokenizerPath = lib.mkOption {
      type = lib.types.nullOr lib.types.str;
      default = null;
      example = "/var/lib/qwen4-engine/tokenizer.json";
      description = "Optional path to HuggingFace `tokenizer.json` (`--tokenizer`) enabling lazy JSON-escape & unified-diff ShadowSAM drafting.";
    };

    lookup = lib.mkOption {
      type = lib.types.nullOr lib.types.ints.unsigned;
      default = null;
      example = 4;
      description = "Optional suffix-lookup minimum match length override (`--lookup`); `null` lets the engine choose its default (`4` when `mtpPath` is set), `0` explicitly disables suffix drafting.";
    };

    extraArgs = lib.mkOption {
      type = lib.types.listOf lib.types.str;
      default = [ ];
      example = [
        "--mtp-vocab"
        "65536"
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
