{
  lib,
  stdenv,
  cmake,
  ninja,
  pkg-config,
  autoPatchelfHook,
  ctestCheckHook,
  symlinkJoin,
  rocmPackages,
  zstd,
  hipArch ? "gfx1103",
  enableTests ? true,
  hipCompileJobs ? 4,
}:

let
  fs = lib.fileset;

  # Mirror the host compute environment's unified ROCm tree without leaking
  # rocm-toolchain's setup-hook into the standard GCC stdenv.
  rocmToolkit = symlinkJoin {
    name = "qwen4-rocm-toolkit";
    paths = with rocmPackages; [
      clr
      rocm-comgr
      rocm-device-libs
      rocm-cmake
      rocm-runtime
      rocminfo
      llvm.clang
      llvm.lld
    ];
    postBuild = ''
      rm -rf "$out/nix-support"
    '';
  };
in
stdenv.mkDerivation (finalAttrs: {
  pname = "qwen4-engine";
  version = "0.1.0";

  # Strictly include only engine sources so multi-GB models/, refs/, and build/
  # artifacts are never copied into /nix/store.
  src = fs.toSource {
    root = ../engine;
    fileset = fs.unions [
      ../engine/CMakeLists.txt
      ../engine/include
      ../engine/src
      ../engine/tests
      ../engine/third_party
    ];
  };

  strictDeps = true;

  nativeBuildInputs = [
    cmake
    ninja
    pkg-config
    autoPatchelfHook
  ];

  buildInputs = [
    rocmPackages.clr
    rocmPackages.rocm-comgr
    rocmPackages.rocm-device-libs
    rocmPackages.rocm-cmake
    rocmPackages.rocm-runtime
    zstd
    stdenv.cc.cc.lib
  ];

  preConfigure = ''
    export ROCM_PATH="${rocmToolkit}"
    export HIP_PATH="${rocmToolkit}"
    export HIP_CLANG_PATH="${rocmPackages.clr.hipClangPath}"
    export HIP_DEVICE_LIB_PATH="${rocmPackages.rocm-device-libs}/amdgcn/bitcode"
    export CMAKE_PREFIX_PATH="${rocmToolkit}''${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
  '';

  cmakeFlags = [
    (lib.cmakeFeature "CMAKE_BUILD_TYPE" "Release")
    (lib.cmakeFeature "CMAKE_HIP_COMPILER" "${rocmPackages.clr.hipClangPath}/clang++")
    (lib.cmakeFeature "CMAKE_HIP_COMPILER_ROCM_ROOT" "${rocmToolkit}")
    (lib.cmakeFeature "CMAKE_HIP_FLAGS" (
      lib.concatStringsSep " " [
        "--rocm-path=${rocmToolkit}"
        "--rocm-device-lib-path=${rocmPackages.rocm-device-libs}/amdgcn/bitcode"
      ]
    ))
    (lib.cmakeFeature "Q4_HIP_ARCH" hipArch)
    (lib.cmakeFeature "GPU_TARGETS" hipArch)
    (lib.cmakeFeature "amd_comgr_DIR" "${rocmPackages.rocm-comgr}/lib/cmake/amd_comgr")
    (lib.cmakeBool "Q4_USE_CCACHE" false)
    (lib.cmakeBool "Q4_USE_LLD" false)
    (lib.cmakeFeature "Q4_HIP_COMPILE_JOBS" (toString hipCompileJobs))
    (lib.cmakeBool "CMAKE_INSTALL_RPATH_USE_LINK_PATH" true)
  ];

  doCheck = enableTests;
  dontUseNinjaCheck = true;

  nativeCheckInputs = [
    ctestCheckHook
  ];

  disabledTests = [
    # Requires AMD GPU / /dev/kfd, unavailable inside the pure Nix build sandbox.
    "q4_mem_pool_test"
  ];

  doInstallCheck = enableTests;

  installCheckPhase = ''
    runHook preInstallCheck
    ROCR_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" "$out/bin/qwen4-engine" --version \
      | grep -Fq "${finalAttrs.version}"
    ROCR_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" "$out/bin/qwen4-engine" --features \
      | grep -Fq "serve=1"
    runHook postInstallCheck
  '';

  passthru = {
    inherit hipArch rocmToolkit;
  };

  meta = {
    description = "HIP inference engine for Qwen4-35B-A3B tuned for AMD Radeon 780M (gfx1103)";
    mainProgram = "qwen4-engine";
    platforms = [ "x86_64-linux" ];
  };
})
