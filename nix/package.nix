{
  lib,
  stdenv,
  cmake,
  ninja,
  pkg-config,
  autoPatchelfHook,
  ctestCheckHook,
  runCommand,
  symlinkJoin,
  rocmPackages,
  zstd,
  hipArch ? "gfx1103",
  useKfd ? true,
  enableTests ? true,
  hipCompileJobs ? 4,
}:

let
  fs = lib.fileset;

  # Build-time-only header + bitcode + minimal CMake hip-lang package so Clang AOT
  # compilation works with zero ROCm shared libraries (libamdhip64, hsa-runtime64,
  # amd_comgr, LLVM, rocminfo) anywhere in the runtime closure.
  hipHeaders = runCommand "qwen4-hip-headers" { } ''
    mkdir -p "$out/include" "$out/share/hip" "$out/amdgcn" "$out/lib/cmake/hip-lang"
    cp -r --no-preserve=mode "${rocmPackages.clr}/include/hip" "$out/include/"
    cp --no-preserve=mode "${rocmPackages.clr}/share/hip/version" "$out/share/hip/"
    ln -s "${rocmPackages.rocm-device-libs}/amdgcn/bitcode" "$out/amdgcn/bitcode"
    cat > "$out/lib/cmake/hip-lang/hip-lang-config.cmake" <<'EOF'
    set(HIP_COMPILER "clang")
    set(HIP_RUNTIME "rocclr")
    get_filename_component(_IMPORT_PREFIX "''${CMAKE_CURRENT_LIST_DIR}/../../.." ABSOLUTE)
    if(NOT TARGET hip-lang::device)
      add_library(hip-lang::device INTERFACE IMPORTED)
      set_target_properties(hip-lang::device PROPERTIES
        INTERFACE_COMPILE_DEFINITIONS "$<$<COMPILE_LANGUAGE:HIP>:__HIP_ROCclr__=1>"
        INTERFACE_INCLUDE_DIRECTORIES "$<$<COMPILE_LANGUAGE:HIP>:''${_IMPORT_PREFIX}/include>"
        INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "$<$<COMPILE_LANGUAGE:HIP>:''${_IMPORT_PREFIX}/include>"
      )
    endif()
    set(_CMAKE_HIP_DEVICE_RUNTIME_TARGET "hip-lang::device")
    EOF
  '';

  # Minimal build-time AOT HIP compiler tree (clang + lld + rocm-device-libs + hipHeaders),
  # stripping nix-support so rocm-toolchain's setup-hook never leaks into GCC stdenv.
  kfdToolchain = symlinkJoin {
    name = "qwen4-kfd-hip-toolchain";
    paths = [
      hipHeaders
      rocmPackages.rocm-device-libs
      rocmPackages.llvm.clang
      rocmPackages.llvm.lld
      rocmPackages.llvm.llvm
    ];
    postBuild = ''
      rm -rf "$out/nix-support"
    '';
  };

  # Optional legacy full ROCm toolkit (only evaluated when useKfd = false).
  legacyRocmToolkit = symlinkJoin {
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

  activeToolkit = if useKfd then kfdToolchain else legacyRocmToolkit;
  hipClangBin = if useKfd then "${kfdToolchain}/bin" else "${rocmPackages.clr.hipClangPath}";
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

  # With useKfd = true (default), runtime closure contains ONLY zstd + glibc + libstdc++/libgcc_s.
  buildInputs = [
    zstd
    stdenv.cc.cc.lib
  ]
  ++ lib.optionals (!useKfd) [
    rocmPackages.clr
    rocmPackages.rocm-comgr
    rocmPackages.rocm-device-libs
    rocmPackages.rocm-cmake
    rocmPackages.rocm-runtime
  ];

  preConfigure = ''
    export ROCM_PATH="${activeToolkit}"
    export HIP_PATH="${activeToolkit}"
    export HIP_CLANG_PATH="${hipClangBin}"
    export HIP_DEVICE_LIB_PATH="${rocmPackages.rocm-device-libs}/amdgcn/bitcode"
    export CMAKE_PREFIX_PATH="${activeToolkit}''${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
    cmakeFlagsArray+=(
      "-DCMAKE_HIP_FLAGS=--rocm-path=${activeToolkit} --rocm-device-lib-path=${rocmPackages.rocm-device-libs}/amdgcn/bitcode"
    )
  '';

  cmakeFlags = [
    (lib.cmakeFeature "CMAKE_BUILD_TYPE" "Release")
    (lib.cmakeBool "Q4_USE_KFD" useKfd)
    (lib.cmakeFeature "CMAKE_HIP_COMPILER" "${hipClangBin}/clang++")
    (lib.cmakeFeature "CMAKE_HIP_COMPILER_ROCM_ROOT" "${activeToolkit}")
    (lib.cmakeFeature "Q4_HIP_ARCH" hipArch)
    (lib.cmakeFeature "GPU_TARGETS" hipArch)
    (lib.cmakeBool "Q4_USE_CCACHE" false)
    (lib.cmakeBool "Q4_USE_LLD" false)
    (lib.cmakeFeature "Q4_HIP_COMPILE_JOBS" (toString hipCompileJobs))
    (lib.cmakeBool "CMAKE_INSTALL_RPATH_USE_LINK_PATH" true)
  ]
  ++ lib.optionals (!useKfd) [
    (lib.cmakeFeature "amd_comgr_DIR" "${rocmPackages.rocm-comgr}/lib/cmake/amd_comgr")
  ];

  doCheck = enableTests;
  dontUseNinjaCheck = true;

  nativeCheckInputs = [
    ctestCheckHook
  ];

  disabledTests = [
    # Require AMD GPU / /dev/kfd, unavailable inside the pure Nix build sandbox.
    "q4_mem_pool_test"
    "q4_kfd_replay_test"
  ];

  doInstallCheck = enableTests;

  installCheckPhase = ''
    runHook preInstallCheck
    ROCR_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" "$out/bin/qwen4-engine" --version \
      | grep -Fq "${finalAttrs.version}"
    ROCR_VISIBLE_DEVICES="" HIP_VISIBLE_DEVICES="" "$out/bin/qwen4-engine" --features \
      | grep -Fq "serve=1"
  ''
  + lib.optionalString useKfd ''
    if readelf -d "$out/bin/qwen4-engine" | grep -E 'NEEDED.*(amdhip64|hsa-runtime64|amd_comgr|LLVM|rocprofiler|libX11|libGL)'; then
      echo "ERROR: unexpected ROCm/X11/GL runtime dependency in KFD build" >&2
      exit 1
    fi
  ''
  + ''
    runHook postInstallCheck
  '';

  passthru = {
    inherit hipArch useKfd hipHeaders;
    rocmToolkit = activeToolkit;
  };

  meta = {
    description = "Direct /dev/kfd + HSA AQL inference engine for Qwen4-35B-A3B tuned for AMD Radeon 780M (gfx1103)";
    mainProgram = "qwen4-engine";
    platforms = [ "x86_64-linux" ];
  };
})
