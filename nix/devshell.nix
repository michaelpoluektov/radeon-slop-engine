{
  lib,
  mkShell,
  runCommand,
  symlinkJoin,
  cmake,
  ninja,
  pkg-config,
  ccache,
  rocmPackages,
  zstd,
  python3,
  amdgpu_top,
  fio,
  gdb,
  nixfmt,
  useKfd ? true,
}:

let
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

  kfdToolchain = symlinkJoin {
    name = "qwen4-kfd-dev-toolchain";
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

  legacyRocmToolkit = symlinkJoin {
    name = "qwen4-rocm-dev-toolkit";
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
mkShell {
  name = "qwen4-780m-dev";

  packages = [
    cmake
    ninja
    pkg-config
    ccache
    activeToolkit
    python3
    amdgpu_top
    fio
    gdb
    nixfmt
  ];

  buildInputs = [
    zstd
  ]
  ++ lib.optionals (!useKfd) [
    rocmPackages.clr
    rocmPackages.rocm-comgr
    rocmPackages.rocm-device-libs
    rocmPackages.rocm-cmake
    rocmPackages.rocm-runtime
  ];

  shellHook = ''
    export ROCM_PATH="${activeToolkit}"
    export HIP_PATH="${activeToolkit}"
    export HIP_CLANG_PATH="${hipClangBin}"
    export HIP_DEVICE_LIB_PATH="${rocmPackages.rocm-device-libs}/amdgcn/bitcode"
    export HIPCXX="${hipClangBin}/clang++"
    export HIPFLAGS="--rocm-path=${activeToolkit} --rocm-device-lib-path=${rocmPackages.rocm-device-libs}/amdgcn/bitcode"
    export CMAKE_PREFIX_PATH="${activeToolkit}''${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
  ''
  + lib.optionalString (!useKfd) ''
    export AMD_COMGR_DIR="${rocmPackages.rocm-comgr}/lib/cmake/amd_comgr"
  '';
}
