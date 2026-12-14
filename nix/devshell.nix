{
  mkShell,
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
}:

let
  rocmToolkit = symlinkJoin {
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
in
mkShell {
  name = "qwen4-780m-dev";

  packages = [
    cmake
    ninja
    pkg-config
    ccache
    rocmToolkit
    python3
    amdgpu_top
    fio
    gdb
    nixfmt
  ];

  buildInputs = [
    rocmPackages.clr
    rocmPackages.rocm-comgr
    rocmPackages.rocm-device-libs
    rocmPackages.rocm-cmake
    rocmPackages.rocm-runtime
    zstd
  ];

  shellHook = ''
    export ROCM_PATH="${rocmToolkit}"
    export HIP_PATH="${rocmToolkit}"
    export HIP_CLANG_PATH="${rocmPackages.clr.hipClangPath}"
    export HIP_DEVICE_LIB_PATH="${rocmPackages.rocm-device-libs}/amdgcn/bitcode"
    export HIPCXX="${rocmPackages.clr.hipClangPath}/clang++"
    export HIPFLAGS="--rocm-path=${rocmToolkit} --rocm-device-lib-path=${rocmPackages.rocm-device-libs}/amdgcn/bitcode"
    export AMD_COMGR_DIR="${rocmPackages.rocm-comgr}/lib/cmake/amd_comgr"
    export CMAKE_PREFIX_PATH="${rocmToolkit}''${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
  '';
}
