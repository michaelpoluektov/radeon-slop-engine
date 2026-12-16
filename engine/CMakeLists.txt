# qwen4-780m: stripped HIP (gfx1103) Qwen4-35B-A3B inference engine derived from Strata strata-q4-lite.
cmake_minimum_required(VERSION 3.24)
project(qwen4_780m VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

set(Q4_HIP_ARCH "gfx1103" CACHE STRING "AMD HIP GPU architecture target")
set(CMAKE_HIP_ARCHITECTURES ${Q4_HIP_ARCH})
set(CMAKE_HIP_STANDARD 17)
set(CMAKE_HIP_STANDARD_REQUIRED ON)
set(CMAKE_HIP_EXTENSIONS OFF)

option(Q4_USE_KFD "Use zero-ROCm direct /dev/kfd + HSA AQL runtime (libq4_kfd.a) instead of libamdhip64" ON)
if(Q4_USE_KFD)
  # Set BEFORE enable_language(HIP) so header-only hipHeaders works without libamdhip64.so.
  # Clang's HIP driver implicitly links -lamdhip64 when compiling+linking a .hip source
  # during CMakeDetermineHIPCompiler's compiler-ID probe; -no-hip-rt suppresses that link
  # so CMake identifies Clang and loads Compiler/Clang-HIP.cmake (-x hip, -O3, -std=c++17).
  set(CMAKE_HIP_RUNTIME_LIBRARY NONE)
  list(PREPEND CMAKE_HIP_COMPILER_ID_TEST_FLAGS_FIRST "-no-hip-rt -v")
  list(APPEND CMAKE_HIP_COMPILER_ID_TEST_FLAGS "-c")
endif()
enable_language(HIP)
if(NOT CMAKE_HIP_COMPILER_ID)
  message(FATAL_ERROR
    "Failed to identify HIP compiler (CMAKE_HIP_COMPILER_ID is empty). "
    "Without compiler identification CMake omits -x hip, -O3 -DNDEBUG, and -std=c++17.")
endif()

# --- Build speed & compile-RAM controls: ccache/sccache, lld, Ninja HIP job pool ---
option(Q4_USE_CCACHE "Use ccache or sccache compiler launcher when available" ON)
if(Q4_USE_CCACHE)
  find_program(Q4_COMPILER_CACHE NAMES ccache sccache)
  if(Q4_COMPILER_CACHE)
    get_filename_component(_q4_ccache_name "${Q4_COMPILER_CACHE}" NAME)
    if(_q4_ccache_name STREQUAL "ccache")
      get_filename_component(_q4_repo_root "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)
      set(_q4_cxx_launcher "${CMAKE_COMMAND}" -E env "CCACHE_BASEDIR=${_q4_repo_root}" "${Q4_COMPILER_CACHE}")
      # clang++ -x hip -E emits a binary offload bundle that defeats ccache's default preprocessor parser;
      # CCACHE_DEPEND=1 reads the compiler's -MD depfile directly for direct-mode HIP cache hits.
      set(_q4_hip_launcher "${CMAKE_COMMAND}" -E env "CCACHE_BASEDIR=${_q4_repo_root}" "CCACHE_DEPEND=1" "${Q4_COMPILER_CACHE}")
    else()
      set(_q4_cxx_launcher "${Q4_COMPILER_CACHE}")
      set(_q4_hip_launcher "${Q4_COMPILER_CACHE}")
    endif()
    if(NOT CMAKE_CXX_COMPILER_LAUNCHER)
      set(CMAKE_CXX_COMPILER_LAUNCHER ${_q4_cxx_launcher})
    endif()
    if(NOT CMAKE_HIP_COMPILER_LAUNCHER)
      set(CMAKE_HIP_COMPILER_LAUNCHER ${_q4_hip_launcher})
    endif()
    message(STATUS "Compiler cache enabled: ${Q4_COMPILER_CACHE}")
  endif()
endif()

option(Q4_USE_LLD "Use ld.lld linker when available" ON)
if(Q4_USE_LLD)
  find_program(Q4_LLD_PROGRAM NAMES ld.lld)
  if(Q4_LLD_PROGRAM)
    add_link_options(-fuse-ld=lld)
    message(STATUS "Linker enabled: ld.lld (${Q4_LLD_PROGRAM})")
  endif()
endif()

set(Q4_HIP_COMPILE_JOBS "4" CACHE STRING "Max concurrent HIP compile jobs in Ninja job pool (0 = unlimited)")
if(Q4_HIP_COMPILE_JOBS GREATER 0)
  set_property(GLOBAL APPEND PROPERTY JOB_POOLS "hip_compile=${Q4_HIP_COMPILE_JOBS}")
endif()

if(Q4_USE_KFD)
  # Strip libamdhip64 & ROCm lib directories implicitly injected by CMake's HIP language detector.
  list(FILTER CMAKE_HIP_IMPLICIT_LINK_LIBRARIES EXCLUDE REGEX "amdhip64")
  list(FILTER CMAKE_HIP_IMPLICIT_LINK_DIRECTORIES EXCLUDE REGEX "rocm|clr|hip")
  set(CMAKE_HIP_RUNTIME_LIBRARY NONE)
endif()

find_package(Threads REQUIRED)
find_library(ZSTD_LIBRARY NAMES zstd libzstd REQUIRED)
find_path(ZSTD_INCLUDE_DIR zstd.h REQUIRED)

if(NOT Q4_USE_KFD)
  # Help CMake locate amd_comgr when ROCM_PATH doesn't symlink it directly
  if(NOT DEFINED amd_comgr_DIR)
    file(GLOB _comgr_candidates "/nix/store/*-rocm-comgr-*/lib/cmake/amd_comgr")
    if(_comgr_candidates)
      list(GET _comgr_candidates 0 _comgr_first)
      set(amd_comgr_DIR "${_comgr_first}" CACHE PATH "amd_comgr CMake dir")
    endif()
  endif()
  if(NOT DEFINED GPU_TARGETS)
    set(GPU_TARGETS "${Q4_HIP_ARCH}" CACHE STRING "AMD GPU targets for hip-config")
  endif()
  find_package(hip CONFIG REQUIRED)
else()
  find_path(Q4_HIP_INCLUDE_DIR hip/hip_runtime_api.h
    HINTS "$ENV{HIP_PATH}/include" "$ENV{ROCM_PATH}/include"
    REQUIRED
  )
  message(STATUS "Direct /dev/kfd + HSA AQL runtime enabled (Q4_USE_KFD=ON, headers=${Q4_HIP_INCLUDE_DIR})")
endif()

add_compile_definitions(
  STRATA_USE_HIP=1
  STRATA_WMMA_GFX11=1
  STRATA_KV_FP8=1
  STRATA_Q4_OPT=1
  STRATA_Q4_PLE_BATCH_BUILD=1
  STRATA_GDN_PAIR_GROUPED=1
  STRATA_VERIFY_MAX_T=16
)

set(Q4_HIP_COMPAT "${CMAKE_CURRENT_SOURCE_DIR}/include/strata/hip_compat")
set(Q4_FORCE_HIP "${Q4_HIP_COMPAT}/cuda_runtime.h")
set(Q4_FORCE_FP16 "${Q4_HIP_COMPAT}/cuda_fp16.h")

add_library(q4_hip_rt INTERFACE)
target_include_directories(q4_hip_rt BEFORE INTERFACE "${Q4_HIP_COMPAT}" "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_compile_options(q4_hip_rt INTERFACE
  "$<$<COMPILE_LANGUAGE:CXX>:-include;${Q4_FORCE_HIP}>"
  "$<$<COMPILE_LANGUAGE:HIP>:-include;${Q4_FORCE_HIP};-w>"
)
if(Q4_USE_KFD)
  set_source_files_properties(src/kfd/kfd_blit.cu PROPERTIES LANGUAGE HIP)
  add_library(q4_kfd STATIC
    src/kfd/kfd_device.cpp
    src/kfd/kfd_elf.cpp
    src/kfd/kfd_queue.cpp
    src/kfd/kfd_graph.cpp
    src/kfd/kfd_hip_api.cpp
    src/kfd/kfd_blit.cu
  )
  if(Q4_HIP_COMPILE_JOBS GREATER 0)
    set_target_properties(q4_kfd PROPERTIES JOB_POOL_COMPILE hip_compile)
  endif()
  target_compile_definitions(q4_kfd PUBLIC __HIP_PLATFORM_AMD__=1 Q4_USE_KFD=1)
  target_include_directories(q4_kfd PUBLIC "${Q4_HIP_INCLUDE_DIR}" "${CMAKE_CURRENT_SOURCE_DIR}/include" PRIVATE "${ZSTD_INCLUDE_DIR}")
  target_compile_options(q4_kfd PRIVATE "$<$<COMPILE_LANGUAGE:HIP>:-w>")
  target_link_libraries(q4_kfd PUBLIC "${ZSTD_LIBRARY}" Threads::Threads)
  target_link_libraries(q4_hip_rt INTERFACE q4_kfd)
else()
  target_link_libraries(q4_hip_rt INTERFACE hip::host)
endif()

# --- CPU core: container reader, S_K codecs, GGUF/PLE direct IO, suffix drafter, vision CPU ---
set_source_files_properties(src/artifact/gguf_reader.cpp PROPERTIES COMPILE_DEFINITIONS STRATA_GGUF_MAIN_DISABLED)
add_library(q4_core STATIC
  src/io/storage_io.cpp
  src/io/embed_disk.cpp
  src/artifact/strata_reader.cpp
  src/artifact/gguf_reader.cpp
  src/artifact/dequant.cpp
  src/quant/sk_codecs.cpp
  src/platform/direct_file.cpp
  src/platform/memory.cpp
  src/kernels/ngram.cpp
  src/ngram/ple_reader.cpp
  src/ling32/ling32_vision.cpp
  src/q4lite/q4_file.cpp
  src/q4lite/q4_ple.cpp
  src/q4lite/q4_tier.cpp
  src/q4lite/q4_draft.cpp
  src/spec/suffix_drafter.cpp
  src/harness/snapshot_io.cpp
)
target_include_directories(q4_core PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/third_party/stb"
  "${ZSTD_INCLUDE_DIR}"
)
target_link_libraries(q4_core PUBLIC "${ZSTD_LIBRARY}" Threads::Threads)
set_source_files_properties(src/quant/sk_codecs.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mfma;-mf16c")

# --- Hard-bounded static memory pool (HIP UMA / NonCoherent) ---
add_library(q4_pool STATIC src/pool/mem_pool.cpp)
target_include_directories(q4_pool PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(q4_pool PUBLIC q4_hip_rt Threads::Threads)

# --- GPU HIP kernels & Qwen4-35B-A3B engine ---
set(Q4_GPU_SOURCES
  # Shared S_K + Vision GPU kernels
  src/ling32/ling32_kernels.cu
  src/ling32/ling32_layers.cu
  src/ling32/ling32_vision_gpu.cu
  # GDN + QSA mixer kernels
  src/kernels/cuda/qsa.cu
  src/kernels/cuda/qsa_decode_attn.cu
  src/kernels/cuda/qsa_select.cu
  src/kernels/cuda/fused_gdn.cu
  src/kernels/cuda/verify_kernels.cu
  src/kernels/cuda/rope.cu
  src/kernels/cuda/kv_q8.cu
  src/kernels/cuda/kv_q4.cu
  src/kernels/cuda/native_rope.cu
  src/kernels/cuda/native_qsa.cu
  src/kernels/cuda/native_qsa_indexer.cu
  # Qwen4 engine (gfx1103)
  src/q4lite/q4_model.cu
  src/q4lite/q4_glue.cu
  src/q4lite/q4_gemv.cu
  src/q4lite/q4_hc.cu
  src/q4lite/q4_router.cu
  src/q4lite/pm_wmma_lowbit.cu
  src/q4lite/pm_wmma_midbit.cu
  src/q4lite/pm_wmma_s8_bf16.cu
  src/q4lite/pm_gemv_moe.cu
  src/q4lite/pm_opt_layout.cu
  src/q4lite/q4_moe_host.cu
  src/q4lite/q4_engine.cu
  src/q4lite/q4_mtp.cu
  src/q4lite/q4_spec.cu
  src/q4lite/q4_tier.cu
  src/q4lite/q4_mixers_fn.cu
  src/q4lite/q4_gdn.cu
  src/q4lite/q4_gdn_wmma.cu
  src/q4lite/q4_attn.cu
)
set_source_files_properties(${Q4_GPU_SOURCES} PROPERTIES LANGUAGE HIP)

add_library(q4_gpu STATIC ${Q4_GPU_SOURCES})
if(Q4_HIP_COMPILE_JOBS GREATER 0)
  set_target_properties(q4_gpu PROPERTIES JOB_POOL_COMPILE hip_compile)
endif()
target_include_directories(q4_gpu PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/q4lite"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/ling32"
)
target_link_libraries(q4_gpu PUBLIC q4_core q4_pool q4_hip_rt)

add_executable(qwen4-engine src/q4lite/q4_main.cpp)
target_compile_definitions(qwen4-engine PRIVATE Q4LITE_VERSION="${PROJECT_VERSION}")
target_link_libraries(qwen4-engine PRIVATE q4_gpu)
if(Q4_USE_KFD)
  set_target_properties(qwen4-engine PROPERTIES LINKER_LANGUAGE CXX)
endif()

include(GNUInstallDirs)
install(TARGETS qwen4-engine
  RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
)

# --- Offline lossless checkpoint optimizer (when built from full repo checkout) ---
set(_Q4_TOOLS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../tools")
if(EXISTS "${_Q4_TOOLS_DIR}/strata_repack.cpp")
  add_executable(strata_repack "${_Q4_TOOLS_DIR}/strata_repack.cpp")
  target_include_directories(strata_repack PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include" "${ZSTD_INCLUDE_DIR}")
  target_link_libraries(strata_repack PRIVATE "${ZSTD_LIBRARY}" Threads::Threads)
  install(TARGETS strata_repack
    RUNTIME DESTINATION ${CMAKE_INSTALL_BINDIR}
  )
endif()

# --- Lean unit tests ---
include(CTest)
if(BUILD_TESTING)
  foreach(_t q4_vision_prompt_test q4_mtp_reserve_test q4_mtp_q4math_test q4_storage_io_test q4_harness_proto_test q4_spec_policy_test q4_adaptive_vocab_test)
    add_executable(${_t} tests/q4lite/${_t}.cpp)
    target_include_directories(${_t} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/src/q4lite")
    target_link_libraries(${_t} PRIVATE q4_core)
    add_test(NAME ${_t} COMMAND ${_t})
  endforeach()
  # Link q4_pool into q4_harness_proto_test so CPU-only snapshot tests exercise the real Q4_TRAP_HOST_ALLOC guard.
  target_link_libraries(q4_harness_proto_test PRIVATE q4_pool)
  if(Q4_USE_KFD)
    set_target_properties(q4_harness_proto_test PROPERTIES LINKER_LANGUAGE CXX)
  endif()

  if(TARGET strata_repack AND EXISTS "${_Q4_TOOLS_DIR}/test_strata_repack.cpp")
    add_executable(test_strata_repack "${_Q4_TOOLS_DIR}/test_strata_repack.cpp")
    target_include_directories(test_strata_repack PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/include")
    target_link_libraries(test_strata_repack PRIVATE q4_core)
    add_test(NAME test_strata_repack COMMAND test_strata_repack $<TARGET_FILE:strata_repack>)
  endif()

  add_executable(q4_mem_pool_test tests/q4lite/q4_mem_pool_test.cpp)
  target_link_libraries(q4_mem_pool_test PRIVATE q4_pool)
  if(Q4_USE_KFD)
    set_target_properties(q4_mem_pool_test PROPERTIES LINKER_LANGUAGE CXX)
  endif()
  add_test(NAME q4_mem_pool_test COMMAND q4_mem_pool_test)
  set_tests_properties(q4_mem_pool_test PROPERTIES LABELS "gpu")

  if(Q4_USE_KFD)
    set_source_files_properties(tests/q4lite/q4_kfd_replay_test.cu PROPERTIES LANGUAGE HIP)
    add_executable(q4_kfd_replay_test tests/q4lite/q4_kfd_replay_test.cu)
    target_link_libraries(q4_kfd_replay_test PRIVATE q4_hip_rt)
    set_target_properties(q4_kfd_replay_test PROPERTIES LINKER_LANGUAGE CXX)
    if(Q4_HIP_COMPILE_JOBS GREATER 0)
      set_target_properties(q4_kfd_replay_test PROPERTIES JOB_POOL_COMPILE hip_compile)
    endif()
    add_test(NAME q4_kfd_replay_test COMMAND q4_kfd_replay_test)
    set_tests_properties(q4_kfd_replay_test PROPERTIES LABELS "gpu")
  endif()
endif()
