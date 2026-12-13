# qwen4-780m: stripped HIP (gfx1103) Qwen4-35B-A3B inference engine derived from Strata strata-q4-lite.
cmake_minimum_required(VERSION 3.24)
project(qwen4_780m VERSION 0.1.0 LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(Q4_HIP_ARCH "gfx1103" CACHE STRING "AMD HIP GPU architecture target")
set(CMAKE_HIP_ARCHITECTURES ${Q4_HIP_ARCH})
set(CMAKE_HIP_STANDARD 17)
enable_language(HIP)

# Help CMake locate amd_comgr when ROCM_PATH doesn't symlink it directly
if(NOT DEFINED amd_comgr_DIR)
  file(GLOB _comgr_candidates "/nix/store/*-rocm-comgr-*/lib/cmake/amd_comgr")
  if(_comgr_candidates)
    list(GET _comgr_candidates 0 _comgr_first)
    set(amd_comgr_DIR "${_comgr_first}" CACHE PATH "amd_comgr CMake dir")
  endif()
endif()
find_package(hip CONFIG REQUIRED)
find_package(Threads REQUIRED)

find_library(ZSTD_LIBRARY NAMES zstd libzstd REQUIRED)
find_path(ZSTD_INCLUDE_DIR zstd.h REQUIRED)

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
target_link_libraries(q4_hip_rt INTERFACE hip::host)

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
  src/ling32/ling32_moe_tc.cu
  src/ling32/ling32_vision_gpu.cu
  # GDN + QSA mixer kernels
  src/kernels/cuda/qsa.cu
  src/kernels/cuda/qsa_decode_attn.cu
  src/kernels/cuda/qsa_prompt_attn.cu
  src/kernels/cuda/qsa_select.cu
  src/kernels/cuda/qsa_pattn.cu
  src/kernels/cuda/fused_gdn.cu
  src/kernels/cuda/verify_kernels.cu
  src/kernels/cuda/rope.cu
  src/kernels/cuda/kv_q8.cu
  src/kernels/cuda/kv_q4.cu
  src/kernels/cuda/kv_stream.cu
  src/kernels/cuda/native_rope.cu
  src/kernels/cuda/native_qsa.cu
  src/kernels/cuda/native_qsa_indexer.cu
  src/kernels/cuda/native_qsa_score.cu
  src/prefill/gdn_chunk.cu
  # Qwen4 engine (gfx1103)
  src/q4lite/q4_model.cu
  src/q4lite/q4_glue.cu
  src/q4lite/q4_gemv.cu
  src/q4lite/q4_hc.cu
  src/q4lite/q4_router.cu
  src/q4lite/q4_moe.cu
  src/q4lite/q4_engine.cu
  src/q4lite/q4_mtp.cu
  src/q4lite/q4_spec.cu
  src/q4lite/q4_tier.cu
  src/q4lite/q4_mixers_fn.cu
  src/q4lite/q4_gdn.cu
  src/q4lite/q4_gdn_tc.cu
  src/q4lite/q4_gdn_wmma.cu
  src/q4lite/q4_attn.cu
)
set_source_files_properties(${Q4_GPU_SOURCES} PROPERTIES LANGUAGE HIP)
set_source_files_properties(src/prefill/gdn_chunk.cu PROPERTIES COMPILE_OPTIONS "-include;${Q4_FORCE_FP16}")

add_library(q4_gpu STATIC ${Q4_GPU_SOURCES})
target_include_directories(q4_gpu PUBLIC
  "${CMAKE_CURRENT_SOURCE_DIR}/include"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/q4lite"
  "${CMAKE_CURRENT_SOURCE_DIR}/src/ling32"
)
target_link_libraries(q4_gpu PUBLIC q4_core q4_pool q4_hip_rt)

add_executable(qwen4-engine src/q4lite/q4_main.cpp)
target_compile_definitions(qwen4-engine PRIVATE Q4LITE_VERSION="${PROJECT_VERSION}")
target_link_libraries(qwen4-engine PRIVATE q4_gpu)

# --- Lean unit tests ---
enable_testing()
foreach(_t q4_vision_prompt_test q4_mtp_reserve_test q4_mtp_q4math_test q4_storage_io_test q4_harness_proto_test)
  add_executable(${_t} tests/q4lite/${_t}.cpp)
  target_include_directories(${_t} PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/src" "${CMAKE_CURRENT_SOURCE_DIR}/src/q4lite")
  target_link_libraries(${_t} PRIVATE q4_core)
  add_test(NAME ${_t} COMMAND ${_t})
endforeach()

add_executable(q4_mem_pool_test tests/q4lite/q4_mem_pool_test.cpp)
target_link_libraries(q4_mem_pool_test PRIVATE q4_pool)
add_test(NAME q4_mem_pool_test COMMAND q4_mem_pool_test)
