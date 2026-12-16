# Zero-ROCm Direct `/dev/kfd` + HSA AQL + AOT `.hsaco` Runtime Design

> **Status: Implemented & Default (`-DQ4_USE_KFD=ON`).** Shipped in `engine/src/kfd/` across commits `f94bd3a` (Phase 1 core KFD/AQL runtime), `68607fa` (default `Q4_USE_KFD=ON`, `AMDKFD_IOC_WAIT_EVENTS` IRQ wait, parameterized AQL replay, zero-ROCm Nix closure), `3e39aff` (lazy AQL queues + `B=2..16` parameterized AQL replay), `54c4397` (barrier-free concurrent AQL dispatch), `d551870` (non-coherent GTT expert allocation + `2×32 MiB` async GPU blit eliminating the 16.1% `USERPTR` compaction stall), and Stage-2 `-g11opt` integration + multi-queue `I.s_ovl` `commit || refresh` overlap (`5a78c1a`: **`3.7 MiB`** binary, **`787.0 KiB`** `.hip_fatbin`, **`474`** GPU kernels across 33 TUs, **`2,130.9 KiB`** `.text`, **`0` spills**, max VGPR **`128`**, max TU **`7.99 s`**, strictly 5 `DT_NEEDED` libs: `libzstd`, `libstdc++`, `libm`, `libgcc_s`, `libc`). See [BENCHMARK.md](BENCHMARK.md) for current measurements and pre-KFD commit pointers (`59f1f00`). The inventory figures in §1 below reflect the original pre-cleanup audit baseline.

**Target:** `qwen4-engine` on AMD Radeon 780M (`gfx1103`, RDNA 3 APU, 12 CUs / 6 WGPs, `29.02 GiB` OS RAM + `2.00 GiB` BIOS UMA VRAM / `20.00 GiB` TTM GTT DDR5-5600, Linux 7.3.8, KFD 1.23)

---

## Executive Summary

**Decision:** Implement a self-contained static library `libq4_kfd.a` (~1,200–1,500 LOC C++20 + one 40-line blit kernel TU) that provides the **exact 45 HIP compiler-ABI and runtime symbols** imported by `qwen4-engine`, backed directly by Linux `/dev/kfd` + `/dev/dri/renderD128` `ioctl()`/`mmap()`, HSA AQL compute queues, and an in-process `.hip_fatbin` / `.hsaco` ELF64 + MsgPack loader.

**Why this beats rewriting `<<<...>>>` call sites:**
- `qwen4-engine` contains **530 `<<<...>>>` launches** across 37 files and **298 `__global__` definitions** (expanding to **1,451** instantiated `gfx1103` kernels across **27** GPU translation units).
- Clang's HIP frontend (`clang++ -x hip --offload-arch=gfx1103`) **already** compiles all kernels AOT into standard `gfx1103` `.hsaco` ELF64 objects embedded in `.hip_fatbin`, and lowers every `<<<...>>>` launch to just 6 compiler-ABI C functions (`__hipRegisterFatBinary`, `__hipUnregisterFatBinary`, `__hipRegisterFunction`, `__hipRegisterVar`, `__hipPushCallConfiguration`, `__hipPopCallConfiguration`) + `hipLaunchKernel`.
- Keeping standard Clang HIP compilation with a **header-only** HIP include directory + `rocm-device-libs` bitcode at build time and linking `libq4_kfd.a` at link time achieves:
  1. **Zero edits** to any of the 31 `.cu` files or 530 kernel launches.
  2. **0.0% kernel codegen change** (exact same LLVM AMDGPU backend, WMMA, `v_dot4_i32_iu8`, DPP, and `ocml`/`ockl` bitcode).
  3. **Zero ROCm runtime dependencies**: drops **28 shared libraries (~205 MiB)** (`libLLVM.so.22.0` 113 MB, `libamd_comgr.so.3` 53 MB, `libamdhip64.so.7` 27 MB, `libhsa-runtime64.so.1` 4.6 MB, `librocprofiler-register`, `libX11`, `libOpenGL`, `libGLX`, `libdrm*`, `libelf`, `libnuma`, `libxml2`, `libglog`, `libfmt`).
  4. **Trivial A/B toggle**: `-DQ4_GPU_BACKEND=kfd|rocm` switches link target (`q4_kfd` vs `hip::host`) with identical engine sources.

### Empirically Verified Results on This Radeon 780M (`gfx1103`)

Compiled the **exact same `bw_cmp.o`** (via header-only HIP includes) and linked once against ROCm 7.2.4 (`libamdhip64.so.7`) and once against our zero-ROCm PoC (`kfd_hip_poc.o`):

| Metric | ROCm 7.2.4 (`libamdhip64`) | Direct `/dev/kfd` + AQL (`libq4_kfd` PoC) | Delta |
|---|---:|---:|---:|
| Linked shared libs (`ldd`) | **35 libs** (~205 MiB ROCm/LLVM/X11/GL) | **7 libs** (`libc`, `libstdc++`, `libm`, `libgcc_s`, `libpthread`, `libzstd`, `ld-linux`) | **-28 libs (zero ROCm)** |
| Process `VmRSS` (w/ 36 MiB test buffers) | **196.0 MiB** (~160 MiB runtime overhead) | **21.2 MiB** (GTT) / **45.7 MiB** (USERPTR) (~10 MiB runtime overhead) | **~150–175 MiB RSS saved** |
| Process `VmSize` | **4,675 MiB** | **60.5 MiB** | **-4,615 MiB** |
| `VRAM` read BW (12 MiB, 100 iters) | **76.1 GB/s** (`16.540 ms`) | **76.4 GB/s** (`16.472 ms`) | **+0.4%** |
| `Host NonCoherent` read BW (weights path) | **76.4 GB/s** (`16.460 ms`) | **76.4 GB/s** (`16.474 ms` GTT) / **75.6 GB/s** (2M THP USERPTR) | **0.0% loss** |
| Verified GPU features in PoC | — | `k_add`, `__device__` globals, `extern __shared__`, 272 B/lane scratch spill, FP16 WMMA, INT8 `sudot4`, multi-stream events, 100 MHz timestamps, single-doorbell AQL graph capture/replay | **45/45 symbols covered, 100% PASS** |
| Compilers verified end-to-end | ROCm Clang 22.0.0 | **Both** ROCm Clang 22.0.0 (`CCOB` v3 zstd) **and** stock upstream Clang 21.1.8 (`__CLANG_OFFLOAD_BUNDLE__`) | **Both pass** |

---

## 1. Complete Audit of `/workspace/engine/`

### 1.1 Exact Imported HIP Symbol Surface (45 Symbols Total)

Verified directly via `readelf -Ws --dyn-syms` on `/workspace/build/engine/qwen4-engine` (45 symbols) and `q4_mem_pool_test` (9 symbols, a strict subset):

| Category | Count | Exact Symbols |
|---|---:|---|
| **Compiler ABI (Fatbin & Launch)** | 7 | `__hipRegisterFatBinary`, `__hipUnregisterFatBinary`, `__hipRegisterFunction`, `__hipRegisterVar`, `__hipPushCallConfiguration`, `__hipPopCallConfiguration`, `hipLaunchKernel` |
| **Device & Error Queries** | 7 | `hipSetDevice`, `hipGetDevice`, `hipDeviceGetAttribute`, `hipGetDevicePropertiesR0600` (macro target of `hipGetDeviceProperties`), `hipGetErrorString`, `hipGetLastError`, `hipDeviceSynchronize` |
| **Memory Allocation** | 6 | `hipMalloc`, `hipFree`, `hipHostMalloc`, `hipFreeHost`, `hipHostGetDevicePointer`, `hipMemGetInfo` |
| **Transfers & Fills** | 4 | `hipMemcpy`, `hipMemcpyAsync`, `hipMemset`, `hipMemsetAsync` |
| **Device Globals** | 2 | `hipGetSymbolAddress`, `hipMemcpyToSymbol` |
| **Kernel Attributes** | 1 | `hipFuncSetAttribute` |
| **Streams** | 6 | `hipStreamCreate`, `hipStreamCreateWithFlags`, `hipStreamDestroy`, `hipStreamSynchronize`, `hipStreamQuery`, `hipStreamWaitEvent` |
| **Events** | 6 | `hipEventCreate`, `hipEventCreateWithFlags`, `hipEventDestroy`, `hipEventRecord`, `hipEventSynchronize`, `hipEventElapsedTime` |
| **Graphs** | 6 | `hipStreamBeginCapture`, `hipStreamEndCapture`, `hipGraphInstantiateWithFlags`, `hipGraphLaunch`, `hipGraphDestroy`, `hipGraphExecDestroy` |

*Note on unused shims in [cuda_runtime.h](../engine/include/strata/hip_compat/cuda_runtime.h):* `cudaLaunchKernelEx` (`pdl.hpp`, `ling32_kernels.hpp`, `q4_sublayer_mega.cuh`), `cudaOccupancyMaxActiveBlocksPerMultiprocessor`, `cudaMemcpy2DAsync`, `cudaMemcpyPeer*`, `cudaHostRegister`, and `cudaLaunchHostFunc` are either `#if !defined(STRATA_USE_HIP)` or dead code and are **not** referenced by the compiled HIP binary. (`hipLaunchKernelGGL` in `ling32_kernels.hpp:43` is a macro expanding to `<<<...>>>`.)

### 1.2 Kernel, Binary, Global, LDS, Scratch, and Intrinsic Inventory

Scanned all 27 `.hip_fatbin` offload bundles inside `qwen4-engine`:

- **Kernel launch sites:** `530` `<<<grid, block, shmem, stream>>>` launches across 37 files (top files: `q4_hc.cu` 93, `q4_moe.cu` 55, `q4_attn.cu` 49, `q4_router.cu` 48, `q4_gdn.cu` 28, `qsa_select.cu` 27, `q4_mtp.cu` 22).
- **Instantiated kernels:** `298` `__global__` definitions → **`1,451` compiled `gfx1103` kernels** across `27` `.hsaco` ELFs.
- **Code object size:** `2.94 MiB` compressed (`CCOB` v3, ZSTD method=1) → `16.05 MiB` uncompressed ELFs → **`17.05 MiB`** total `PT_LOAD` GPU image bytes (all ELF `EI_ABIVERSION = 4` = Code Object V5, `amdhsa.version = [1, 2]`, `wavefront_size = 32`).
- **Relocations:** Only **1** dynamic relocation across all 27 HSACOs (`R_AMDGPU_ABS64` type `3` in `q4_moe.cu` bundle). Loader supports `R_AMDGPU_ABS64 (3)`, `R_AMDGPU_RELATIVE64 (11)`, and `R_AMDGPU_REL64 (12)`.
- **`__device__` globals:**
  - Host-accessed via `__hipRegisterVar` / `hipGetSymbolAddress` / `hipMemcpyToSymbol`: **only 2**, both in `src/q4lite/q4_moe.cu` (`g_e8p_tab` 2,048 B and `g_trit_tab` 2,048 B).
  - Device-only `.bss` (resolved internally in `.hsaco` `PT_LOAD`): `g_arg_v`, `g_arg_i`, `g_arg_ctr` in `src/q4lite/q4_glue.cu`.
  - Zero `__constant__` or `__managed__` variables.
- **Shared memory (LDS):** `9` `extern __shared__` declarations (`gdn_chunk.cu`, `ling32_kernels.cu`, `q4_glue.cu`, `q4_moe.cu`, `q4_moe_i8_dev.inc`, `qsa.cu`); max fixed LDS = `52,288 B`; total fixed + dynamic ≤ `65,536 B` (64 KiB on `gfx1103`).
- **Private scratch memory (CRITICAL):** **`195` kernels have `private_segment_fixed_size > 0`** (up to **`2,060 B/lane`**; `0` kernels use `uses_dynamic_stack`). Scratch backing **must** be configured per queue on demand.
- **Kernarg metadata (`.value_kind` across all 1,451 kernels):**
  - Explicit args (max 30 args, max `kernarg_segment_size = 1,368 B`): strictly `by_value` (6,662) and `global_buffer` (11,312).
  - Hidden COV5 args: 1,221 kernels need none; 196 use standard COV5 block/group/remainder/offset/grid_dims; **33 kernels additionally require `hidden_dynamic_lds_size` (u32 = `sharedMemBytes`)**; 1 kernel (`strata::kernels`) has `hidden_hostcall_buffer` (u64 = 0).
- **Device intrinsics:** `__builtin_amdgcn_wmma_f32_16x16x16_{f16,bf16}_w32`, `__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32`, `__builtin_amdgcn_sudot4`, `__builtin_amdgcn_perm`, `__builtin_amdgcn_mov_dpp`, `__builtin_amdgcn_permlanex16`, `__builtin_amdgcn_readfirstlane`, `__builtin_amdgcn_alignbyte`, `__builtin_amdgcn_fence`, `__builtin_amdgcn_wave_barrier`, `__builtin_amdgcn_s_sleep`, plus `<hip/hip_fp16.h>` and OCML math (`expf`, `rsqrtf`, `cosf`, `sinf`, `tanhf`).
- **Device properties & attributes read by engine:**
  - `hipDeviceProp_t`: `gcnArchName` (`"gfx1103"`), `multiProcessorCount` (**`6`** WGPs — matches ROCm 7.2.4, NOT 12 CUs!), `name`, `warpSize` (`32`), `integrated` (`1`), `major` (`11`), `minor` (`0`), `sharedMemPerBlock` (`65536`), `totalGlobalMem` (`24 GiB`).
  - `hipDeviceGetAttribute`: `Integrated` (`1`), `MultiprocessorCount` (`6`), `MaxSharedMemoryPerBlock` (`65536`), `ComputeCapabilityMajor` (`11`), `ComputeCapabilityMinor` (`0`), `ClockRate` (`2700000` kHz), `MemoryClockRate` (`2800000` kHz), `MemoryBusWidth` (`128`).
- **Stream / Event / Graph patterns:**
  - `q4_engine.cu` creates two non-blocking streams (`I.s`, `I.s2`) and uses **fork-join event sync inside captured graphs** (`cudaEventRecord(ev_fork, st)` → `cudaStreamWaitEvent(s2, ev_fork, 0)` → shared expert on `s2` → `cudaEventRecord(ev_join, s2)` → `cudaStreamWaitEvent(st, ev_join, 0)`).
  - `q4_attn.cu`, `q4_spec.cu`, and `q4_gdn.cu` issue `cudaMemcpyAsync(D2D)` and `cudaMemsetAsync` **inside captured graphs**.
  - `q4_mixers_fn.cu` uses a worker stream pool (`wst_[]`, `wev_[]`, `ev_fork_`) for multi-slot batching (`B > 1`).
  - `gdn_chunk.cu` uses `cudaEventCreate` / `cudaEventRecord` / `cudaEventSynchronize` / `cudaEventElapsedTime` when profiling.

---

## 2. Verified Hardware & Linux 7.3.8 KFD Interface (`gfx1103`)

### 2.1 Sysfs Topology & DRM Properties (Measured on Host)

- **Node 0 (CPU):** 16 threads (Zen 4), 1 mem bank (`30,426,632 kB` = **`29.02 GiB`** OS `MemTotal` DDR5-5600 after reducing BIOS VRAM carveout `4 GiB → 2 GiB`; was `27.05 GiB` at initial bring-up).
- **Node 1 (iGPU — Radeon 780M):**
  - `gpu_id = 10249`, `vendor_id = 0x1002`, `device_id = 0x1900`, `gfx_target_version = 110003` (`gfx1103`), `drm_render_minor = 128` (`/dev/dri/renderD128`).
  - Compute geometry: `simd_count = 24`, `array_count = 2`, `cu_per_simd_array = 6`, `simd_per_cu = 2` → **12 CUs = 6 WGPs**, `wave_front_size = 32`, `max_waves_per_simd = 16`, `max_slots_scratch_cu = 32` (**384** scratch wave slots), `lds_size_in_kb = 64`.
  - Queues & CWSR: `num_cp_queues = 8`, `num_sdma_engines = 1`, `num_sdma_queues_per_engine = 6`, `cwsr_size = 4,186,112` (`0x3fe000`), `ctl_stack_size = 8,192`.
  - Clocks: `max_engine_clk_fcompute = 2700` MHz, GPU timestamp counter (`GET_CLOCK_COUNTERS` & `amd_signal_t.{start,end}_ts`) = **100.0 MHz** (10 ns/tick).
  - `capability = 0x2b03a280`: `DoorbellType = 2` (8-byte 64-bit SOC15 doorbells in 8 KiB aperture), **`AQLQueueDoubleMap = 0`** (no ring double-mapping required!), `SVMAPISupported = 1`, `DebugSupportedFirmware = 1`, `ASICRevision = 12`.
  - Memory banks & DRM sysfs (current live host config):
    - DRM `/sys/class/drm/renderD128/device/mem_info_*`: `vram_total = vis_vram_total = 2,147,483,648 B` (**`2.00 GiB`** full-BAR CPU-visible BIOS UMA carveout, reduced from `4 GiB`), `gtt_total = 21,474,836,480 B` (**`20.00 GiB`** via `ttm.pages_limit=5242880` / `ttm.page_pool_size=5242880`).
    - KFD `mem_banks/0`: `heap_type = 1`, `width = 128`, `mem_clk_max = 2800` MHz (`AMDKFD_IOC_AVAILABLE_MEMORY` is the exact source of `hipMemGetInfo` free bytes; previously reported `~24,571 MiB` when `ttm.pages_limit` was 24 GiB).

### 2.2 Exact KFD Initialization Sequence (Verified Against ROCR 7.2.4 Trace & Live PoC)

1. `kfd_fd = open("/dev/kfd", O_RDWR | O_CLOEXEC)`
2. `ioctl(kfd_fd, AMDKFD_IOC_GET_VERSION, &ver)` → `1.23`
3. Parse `/sys/class/kfd/kfd/topology/nodes/*` for first node with `gpu_id != 0 && simd_count > 0`; open `/dev/dri/renderD<drm_render_minor>` (`drm_fd`).
4. **Two-step aperture query** (passing `num_of_nodes > actual` fails with `EINVAL` on Linux 7.3.8!):
   - First `ioctl(kfd_fd, AMDKFD_IOC_GET_PROCESS_APERTURES_NEW, {ptr=0, num_of_nodes=0})` → returns `num_of_nodes = 1`.
   - Second `ioctl` with `aps[1]` → returns:
     - `lds_base = 0x1000000000000` (`group_segment_aperture_base_hi = 0x10000`)
     - `scratch_base = 0x2000000000000` (`private_segment_aperture_base_hi = 0x20000`)
     - `gpuvm = [0x10000 .. 0x7fffffffffff]` (matches normal x86_64 user VA space!)
5. `ioctl(kfd_fd, AMDKFD_IOC_ACQUIRE_VM, {drm_fd, gpu_id})`
6. `ioctl(kfd_fd, AMDKFD_IOC_SET_MEMORY_POLICY, {gpu_id, default_policy=NONCOHERENT(1), alternate_policy=COHERENT(0), alt_base=0x200000, alt_size=0x7fffffe00000})`
7. If KFD ≥ 1.14: `ioctl(kfd_fd, AMDKFD_IOC_RUNTIME_ENABLE, {r_debug=0, mode_mask=0})`
8. Allocate shared signal pool (`4096 × 64 B = 256 KiB` coherent uncached GTT) and optional KFD signal event page (`32 KiB` GTT + `AMDKFD_IOC_CREATE_EVENT(KFD_IOC_EVENT_SIGNAL, auto_reset=1)` for zero-CPU blocking sync).

### 2.3 Exact Memory Allocation Flags & Critical UMA/TLB Performance Rules

Every allocation goes through `mmap` VA reservation → `AMDKFD_IOC_ALLOC_MEMORY_OF_GPU` → `AMDKFD_IOC_MAP_MEMORY_TO_GPU` (→ `mmap(va, sz, RW, MAP_SHARED | MAP_FIXED, drm_fd, mmap_offset)` for non-`USERPTR` CPU-accessible buffers):

| Purpose | KFD Allocation Flags | Hex | Backing / CPU Map | Notes & Measured BW |
|---|---|---|---:|---|
| **`WeightsNonCoherent`** (`hipHostMalloc` w/ `NonCoherent`, 14.5 GiB) | `GTT \| WRITABLE \| NO_SUBSTITUTE` *(preferred)* or `USERPTR \| WRITABLE \| NO_SUBSTITUTE` | `0x90000002` / `0x90000004` | `drm_fd mmap` (GTT) or 2 MiB-aligned `MADV_HUGEPAGE` (USERPTR) | **76.4 GB/s** (100% of ROCm). **GTT preferred**: uses kernel `ttm.page_pool_size=20G` huge pages directly without `RLIMIT_MEMLOCK` pinning or anon RSS inflation! |
| **`HostControl`** (`hipHostMalloc` default/Coherent) | `USERPTR \| WRITABLE \| NO_SUBSTITUTE \| COHERENT` | `0x94000004` | Anonymous `mmap` (CPU == GPU VA) | Coherent CPU/GPU control structs (`h_report`, `h_embstage`). Avoid CPU-touching large read-only buffers marked `COHERENT` (triggers Zen 4 L3 snoop cap ~59 GB/s). |
| **`hipMalloc`** (KV, GDN, Scratch, DeviceMutable) | Try `VRAM \| WRITABLE \| PUBLIC \| NO_SUBSTITUTE` → fallback `GTT \| WRITABLE \| NO_SUBSTITUTE` | `0xb0000001` → `0x90000002` | `drm_fd mmap` (both CPU-visible!) | **76.4 GB/s**. `2.00 GiB` BIOS carveout is full-BAR `PUBLIC`; overflows cleanly into `20.00 GiB` non-coherent GTT at identical bandwidth! |
| **Code Objects (`.hsaco` `PT_LOAD`)** | `VRAM \| WRITABLE \| EXECUTABLE \| PUBLIC \| NO_SUBSTITUTE` | `0xf0000001` | `drm_fd mmap` | 17.05 MiB max across all 27 TUs (lazy-loaded per module on first launch/var access). |
| **`amd_queue_t`, `amd_signal_t`, Event Page** | `GTT \| WRITABLE \| NO_SUBSTITUTE \| COHERENT \| UNCACHED` | `0x96000002` | `drm_fd mmap` | Uncached coherent control memory visible immediately to CP and CPU. |
| **AQL Ring Buffer** | `USERPTR \| WRITABLE \| EXECUTABLE \| NO_SUBSTITUTE \| COHERENT \| UNCACHED` | `0xd6000004` | Anonymous `mmap` | `4096 × 64 B = 256 KiB` per queue (holds an entire 40-layer decode graph in 1 doorbell ring). |
| **Kernarg Ring & Graph Slabs** | `USERPTR \| WRITABLE \| NO_SUBSTITUTE \| COHERENT` | `0x94000004` | Anonymous `mmap` | 4 MiB per stream; CPU writes cached, GPU snoops on launch. |
| **EOP Buffer / CWSR Area** | EOP: `VRAM \| WRITABLE \| EXECUTABLE \| NO_SUBSTITUTE` (`4 KiB`); CWSR: `USERPTR \| WRITABLE \| NO_SUBSTITUTE` (`cwsr_size + ctl_stack_size`) | `0xd0000001` / `0x90000004` | GPU-only / anon | 4.0 MiB CWSR per active AQL queue. |

> **Critical Discovery — 2 MiB Alignment Required for Full Bandwidth:** Unaligned 4 KiB `USERPTR` buffers dropped from **76.4 GB/s → 66.8 GB/s (-12.6%)** due to GPU L2 page-table TLB misses. Using `KFD_IOC_ALLOC_MEM_FLAGS_GTT` (2 MiB TTM pages) or over-allocating + trimming to 2 MiB alignment with `madvise(..., MADV_HUGEPAGE)` for all allocations ≥ 2 MiB eliminates TLB thrashing completely.

### 2.4 AQL Queue Creation, Doorbell, Scratch, and Fence Scopes on `gfx1103`

1. **`amd_queue_t` exact offsets (verified against `amd_hsa_queue.h` and live trace):**
   - `type = 0` (`HSA_QUEUE_TYPE_MULTI`), `features = 1`, `base_address = ring_va`, `size = ring_packets` (4096).
   - `write_dispatch_id` at byte offset **`0x38` (56)**; `read_dispatch_id` at byte offset **`0x80` (128)**.
   - `group_segment_aperture_base_hi = lds_base >> 32` (`0x10000`); `private_segment_aperture_base_hi = scratch_base >> 32` (`0x20000`).
   - `max_cu_id = cu_count - 1` (`11`); `max_wave_id = max_slots_scratch_cu - 1` (`31`).
   - `read_dispatch_id_field_base_byte_offset = 0x80`; `queue_properties = (1 << 1) | (1 << 3)` (`IS_PTR64 | ENABLE_PROFILING` → enables hardware 100 MHz `start_ts`/`end_ts` in `amd_signal_t`).
2. **`AMDKFD_IOC_CREATE_QUEUE`:**
   - `queue_type = KFD_IOC_QUEUE_TYPE_COMPUTE_AQL (2)`, `ring_size = ring_packets * 64`, `write_pointer_address = &q->write_dispatch_id`, `read_pointer_address = &q->read_dispatch_id`, `eop_buffer_size = 4096`, `ctx_save_restore_size = cwsr_size (0x3fe000)`, `ctl_stack_size = 8192`.
   - Returns `queue_id` and `doorbell_offset` (e.g. `0xca02400000000000`, advancing by `+8` bytes per queue).
   - Map doorbell page **once** via `mmap(NULL, 0x2000, PROT_READ|PROT_WRITE, MAP_SHARED, kfd_fd, doorbell_offset & ~0x1fffULL)`; queue doorbell pointer is `doorbell_page + (doorbell_offset & 0x1fffULL)`.
3. **Packet Submission & Doorbell Ring:**
   - Reserve `idx = q->write_dispatch_id`, wait if `idx - q->read_dispatch_id >= ring_packets - 1`.
   - Copy bytes `[4..63]` of the 64-byte AQL packet to `ring[(idx & (ring_packets - 1)) * 64]`.
   - Advance `q->write_dispatch_id = idx + 1`.
   - Atomic release 32-bit store of `header | (setup << 16)` to bytes `[0..3]` of the packet slot.
   - Release fence + write 64-bit `*doorbell_ptr = idx` (for batch/graph submission, fill all `N` packets first and write `*doorbell_ptr = last_idx` **once**!).
4. **GFX1103 On-Demand Scratch Memory Setup (Exact Verified Formula):**
   - When a kernel has `private_segment_fixed_size > stream->scratch_priv_per_lane`:
     - Synchronize stream.
     - `wave32_bytes = align_up(private_fixed * 32, 256)`
     - `total_waves = cu_count * max_slots_scratch_cu` (`12 * 32 = 384 = 0x180`)
     - `total_bytes = total_waves * wave32_bytes` (worst-case engine kernel `2,060 B/lane` → `24.2 MiB`, typical decode kernels `0 B` → `0 MiB` allocated until needed!)
     - Allocate `VRAM | WRITABLE | NO_SUBSTITUTE` (`0x90000001`), fallback `GTT`.
     - Program `amd_queue_t`:
       - `scratch_backing_memory_location = scratch_va`
       - `scratch_backing_memory_byte_size = 0`
       - `scratch_wave64_lane_byte_size = wave32_bytes / 64`
       - `compute_tmpring_size = (total_waves & 0xfff) | ((wave32_bytes / 256) << 12)`
       - `scratch_resource_descriptor = { lo32(va), (hi16(va) | (1u << 30)), uint32_t(total_bytes), 0x20814facu }`
5. **Fence Scope Policy (Critical for L2 Cache Residency):**
   - Intra-stream kernel dispatches: **`HSA_FENCE_AGENT` (`1`)** on acquire & release (flushes L0/L1 to GL2 while keeping the 2 MiB GL2 **warm** across all ~500 kernels of a decode token!).
   - Stream/graph entry after any host write (`host_dirty` flag set on `hipMemcpy` H2D / host sync): **`HSA_FENCE_SYSTEM` (`2`)** acquire on the first packet.
   - `hipStreamSynchronize` / `hipEventRecord` / `hipMemcpy` D2H: barrier packet with **`HSA_FENCE_SYSTEM` (`2`)** release (flushes GL2 to DRAM so CPU immediately observes all GPU writes).
6. **Zero-CPU-Spin Blocking Wait:**
   - Spin with `_mm_pause()` for ~200 µs (covers fast decode waits at <1 µs latency), then fall back to `AMDKFD_IOC_WAIT_EVENTS` on an event-backed `amd_signal_t` (`event_mailbox_ptr`, `event_id`) so long prefills or idle waits consume 0% CPU.

---

## 3. Production Design for `libq4_kfd` (Full Engine Semantics)

### 3.1 Built-In AQL Blit Kernels (Replaces SDMA & Enables Async/Graph Memcpy/Memset)

Like ROCm itself on `gfx1103` (verified in live trace), embed a 40-line AOT-compiled `kfd_blit.cu` containing two vectorized `uint4` (16-byte) kernels (`kfd_blit_memcpy`, `kfd_blit_memset`):
- **`hipMemsetAsync(dst, val, n, s)`**: dispatches `kfd_blit_memset` on stream `s` (full async + natively captured inside `hipGraph`!).
- **`hipMemcpyAsync(dst, src, n, kind, s)`**:
  - Maintain a sorted address-range table (interval map of all active KFD allocations).
  - If **both** `src` and `dst` are GPU-mapped (`D2D`, or pinned/mapped `H2D`/`D2H`): dispatch `kfd_blit_memcpy` on `s` (async + graph-capturable, ~71 GB/s, zero Zen 4 L3 pollution!).
  - If `H2D` from unpinned host RAM and `n <= 256 KiB` (e.g., token IDs, PLE rows, decode positions): copy into per-stream 2 MiB coherent staging ring and dispatch `kfd_blit_memcpy` (true async H2D without stalling the GPU!).
  - If `H2D` (`n > 256 KiB`, e.g., weight load / KV snapshot) or `D2H` to unpinned host RAM: sync stream `s` (release-system) + CPU `std::memcpy` (all `VRAM` and `GTT` allocations are CPU-mapped!).
- **`hipMemcpy` / `hipMemset` (synchronous)**: for `D2D`/`Memset` on large buffers (> 64 KiB) run `kfd_blit_*` + sync (avoids polluting Zen 4 L3); for `H2D`/`D2H` sync + `std::memcpy`.

### 3.2 Multi-Stream Fork-Join Graph Capture & Single-Doorbell Replay

`q4_engine.cu` captures fork-join graphs (`s` → `ev_fork` → `s2` → `ev_join` → `s`). Our graph engine handles this cleanly with **zero cross-queue signal resets per replay**:
1. `hipStreamBeginCapture(s, mode)` allocates a `Graph` DAG and attaches `s->capture_graph = G`.
2. `hipEventRecord(ev, st)` (when `st->capture_graph == G`) tags `ev` with `{G, last_node_on(st)}`.
3. `hipStreamWaitEvent(s2, ev, 0)` (when `ev->capture_graph == G`) **propagates capture to `s2`** (`s2->capture_graph = G`, registered in `G->captured_streams`) and links `ev`'s node as a predecessor of the next node on `s2`.
4. `hipLaunchKernel`, `hipMemcpyAsync`, `hipMemsetAsync` on **any** captured stream append nodes (with packed kernarg bytes) to `G`.
5. `hipStreamEndCapture(s, &G)` detaches all streams in `G->captured_streams`.
6. `hipGraphInstantiateWithFlags(&ge, G, 0)`:
   - Topologically sorts `G` into a flat array of pre-baked 64-byte `HsaKernelDispatchPkt`s (note: `hipMemcpyAsync(D2D)` and `hipMemsetAsync` are already kernel nodes via `kfd_blit_*`!).
   - Allocates **one** contiguous coherent `kernarg_slab` for the entire graph and points each pre-baked packet's `kernarg_address` into it.
   - Sets `barrier = 1` on sequential edges and optionally `barrier = 0` on fork-parallel independent branches (allowing `s2` shared-expert kernels to overlap with `s` router/MoE kernels on the **same** AQL queue!).
   - Sets `HSA_FENCE_SYSTEM` acquire on packet 0 and `HSA_FENCE_AGENT` on packets `1..N-1`.
7. `hipGraphLaunch(ge, s)`:
   - Ensures stream scratch ≥ `ge->max_private_fixed`.
   - Copies all `N` pre-baked 64-byte packets into `s->ring` (checking ring space; if `N >= ring_packets`, chunks automatically, though `4096` packets easily fits every graph in `qwen4-engine`).
   - Atomically publishes headers and writes `*s->doorbell = last_idx` **ONCE** (~3–5 µs host overhead, zero dynamic allocations!).

### 3.3 `.hip_fatbin` + `.hsaco` Lazy Loader & Kernel Lookup

- `__hipRegisterFatBinary(wrapper)` stores a lightweight `FatbinModule*` (zero GPU work in static constructors! That keeps `--version`, `--features`, and CPU unit tests completely free of `/dev/kfd` calls even in pure Nix sandboxes!).
- `__hipRegisterFunction(mod, host_fn, ..., device_name, ...)` inserts `host_fn → {mod, device_name}` into a flat open-addressing map (zero per-launch string hashing: after first lookup, caches `KernelInfo*` directly on `host_fn`).
- On first `hipLaunchKernel` or `hipGetSymbolAddress` referencing `mod`:
  - Detects bundle format: `CCOB` v2/v3 (decompresses via `ZSTD_decompress` using already-linked `libzstd`) **or** uncompressed `__CLANG_OFFLOAD_BUNDLE__`.
  - Extracts the `hipv4-amdgcn-amd-amdhsa--gfx1103` ELF64 entry.
  - Allocates one `PT_LOAD` span (`VRAM | EXECUTABLE | PUBLIC`), copies segments, applies `.rela.dyn` (`R_AMDGPU_ABS64/RELATIVE64/REL64`), indexes `.dynsym` (both `*.kd` descriptors and `__device__` globals), and decodes the `NT_AMDGPU_METADATA` (type 32) MsgPack `.note` to build each kernel's compact `ArgDesc[]` + `HiddenArgDesc[]` table (including `hidden_dynamic_lds_size`).

---

## 4. Build-Time & Nix Packaging Simplification

### 4.1 Verified Minimal Build Toolchain

Tested cleanly with `env -u ROCM_PATH -u HIP_PATH -u HIP_CLANG_PATH -u HIP_DEVICE_LIB_PATH`:
- **Option 1 (Recommended — exact same AMDGPU backend as ROCm 7.2.4):** `rocmPackages.llvm.clang` + `rocmPackages.llvm.lld` + `rocmPackages.rocm-device-libs` (3.4 MiB) + a tiny **`hipHeaders`** derivation (`runCommand` copying ONLY `include/hip/` + `share/hip/version` = **2.6 MiB** from `rocmPackages.clr`, with ZERO `.so` files!).
- **Option 2 (Zero `rocmPackages.llvm` / stock upstream LLVM):** `llvmPackages_21.clang-unwrapped` + `llvmPackages_21.lld` + `llvmPackages_21.llvm` (for `llvm-objcopy`) + `rocmPackages.rocm-device-libs` + `hipHeaders`. **Verified end-to-end on this 780M** (`test_poc.cu` compiled with stock Clang 21.1.8 and executed all WMMA/sudot4/scratch/LDS/graph tests!). Note: ROCm Clang 22.0.0 is preferred when available for the latest gfx1103 instruction scheduler and CCOB zstd compression (saving ~13 MiB in the final binary vs uncompressed Clang 21 bundles, or pass `--offload-compress` on Clang 21).

### 4.2 Nix Closure Comparison (`nix/package.nix`)

| Dependency | Current (`nix/package.nix`) | Zero-ROCm (`Q4_GPU_BACKEND=kfd`) |
|---|---|---|
| **Build-time (`nativeBuildInputs`)** | `cmake`, `ninja`, `pkg-config`, `autoPatchelfHook`, `rocmToolkit` (`clr` + `comgr` + `device-libs` + `rocm-cmake` + `rocm-runtime` + `rocminfo` + `clang` + `lld`) | `cmake`, `ninja`, `pkg-config`, `clang` (`rocmPackages.llvm.clang` or stock `llvmPackages.clang-unwrapped`), `lld`, `rocm-device-libs` (3.4 MiB), `hipHeaders` (2.6 MiB, headers only) |
| **Runtime (`buildInputs` / closure)** | `clr` (34M), `rocm-comgr` (54M), `llvm-rocm-lib` (118M), `rocm-runtime` (5.8M), `rocprofiler-register`, `libX11`, `libOpenGL`, `libGLX`, `libdrm*`, `libelf`, `libnuma`, `libxml2`, `glog`, `fmt`, `zstd`, `glibc`, `libstdc++` | **`zstd` (0.9M), `glibc` (2.4M), `libstdc++` / `libgcc_s` (3.6M)** — **ZERO ROCm, ZERO LLVM, ZERO X11/OpenGL!** |
| **`autoPatchelfHook` / `ROCR_VISIBLE_DEVICES`** | Required | Not needed (standard `stdenv` RPATH; `--version` / `--features` never touch `/dev/kfd`!) |

### 4.3 CMake Integration Plan (`engine/CMakeLists.txt`)

- Add `option(Q4_USE_KFD "Use direct /dev/kfd + AQL runtime instead of ROCm libamdhip64" ON)`.
- When `Q4_USE_KFD=ON`:
  - Drop `find_package(hip CONFIG REQUIRED)` and `amd_comgr_DIR` completely!
  - Compile `.cu` files directly using `${CMAKE_HIP_COMPILER}` (`clang++ -x hip --offload-arch=${Q4_HIP_ARCH} --rocm-path=${Q4_HIP_HEADERS_ROOT} --rocm-device-lib-path=${HIP_DEVICE_LIB_PATH}`) — no CMake `hip::host` target!
  - Build `q4_kfd` static library (`src/kfd/kfd_runtime.cpp`, `src/kfd/kfd_elf.cpp`, `src/kfd/kfd_graph.cpp`, `src/kfd/kfd_hip_api.cpp`, `src/kfd/kfd_blit.cu`) linking only `ZSTD_LIBRARY` + `Threads::Threads`.
  - Link `q4_hip_rt` INTERFACE target to `q4_kfd` instead of `hip::host`.

---

## 5. Phased Implementation & Verification Plan

| Phase | Scope | Verification Gate |
|---|---|---|
| **Phase 1: Core `libq4_kfd.a`** | Implement `engine/src/kfd/{kfd_device,kfd_elf,kfd_queue,kfd_graph,kfd_hip_api}.cpp` + `kfd_blit.cu` (45 symbols, GTT 2 MiB allocator, on-demand gfx1103 scratch, AGENT/SYSTEM fence tracking, fork-join graph capture/replay, KFD interrupt event wait). Wire `Q4_USE_KFD` option in `engine/CMakeLists.txt`. | `ldd qwen4-engine` shows **7 libs / zero ROCm**; `ctest` including `q4_mem_pool_test` passes 100%; standalone unit tests pass for scratch, dynamic LDS, fork-join graph, and D2D/H2D/D2H async blit. |
| **Phase 2: Full Engine Parity** | Run `qwen4-engine` with `Compact-v3` weights (`--mtp-q4-selftest`, `--tree-selftest`, `harness_roundtrip_test.py --snap-dir /tmp`, vision encode, multi-slot batching `parallel2`, bare `--mtp`). | Exact greedy token parity vs pre-KFD ROCm baseline (`59f1f00`); zero GPU faults (`dmesg` clean), `untracked_allocs=0 host_untracked_allocs=0`. |
| **Phase 3: Perf & Memory Audit** | Run `bench_qwen4.py` (`plain`, `mtp_spec2`, `parallel2`, `prefill_4k`, `decode_1k`) and compare against pre-KFD ROCm baseline (`59f1f00`). | ≥ 100% decode & prefill tok/s parity (0% perf loss; lower decode graph launch overhead) and ≥ 150 MiB lower process RSS / PSS (see [BENCHMARK.md](BENCHMARK.md)). |
| **Phase 4: Minimal Nix Flake** | Update `nix/package.nix` and `nix/devshell.nix` to use `hipHeaders` + `clang` + `lld` + `rocm-device-libs` in `nativeBuildInputs` only; remove `clr`/`comgr`/`rocm-runtime`/`rocm-cmake` from runtime closure. | `nix build` succeeds in pure sandbox; `nix path-info -r ./result` contains **zero** ROCm/LLVM/X11/OpenGL store paths. |

### Key Risks & Mitigations

1. **Multi-stream fork-join graphs (`I.s` + `I.s2` in `q4_engine.cu`):** Mitigated by propagating capture mode across `hipStreamWaitEvent` and linearizing into one pre-baked AQL packet array (with optional `barrier=0` on independent branches). Keep `STRATA_Q4_ONE_STREAM=1` as an instant diagnostic toggle during bring-up.
2. **Large graphs exceeding ring size:** AQL ring size `4096` packets (`256 KiB`) fits ~6× a full 40-layer Qwen4 decode graph (~600 packets). Still, `hipGraphLaunch` must chunk if `pkts.size() >= ring_packets - 1`.
3. **Scratch growth during live multi-queue use:** Pre-allocate 0 B scratch until a kernel with `private_fixed > 0` runs; when growing, synchronize queue before updating `amd_queue_t` scratch descriptors. (Optionally pre-size `2,060 B/lane` = 24 MiB only when `qsa_select` / `ling32` heavy prefill kernels are first launched.)
4. **Non-coherent vs Coherent MTYPE & L2 flushing:** Track a per-stream `need_sys_acquire` boolean (set on host writes / `hipMemcpy` H2D) so only the first packet after CPU writes uses `HSA_FENCE_SYSTEM` acquire, while all subsequent intra-graph/intra-stream packets use `HSA_FENCE_AGENT` (keeping the 2 MiB GL2 warm).
5. **Process shutdown / GPU lock cleanliness:** Destroy all AQL queues (`AMDKFD_IOC_DESTROY_QUEUE`) and unmap/free KFD handles in `Runtime::~Runtime()` (after syncing queues) so rapid restarts never leak KFD handles or trigger queue eviction stalls.
