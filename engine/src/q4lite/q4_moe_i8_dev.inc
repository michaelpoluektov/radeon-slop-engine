// src/q4lite/q4_moe_i8_dev.inc - HIP (gfx11 / gfx12) Wave32 INT8 WMMA helpers and fallback LDS tile.
// Included by q4_moe.cu inside its anonymous namespace, right after k_tc_dense.
//
// Weights are decoded to exact int8 integers: signed bytes for codes 1, 7, 8; odd integers 2q - (2^b - 1) for codes 2..6
// (group scale carries kHalfScale = 0.5f).  Activations are split per 64-group into NS = 1 or 2 int8 slices (k_split_act_i8):
//   u = x * 127 / amax, q1 = rint(u), q2 = rint((u - q1) * 254);  x ~= sc * (q1 * 254 + q2) (NS=2) or sc * q1 (NS=1).
// |dot| <= 64 * 127 * 128 * 254 < 2^31 for every code, so int32 accumulation cannot overflow.
constexpr int kI8Ld = 80;   // bytes per row of int8 LDS tiles (64 values + 16B pad: bank-conflict-free ds_read_b128 on RDNA3)

// 8 weights of unpack8 -> 8 int8 weights: signed q for codes 1, 7, 8; 2q - (2^b - 1) for unsigned codes 2..6.
template <int C>
__device__ __forceinline__ uint2 i8_decode8(uint32_t w0, uint32_t w1) {
    if constexpr (code_signed(C)) {
        return make_uint2(w0, w1);
    } else {
        constexpr uint32_t M = C == 2 ? 3u : C == 3 ? 7u : C == 4 ? 15u : C == 5 ? 31u : 63u;
        constexpr uint32_t Kc = (0x80u - M) * 0x01010101u;
        return make_uint2(((w0 << 1) + Kc) ^ 0x80808080u, ((w1 << 1) + Kc) ^ 0x80808080u);
    }
}

constexpr int tc8_ns(int mode) { return mode == 1 ? 1 : 2; }   // 1 = one int8 slice, 2 = two slices

template <int NS>
__global__ void __launch_bounds__(256) k_split_act_i8(const float* __restrict__ x, size_t n_groups, int8_t* __restrict__ q1, int8_t* __restrict__ q2, float* __restrict__ sc_out) {
    // 16 lanes x float4 = one 64-group (16 groups per 256-thread block, coalesced 16B loads and 4B stores)
    const size_t gi = static_cast<size_t>(blockIdx.x) * (blockDim.x >> 4) + (threadIdx.x >> 4);
    if (gi >= n_groups) return;
    const int sub = threadIdx.x & 15;
    const float4 v = reinterpret_cast<const float4*>(x + gi * 64)[sub];
    float am = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
    for (int off = 8; off >= 1; off >>= 1) am = fmaxf(am, __shfl_xor_sync(kFull, am, off));
    const float inv = am > 0.0f ? 127.0f / am : 0.0f;
    const float u0 = v.x * inv, u1 = v.y * inv, u2 = v.z * inv, u3 = v.w * inv;
    const float r0 = rintf(u0), r1 = rintf(u1), r2 = rintf(u2), r3 = rintf(u3);
    const uint32_t h = (static_cast<uint32_t>(static_cast<int>(r0)) & 0xFFu) |
                       ((static_cast<uint32_t>(static_cast<int>(r1)) & 0xFFu) << 8) |
                       ((static_cast<uint32_t>(static_cast<int>(r2)) & 0xFFu) << 16) |
                       ((static_cast<uint32_t>(static_cast<int>(r3)) & 0xFFu) << 24);
    reinterpret_cast<uint32_t*>(q1 + gi * 64)[sub] = h;
    if constexpr (NS >= 2) {
        const float d0 = rintf((u0 - r0) * 254.0f), d1 = rintf((u1 - r1) * 254.0f);
        const float d2 = rintf((u2 - r2) * 254.0f), d3 = rintf((u3 - r3) * 254.0f);
        const uint32_t l = (static_cast<uint32_t>(static_cast<int>(d0)) & 0xFFu) |
                           ((static_cast<uint32_t>(static_cast<int>(d1)) & 0xFFu) << 8) |
                           ((static_cast<uint32_t>(static_cast<int>(d2)) & 0xFFu) << 16) |
                           ((static_cast<uint32_t>(static_cast<int>(d3)) & 0xFFu) << 24);
        reinterpret_cast<uint32_t*>(q2 + gi * 64)[sub] = l;
    }
    if (sub == 0) sc_out[gi] = NS >= 2 ? am / (127.0f * 254.0f) : am / 127.0f;
}

#if defined(__GFX12__)
typedef int iu8frag_t __attribute__((ext_vector_type(2)));   // gfx12: 8 int8 per lane
#else
typedef int iu8frag_t __attribute__((ext_vector_type(4)));   // gfx11: 16 int8 per lane (row l % 16, all 16 k; lanes 16..31 repeat 0..15)
#endif
typedef int iacc_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ iu8frag_t iu8_load(const uint8_t* row_k0, int lane) {
    iu8frag_t f;
#if defined(__GFX12__)
    const uint2 v = *reinterpret_cast<const uint2*>(row_k0 + (lane >> 4) * 8);
    __builtin_memcpy(&f, &v, 8);
#else
    (void) lane;
    const uint4 v = *reinterpret_cast<const uint4*>(row_k0);
    __builtin_memcpy(&f, &v, 16);
#endif
    return f;
}

__device__ __forceinline__ iacc_t wmma_iu8(const iu8frag_t& a, const iu8frag_t& b, const iacc_t& c) {
#if defined(__GFX12__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32_gfx12(true, a, true, b, c, false);
#elif defined(__GFX11__)
    return __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a, true, b, c, false);
#else
    (void) a; (void) b;
    return c;
#endif
}
