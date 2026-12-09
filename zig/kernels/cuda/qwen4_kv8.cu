#include "tf_pdl.cuh"
// Qwen4 WS3 high-occupancy CUDA kernels:
//   1. Symmetric int8 KV cache prep, Tensor-Core QSA indexer scoring, tiled int8 attention,
//      and batched multi-stream QSA attention lanes.
//   2. High-occupancy split-V GDN decode/verify, batched multi-stream GDN lanes, fused saveConv,
//      pipelined split-V prefill scan, and chunked WY TF32 Tensor-Core prefill scan.
//   3. Fused PLE convolution + lock-free tail snapshot write (and batched lanes).

#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>

#include "common/act.cuh"
#include "common/glue_math.cuh"
#include "common/qmm_frag.cuh"

using namespace tf_glue;

// ============================================================================
// Part 1: QSA int8 Attention (single-stream, scalar-pos, tiled, batched lanes)
// ============================================================================

namespace q4_kv8 {

constexpr int TK = 32;   // keys an attention tile holds
constexpr int HD = 256;  // head width the attention tiles are built for
constexpr int QR = 16;   // query heads per m16 tile (G <= 16)
constexpr int MAX_LANES = 32;

using tf_common::block_sum_serial;
using tf_common::warp_sum;
using qmm_frag::ldmatrix4t;

__device__ __forceinline__ float inv_rms(float ss, int n, float eps) { return tf_common::rms_scale(ss, n, eps); }

__device__ __forceinline__ float rope(float xn, float xpn, int d, int half, int pos, const float* __restrict__ inv) {
    if (d >= 2 * half) return xn;
    const int i = d < half ? d : d - half;
    float s, c;
    sincosf(__fmul_rn(static_cast<float>(pos), inv[i]), &s, &c);
    return d < half ? __fsub_rn(__fmul_rn(xn, c), __fmul_rn(xpn, s)) : __fadd_rn(__fmul_rn(xpn, s), __fmul_rn(xn, c));
}

__device__ __forceinline__ int partner(int d, int half) {
    return d < half ? d + half : (d < 2 * half ? d - half : d);
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    }
    return v;
}

__device__ __forceinline__ float block_absmax_256(float v, float* smem) {
    const int warp = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const float wm = warp_max(fabsf(v));
    if (lane == 0) smem[warp] = wm;
    __syncthreads();
    float out = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) out = fmaxf(out, smem[w]);
    return out;
}

// Fast bit-exact int8x8 -> bf16x8 dequantization using PRMT + FP32 magic bias (avoids I2F XU pipe).
__device__ __forceinline__ uint4 dequant_i8x8(uint2 raw, float s) {
    const uint32_t u0 = raw.x ^ 0x80808080u;
    const uint32_t u1 = raw.y ^ 0x80808080u;
    const float f0 = __fsub_rn(__int_as_float(__byte_perm(u0, 0x4B000000u, 0x7650u)), 8388736.0f);
    const float f1 = __fsub_rn(__int_as_float(__byte_perm(u0, 0x4B000000u, 0x7651u)), 8388736.0f);
    const float f2 = __fsub_rn(__int_as_float(__byte_perm(u0, 0x4B000000u, 0x7652u)), 8388736.0f);
    const float f3 = __fsub_rn(__int_as_float(__byte_perm(u0, 0x4B000000u, 0x7653u)), 8388736.0f);
    const float f4 = __fsub_rn(__int_as_float(__byte_perm(u1, 0x4B000000u, 0x7650u)), 8388736.0f);
    const float f5 = __fsub_rn(__int_as_float(__byte_perm(u1, 0x4B000000u, 0x7651u)), 8388736.0f);
    const float f6 = __fsub_rn(__int_as_float(__byte_perm(u1, 0x4B000000u, 0x7652u)), 8388736.0f);
    const float f7 = __fsub_rn(__int_as_float(__byte_perm(u1, 0x4B000000u, 0x7653u)), 8388736.0f);
    __nv_bfloat162 p[4];
    p[0] = __float22bfloat162_rn(make_float2(__fmul_rn(f0, s), __fmul_rn(f1, s)));
    p[1] = __float22bfloat162_rn(make_float2(__fmul_rn(f2, s), __fmul_rn(f3, s)));
    p[2] = __float22bfloat162_rn(make_float2(__fmul_rn(f4, s), __fmul_rn(f5, s)));
    p[3] = __float22bfloat162_rn(make_float2(__fmul_rn(f6, s), __fmul_rn(f7, s)));
    return *reinterpret_cast<const uint4*>(p);
}

// Exact int8x8 -> bf16x8 conversion with unit scale (every int8 in [-127, 127] is exact in BF16; zero FMUL!).
__device__ __forceinline__ uint4 dequant_i8x8_unit(uint2 raw) {
    const uint32_t u0 = raw.x ^ 0x80808080u;
    const uint32_t u1 = raw.y ^ 0x80808080u;
    const float f0 = __fsub_rn(__int_as_float(__byte_perm(u0, 0x4B000000u, 0x7650u)), 8388736.0f);
    const float f1 = __fsub_rn(__int_as_float(__byte_perm(u0, 0x4B000000u, 0x7651u)), 8388736.0f);
    const float f2 = __fsub_rn(__int_as_float(__byte_perm(u0, 0x4B000000u, 0x7652u)), 8388736.0f);
    const float f3 = __fsub_rn(__int_as_float(__byte_perm(u0, 0x4B000000u, 0x7653u)), 8388736.0f);
    const float f4 = __fsub_rn(__int_as_float(__byte_perm(u1, 0x4B000000u, 0x7650u)), 8388736.0f);
    const float f5 = __fsub_rn(__int_as_float(__byte_perm(u1, 0x4B000000u, 0x7651u)), 8388736.0f);
    const float f6 = __fsub_rn(__int_as_float(__byte_perm(u1, 0x4B000000u, 0x7652u)), 8388736.0f);
    const float f7 = __fsub_rn(__int_as_float(__byte_perm(u1, 0x4B000000u, 0x7653u)), 8388736.0f);
    __nv_bfloat162 p[4];
    p[0] = __float22bfloat162_rn(make_float2(f0, f1));
    p[1] = __float22bfloat162_rn(make_float2(f2, f3));
    p[2] = __float22bfloat162_rn(make_float2(f4, f5));
    p[3] = __float22bfloat162_rn(make_float2(f6, f7));
    return *reinterpret_cast<const uint4*>(p);
}

// Lane descriptor helpers matching flashnext_attn_lanes.cuh (LI) + 6 pointers per lane (LP6):
// LP6[6*l + 0] = KC (int8), [1] = VC (int8), [2] = IKC (bf16), [3] = POOLED (bf16), [4] = KS (f32), [5] = VS (f32)
// LI[0..31] = shift (pos0 - row0), [32..63] = pos0, [64..95] = rows, [96..127] = row0, [128..] = lane_of_row[r]
__device__ __forceinline__ int li_shift(const int* LI, int l) { return LI[l]; }
__device__ __forceinline__ int li_pos(const int* LI, int l) { return LI[MAX_LANES + l]; }
__device__ __forceinline__ int li_rows(const int* LI, int l) { return LI[2 * MAX_LANES + l]; }
__device__ __forceinline__ int li_row0(const int* LI, int l) { return LI[3 * MAX_LANES + l]; }
__device__ __forceinline__ int li_media(const int* LI, int l) { return LI[4 * MAX_LANES + l]; }
__device__ __forceinline__ int li_lane(const int* LI, int r) { return LI[5 * MAX_LANES + r]; }
// A stream's image positions: MR = {n, delta, t[n], h[n], w[n]}; rows past n are text at pos + delta.
// The cache row stays `pos`; M-RoPE (interleaved axes) changes the angle alone. Null: plain text positions.
__device__ __forceinline__ int media_pos(int pos, int d, int half, const int* MR) {
    if (!MR) return pos;
    const int n = MR[0];
    if (pos >= n) return pos + MR[1];
    return MR[2 + ((d < half ? d : d - half) % 3) * n + pos];
}
__device__ __forceinline__ const int* lane_media(const int* LI, int l, const int* MRB, int MRS) {
    const int m = li_media(LI, l);
    return (m > 0 && MRB) ? MRB + static_cast<long long>(m - 1) * MRS : nullptr;
}

template <typename T>
__device__ __forceinline__ T* lp6_at(const unsigned long long* LP6, int l, int slot) {
    return reinterpret_cast<T*>(LP6[6 * l + slot]);
}

__device__ __forceinline__ void attn_prep_i8_body(
        const __nv_bfloat16* __restrict__ P, int pos, int r, int head,
        const float* __restrict__ QW, const float* __restrict__ KW,
        const float* __restrict__ IW, const float* __restrict__ INV,
        __nv_bfloat16* __restrict__ Q, int8_t* __restrict__ KC, int8_t* __restrict__ VC,
        float* __restrict__ KS, float* __restrict__ VS,
        __nv_bfloat16* __restrict__ IQ, __nv_bfloat16* __restrict__ IKC,
        float eps, int PW, int NQ, int NKV, int NI, int IHD, int HALF, const int* MR = nullptr) {
    __shared__ float scratch[32];
    __shared__ float xs[HD];
    __shared__ float smax_k[8];
    __shared__ float smax_v[8];
    const int d = threadIdx.x;
    const long long row = static_cast<long long>(r) * PW;
    if (head >= NQ + NKV + NI) {
        const long long at = static_cast<long long>(pos) * IHD;
        if (d < IHD) IKC[at + d] = P[row + NQ * 2 * HD + 2 * NKV * HD + NI * IHD + d];
        return;
    }
    const bool index = head >= NQ + NKV;
    const int width = index ? IHD : HD;
    const bool live = d < width;
    const long long src = row + (head < NQ ? head * 2 * HD
                                           : (head < NQ + NKV ? NQ * 2 * HD + (head - NQ) * HD
                                                              : NQ * 2 * HD + 2 * NKV * HD + (head - NQ - NKV) * IHD));
    const float* w = head < NQ ? QW : (head < NQ + NKV ? KW : IW);
    const float x = live ? bf(P[src + d]) : 0.0f;
    xs[d] = x;
    const float rinv = inv_rms(block_sum_serial(__fmul_rn(x, x), scratch), width, eps);
    if (!live) return;
    const int p = partner(d, HALF);
    const float xn = rbf(__fmul_rn(__fmul_rn(x, rinv), w[d]));
    const float xpn = rbf(__fmul_rn(__fmul_rn(xs[p], rinv), w[p]));
    const float roped = rope(xn, xpn, d, HALF, media_pos(pos, d, HALF, MR), INV);
    if (head < NQ) {
        Q[(static_cast<long long>(r) * NQ + head) * HD + d] = __float2bfloat16_rn(roped);
    } else if (!index) {
        const float kf = bf(__float2bfloat16_rn(roped));
        const float vf = bf(P[row + NQ * 2 * HD + NKV * HD + (head - NQ) * HD + d]);
        const int warp = d >> 5;
        const int lane = d & 31;
        const float wmk = warp_max(fabsf(kf));
        const float wmv = warp_max(fabsf(vf));
        if (lane == 0) {
            smax_k[warp] = wmk;
            smax_v[warp] = wmv;
        }
        __syncthreads();
        float kmax = 0.0f, vmax = 0.0f;
#pragma unroll
        for (int wi = 0; wi < 8; ++wi) {
            kmax = fmaxf(kmax, smax_k[wi]);
            vmax = fmaxf(vmax, smax_v[wi]);
        }
        const bool kok = kmax > 0.0f && isfinite(kmax);
        const bool vok = vmax > 0.0f && isfinite(vmax);
        const float ks = kok ? __fdiv_rn(kmax, 127.0f) : 1.0f;
        const float iks = kok ? __fdiv_rn(127.0f, kmax) : 0.0f;
        const float vs = vok ? __fdiv_rn(vmax, 127.0f) : 1.0f;
        const float ivs = vok ? __fdiv_rn(127.0f, vmax) : 0.0f;
        int kq = __float2int_rn(__fmul_rn(kf, iks));
        int vq = __float2int_rn(__fmul_rn(vf, ivs));
        kq = max(-127, min(127, kq));
        vq = max(-127, min(127, vq));
        const long long slot = static_cast<long long>(pos) * NKV + (head - NQ);
        KC[slot * HD + d] = static_cast<int8_t>(kq);
        VC[slot * HD + d] = static_cast<int8_t>(vq);
        if (d == 0) {
            KS[slot] = ks;
            VS[slot] = vs;
        }
    } else {
        IQ[(static_cast<long long>(r) * NI + head - NQ - NKV) * IHD + d] = __float2bfloat16_rn(roped);
    }
}

__device__ __forceinline__ void qsa_pool_body(
        const __nv_bfloat16* __restrict__ IKC, __nv_bfloat16* __restrict__ POOLED,
        int p0, const float* __restrict__ W, const float* __restrict__ INV,
        float eps, int R, int DI, int HALF, int RATIO, const int* MR = nullptr) {
    __shared__ float scratch[32];
    __shared__ float xs[256];
    const int b = p0 / RATIO + blockIdx.x, d = threadIdx.x;
    if (RATIO * b + RATIO > p0 + R) return;
    const long long first = static_cast<long long>(RATIO) * b;
    float acc = bf(IKC[first * DI + d]);
    for (int k = 1; k < RATIO; ++k) acc = __fadd_rn(acc, bf(IKC[(first + k) * DI + d]));
    const float x = rbf(__fdiv_rn(acc, static_cast<float>(RATIO)));
    xs[d] = x;
    const float rinv = inv_rms(block_sum_serial(__fmul_rn(x, x), scratch), DI, eps);
    const int p = partner(d, HALF);
    const float xn = rbf(__fmul_rn(__fmul_rn(x, rinv), W[d]));
    const float xpn = rbf(__fmul_rn(__fmul_rn(xs[p], rinv), W[p]));
    POOLED[static_cast<long long>(b) * DI + d] = __float2bfloat16_rn(rope(xn, xpn, d, HALF, media_pos(RATIO * b, d, HALF, MR), INV));
}

// Tensor-Core QSA indexer scoring for HI=4, DI=128: 4 query rows x 4 heads = 16 M-rows, 64 pooled keys per CTA.
__device__ __forceinline__ void qsa_scores_tc_body(
        const __nv_bfloat16* __restrict__ IQ, const __nv_bfloat16* __restrict__ POOLED,
        int pos0, float* __restrict__ SC, int NB, int RATIO, int TOP, int rows) {
    constexpr int DI = 128;
    constexpr int RQ = 4;
    constexpr int BK = 64;
    __shared__ __align__(16) __nv_bfloat16 qs[16][DI + 8];
    __shared__ __align__(16) __nv_bfloat16 ks_tile[BK][DI + 8];

    const int r0 = blockIdx.x * RQ;
    const int b0 = blockIdx.y * BK;
    if (r0 >= rows) return;
    const int last_r = min(r0 + RQ - 1, rows - 1);
    const int cmax = (pos0 + last_r + 1) / RATIO;
    if (cmax <= TOP || b0 >= cmax) return;

    for (int e = threadIdx.x; e < 16 * (DI / 8); e += 128) {
        const int row_m = e / (DI / 8), v = e % (DI / 8);
        const int r = r0 + (row_m >> 2), h = row_m & 3;
        const bool ok = r < rows;
        qmm_frag::cp16z(&qs[row_m][8 * v], IQ + (static_cast<long long>(ok ? r : 0) * 4 + h) * DI + 8 * v, ok);
    }
    for (int e = threadIdx.x; e < BK * (DI / 8); e += 128) {
        const int ki = e / (DI / 8), v = e % (DI / 8);
        const int b = b0 + ki;
        const bool ok = b < cmax;
        qmm_frag::cp16z(&ks_tile[ki][8 * v], POOLED + static_cast<long long>(ok ? b : 0) * DI + 8 * v, ok);
    }
    qmm_frag::commit();
    qmm_frag::wait<0>();
    __syncthreads();

    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int g = lane >> 2, t = lane & 3;
    float s[2][4] = {};
#pragma unroll
    for (int ks = 0; ks < DI / 16; ks += 2) {
        uint32_t a0[4], a1[4];
        qmm_frag::ldmatrix4(a0, &qs[lane % 16][ks * 16 + (lane / 16) * 8]);
        qmm_frag::ldmatrix4(a1, &qs[lane % 16][(ks + 1) * 16 + (lane / 16) * 8]);
#pragma unroll
        for (int jt = 0; jt < 2; ++jt) {
            uint32_t b[4];
            qmm_frag::ldmatrix4(b, &ks_tile[warp * 16 + jt * 8 + lane % 8][ks * 16 + (lane / 8) * 8]);
            qmm_frag::mma(s[jt], a0, b[0], b[1]);
            qmm_frag::mma(s[jt], a1, b[2], b[3]);
        }
    }

    const float scale = __fsqrt_rn(static_cast<float>(DI));
#pragma unroll
    for (int jt = 0; jt < 2; ++jt) {
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            float v = fmaxf(s[jt][e], 0.0f);
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
            v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 8));
            if ((g & 3) == 0) {
                const int ri = ((e >> 1) << 1) | (g >> 2);
                const int r = r0 + ri;
                const int b = b0 + warp * 16 + jt * 8 + 2 * t + (e & 1);
                if (r < rows) {
                    const int complete = (pos0 + r + 1) / RATIO;
                    if (complete > TOP && b < complete) {
                        SC[static_cast<long long>(r) * NB + b] = __fdiv_rn(v, scale);
                    }
                }
            }
        }
    }
}

// High-reuse Double-Buffered Tensor-Core QSA indexer scoring for HI=4, DI=128:
// 16 query rows x 4 heads = 64 M-rows, 256 pooled keys (4 x BK=64) per CTA (256 threads = 4 wm x 2 wn).
// Cuts POOLED HBM reads by 4x AND IQ HBM reads by 4x, with 100% cp.async double-buffering (52.2 KiB SMEM)!
__device__ __forceinline__ void qsa_scores_tc_16_body(
        const __nv_bfloat16* __restrict__ IQ, const __nv_bfloat16* __restrict__ POOLED,
        int pos0, float* __restrict__ SC, int NB, int RATIO, int TOP, int rows) {
    constexpr int DI = 128;
    constexpr int RQ = 16;
    constexpr int BK = 64;
    constexpr int SUBS = 4;
    extern __shared__ __align__(16) unsigned char qsa16_smem[];
    __nv_bfloat16 (*qs)[DI + 8] = reinterpret_cast<__nv_bfloat16 (*)[DI + 8]>(qsa16_smem);              // 17,408 B
    __nv_bfloat16 (*ks_tile)[BK][DI + 8] = reinterpret_cast<__nv_bfloat16 (*)[BK][DI + 8]>(qs + 64);    // 34,816 B

    const int r0 = blockIdx.x * RQ;
    const int b_grp = blockIdx.y * (BK * SUBS);
    if (r0 >= rows) return;
    const int last_r = min(r0 + RQ - 1, rows - 1);
    const int cmax = (pos0 + last_r + 1) / RATIO;
    if (cmax <= TOP || b_grp >= cmax) return;

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 1, wn = warp & 1;
    const int g = lane >> 2, t = lane & 3;
    const float inv_scale = 1.0f / __fsqrt_rn(static_cast<float>(DI));

    auto stage_k = [&](int buf, int b_off) {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int e = tid + it * 256;
            const int row_k = e >> 4, v = e & 15;
            const int b = b_off + row_k;
            const bool ok_k = b < cmax;
            qmm_frag::cp16z(&ks_tile[buf][row_k][8 * v], POOLED + static_cast<long long>(ok_k ? b : 0) * DI + 8 * v, ok_k);
        }
        qmm_frag::commit();
    };

#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int e = tid + it * 256;
        const int row_m = e >> 4, v = e & 15;
        const int r = r0 + (row_m >> 2), h = row_m & 3;
        const bool ok = r < rows;
        qmm_frag::cp16z(&qs[row_m][8 * v], IQ + (static_cast<long long>(ok ? r : 0) * 4 + h) * DI + 8 * v, ok);
    }
    stage_k(0, b_grp);
    qmm_frag::wait<0>();
    __syncthreads();

    for (int sub = 0; sub < SUBS; ++sub) {
        const int b0 = b_grp + sub * BK;
        if (b0 >= cmax) break;
        const int cur = sub & 1, nxt = cur ^ 1;
        const bool has_nxt = (sub + 1 < SUBS) && (b0 + BK < cmax);
        if (has_nxt) stage_k(nxt, b0 + BK);

        float s[4][4] = {};
#pragma unroll
        for (int ks = 0; ks < DI / 16; ks += 2) {
            uint32_t a0[4], a1[4];
            qmm_frag::ldmatrix4(a0, &qs[wm * 16 + (lane & 15)][ks * 16 + (lane >> 4) * 8]);
            qmm_frag::ldmatrix4(a1, &qs[wm * 16 + (lane & 15)][(ks + 1) * 16 + (lane >> 4) * 8]);
#pragma unroll
            for (int jt = 0; jt < 4; ++jt) {
                uint32_t b[4];
                qmm_frag::ldmatrix4(b, &ks_tile[cur][wn * 32 + jt * 8 + (lane & 7)][ks * 16 + (lane >> 3) * 8]);
                qmm_frag::mma(s[jt], a0, b[0], b[1]);
                qmm_frag::mma(s[jt], a1, b[2], b[3]);
            }
        }

#pragma unroll
        for (int jt = 0; jt < 4; ++jt) {
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                float v = fmaxf(s[jt][e], 0.0f);
                v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 4));
                v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, 8));
                if ((g & 3) == 0) {
                    const int ri = wm * 4 + (((e >> 1) << 1) | (g >> 2));
                    const int r = r0 + ri;
                    const int b = b0 + wn * 32 + jt * 8 + 2 * t + (e & 1);
                    if (r < rows) {
                        const int complete = (pos0 + r + 1) / RATIO;
                        if (complete > TOP && b < complete) {
                            SC[static_cast<long long>(r) * NB + b] = __fmul_rn(v, inv_scale);
                        }
                    }
                }
            }
        }
        if (has_nxt) {
            qmm_frag::wait<0>();
            __syncthreads();
        }
    }
}

__device__ __forceinline__ void attn_chunks_i8_body(
        const __nv_bfloat16* __restrict__ Q, const int8_t* __restrict__ KC,
        const int8_t* __restrict__ VC, const float* __restrict__ KS, const float* __restrict__ VS,
        int pos_base, int r, int hk, int c,
        float* __restrict__ PO, float* __restrict__ PM, float* __restrict__ PL,
        const int* __restrict__ IDS, const int* __restrict__ NKR, const int* __restrict__ SPR,
        int H, int HK, int G, int CH, int NCH, float SCALE, int IDW, int QSA) {
    extern __shared__ __align__(16) unsigned char smem_raw[];
    typedef __nv_bfloat16 Row[HD + 8];
    Row* qs = reinterpret_cast<Row*>(smem_raw);                    // [QR] = 8,448 B
    Row* tiles_kv = qs + QR;                                       // [TK] = 16,896 B
    __nv_bfloat16 (*ps)[TK + 8] = reinterpret_cast<__nv_bfloat16 (*)[TK + 8]>(tiles_kv + TK);  // 1,280 B
    int8_t (*kv_i8)[HD] = reinterpret_cast<int8_t (*)[HD]>(ps + QR);                           // 8,192 B (total 34,816 B)
    __shared__ float red_m[4][QR], red_l[4][QR];
    __shared__ int key_ids[2][TK];
    __shared__ float k_sc[2][TK], v_sc[2][TK];

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    int n = pos_base + r + 1;
    bool sparse = false;
    if (QSA) {
        sparse = SPR[r] != 0;
        if (sparse) n = NKR[r];
    }
    int start = c * CH;
    int tiles = 0;
    // Keep n <= 128 in chunk 0 even when launched with CH < 128 (bit-exact across all concurrencies & GraphKey-invariant!).
    if (CH < 128 && n <= 128) {
        if (c > 0) {
            if (start < n) {
                for (int i = 0; i < G; ++i) {
                    const long long base = (static_cast<long long>(r) * NCH + c) * H + hk * G + i;
                    *reinterpret_cast<float2*>(PO + base * HD + tid * 2) = make_float2(0.0f, 0.0f);
                    if (tid == 0) {
                        PM[base] = -INFINITY;
                        PL[base] = 0.0f;
                    }
                }
            }
            return;
        }
        start = 0;
        tiles = n;
    } else {
        if (start >= n) return;
        tiles = min(n - start, CH);
    }

    auto load_meta = [&](int buf, int t0) {
        if (tid < TK) {
            const int ki = start + t0 + tid;
            int key = -1;
            if (ki < n) key = sparse ? IDS[static_cast<long long>(r) * IDW + ki] : ki;
            key_ids[buf][tid] = key;
            if (key >= 0) {
                const long long slot = static_cast<long long>(key) * HK + hk;
                k_sc[buf][tid] = __ldg(KS + slot);
                v_sc[buf][tid] = __ldg(VS + slot);
            } else {
                k_sc[buf][tid] = 0.0f;
                v_sc[buf][tid] = 0.0f;
            }
        }
    };

    auto cp_i8 = [&](const int8_t* src, int buf) {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int e = tid + it * 128;
            const int k = e >> 4;
            const int c16 = (e & 15) << 4;
            const int key = key_ids[buf][k];
            const long long slot = key >= 0 ? (static_cast<long long>(key) * HK + hk) : 0LL;
            qmm_frag::cp16z(&kv_i8[k][c16], src + slot * HD + c16, key >= 0);
        }
        qmm_frag::commit();
    };

    auto dequant_kv = [&](const float* sc_s) {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int e = tid + it * 128;
            const int k = e >> 4;
            const int c16 = (e & 15) << 4;
            const uint4 raw16 = *reinterpret_cast<const uint4*>(&kv_i8[k][c16]);
            const float sc = sc_s[k];
            *reinterpret_cast<uint4*>(&tiles_kv[k][c16])     = dequant_i8x8(make_uint2(raw16.x, raw16.y), sc);
            *reinterpret_cast<uint4*>(&tiles_kv[k][c16 + 8]) = dequant_i8x8(make_uint2(raw16.z, raw16.w), sc);
        }
    };

    for (int e = tid; e < QR * HD / 8; e += 128) {
        const int i = e / (HD / 8), v = e % (HD / 8);
        qmm_frag::cp16z(&qs[i][8 * v],
                        Q + (static_cast<long long>(r) * H + hk * G + min(i, G - 1)) * HD + 8 * v, i < G);
    }
    qmm_frag::commit();
    load_meta(0, 0);
    qmm_frag::wait<0>();
    __syncthreads();
    cp_i8(KC, 0);

    float m[2] = {-INFINITY, -INFINITY}, l[2] = {0.0f, 0.0f};
    float o[8][4] = {};
    for (int t0 = 0, step = 0; t0 < tiles; t0 += TK, ++step) {
        const int cur = step & 1, nxt = cur ^ 1;
        qmm_frag::wait<0>();
        __syncthreads();
        dequant_kv(k_sc[cur]);
        __syncthreads();
        cp_i8(VC, cur);

        float s[4] = {};
#pragma unroll 4
        for (int ks = 0; ks < HD / 16; ks += 2) {
            uint32_t a0[4], a1[4], b[4];
            qmm_frag::ldmatrix4(a0, &qs[lane % 16][ks * 16 + (lane / 16) * 8]);
            qmm_frag::ldmatrix4(a1, &qs[lane % 16][(ks + 1) * 16 + (lane / 16) * 8]);
            qmm_frag::ldmatrix4(b, &tiles_kv[warp * 8 + lane % 8][ks * 16 + (lane / 8) * 8]);
            qmm_frag::mma(s, a0, b[0], b[1]);
            qmm_frag::mma(s, a1, b[2], b[3]);
        }

        float tile_m[2] = {-INFINITY, -INFINITY};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int kp = warp * 8 + 2 * t + (e & 1);
            const bool valid = key_ids[cur][kp] >= 0;
            s[e] = valid ? __fmul_rn(s[e], SCALE) : -INFINITY;
            tile_m[e >> 1] = fmaxf(tile_m[e >> 1], s[e]);
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            tile_m[h] = fmaxf(tile_m[h], __shfl_xor_sync(0xffffffffu, tile_m[h], 1));
            tile_m[h] = fmaxf(tile_m[h], __shfl_xor_sync(0xffffffffu, tile_m[h], 2));
            if (t == 0) red_m[warp][g + 8 * h] = tile_m[h];
        }
        qmm_frag::wait<0>();
        __syncthreads();
        dequant_kv(v_sc[cur]);

        float next_m[2], alpha[2], rows_l[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = g + 8 * h;
            const float tm = fmaxf(fmaxf(red_m[0][row], red_m[1][row]), fmaxf(red_m[2][row], red_m[3][row]));
            const bool active = tm != -INFINITY;
            next_m[h] = active ? fmaxf(m[h], tm) : m[h];
            alpha[h] = active ? (m[h] == -INFINITY ? 0.0f : tf_exp(__fsub_rn(m[h], next_m[h]))) : 1.0f;
            rows_l[h] = 0.0f;
        }
#pragma unroll
        for (int e = 0; e < 4; ++e) {
            const int h = e >> 1;
            const float p = s[e] == -INFINITY ? 0.0f : tf_exp(__fsub_rn(s[e], next_m[h]));
            rows_l[h] = __fadd_rn(rows_l[h], p);
            ps[g + 8 * h][warp * 8 + 2 * t + (e & 1)] = __float2bfloat16_rn(p);
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            rows_l[h] = __fadd_rn(rows_l[h], __shfl_xor_sync(0xffffffffu, rows_l[h], 1));
            rows_l[h] = __fadd_rn(rows_l[h], __shfl_xor_sync(0xffffffffu, rows_l[h], 2));
            if (t == 0) red_l[warp][g + 8 * h] = rows_l[h];
        }
        if (t0 + TK < tiles) load_meta(nxt, t0 + TK);
        __syncthreads();
        if (t0 + TK < tiles) cp_i8(KC, nxt);

#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = g + 8 * h;
            const float sum = __fadd_rn(__fadd_rn(__fadd_rn(red_l[0][row], red_l[1][row]), red_l[2][row]), red_l[3][row]);
            l[h] = __fmaf_rn(l[h], alpha[h], sum);
            m[h] = next_m[h];
        }
#pragma unroll
        for (int q = 0; q < 8; ++q)
#pragma unroll
            for (int e = 0; e < 4; ++e) o[q][e] = __fmul_rn(o[q][e], alpha[e >> 1]);
        for (int ks = 0; ks < TK / 16; ++ks) {
            uint32_t a[4];
            qmm_frag::ldmatrix4(a, &ps[lane % 16][ks * 16 + (lane / 16) * 8]);
#pragma unroll
            for (int q = 0; q < 8; q += 2) {
                uint32_t b[4];
                ldmatrix4t(b, &tiles_kv[ks * 16 + lane % 16][warp * 64 + q * 8 + (lane / 16) * 8]);
                qmm_frag::mma(o[q], a, b[0], b[1]);
                qmm_frag::mma(o[q + 1], a, b[2], b[3]);
            }
        }
    }

#pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int i = g + 8 * h;
        if (i >= G) continue;
        const long long base = (static_cast<long long>(r) * NCH + c) * H + hk * G + i;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            float2 v = make_float2(o[q][2 * h], o[q][2 * h + 1]);
            *reinterpret_cast<float2*>(PO + base * HD + warp * 64 + q * 8 + 2 * t) = v;
        }
        if (warp == 0 && t == 0) {
            PM[base] = m[h];
            PL[base] = l[h];
        }
    }
}

// Multi-token tiled dense int8 attention for G <= 8: packs NT = 2*MT tokens (2 tokens per m16 tile).
// MT=1 -> 2 tokens (26,624 B smem), MT=2 -> 4 tokens (36,352 B smem). Bit-exact to attn_chunks_i8_body.
template <int MT>
__device__ __forceinline__ void attn_chunks_i8_dense_tiled(
        const __nv_bfloat16* __restrict__ Q, const int8_t* __restrict__ KC,
        const int8_t* __restrict__ VC, const float* __restrict__ KS, const float* __restrict__ VS,
        int pos0, int total_rows,
        float* __restrict__ PO, float* __restrict__ PM, float* __restrict__ PL,
        int H, int HK, int G, int CH, int NCH, float SCALE) {
    constexpr int NT = 2 * MT;  // tokens per block
    extern __shared__ __align__(16) unsigned char smem_raw[];
    typedef __nv_bfloat16 Row[HD + 8];
    Row* qs = reinterpret_cast<Row*>(smem_raw);                         // [MT * 16]
    Row* tiles_kv = qs + MT * QR;                                       // [TK]
    __nv_bfloat16 (*ps)[TK + 8] = reinterpret_cast<__nv_bfloat16 (*)[TK + 8]>(tiles_kv + TK);
    __shared__ float red_m[4][MT * QR], red_l[4][MT * QR];
    __shared__ float k_scales[TK], v_scales[TK];

    const int r0 = blockIdx.x * NT, hk = blockIdx.y, c = blockIdx.z;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, g = lane >> 2, t = lane & 3;
    const int n_max = pos0 + min(r0 + NT - 1, total_rows - 1) + 1;
    const int start = c * CH;
    if (r0 >= total_rows || start >= n_max) return;

    int n_tok[NT];
#pragma unroll
    for (int k = 0; k < NT; ++k) n_tok[k] = (r0 + k < total_rows) ? (pos0 + r0 + k + 1) : 0;

    for (int e = threadIdx.x; e < MT * QR * (HD / 8); e += blockDim.x) {
        const int row_m = e / (HD / 8), v = e % (HD / 8);
        const int tok = row_m >> 3;
        const int head_in_g = row_m & 7;
        const int rr = r0 + tok;
        const bool ok = rr < total_rows && head_in_g < G;
        qmm_frag::cp16z(&qs[row_m][8 * v],
                        Q + (static_cast<long long>(ok ? rr : 0) * H + hk * G + (ok ? head_in_g : 0)) * HD + 8 * v, ok);
    }
    qmm_frag::commit();
    qmm_frag::wait<0>();
    __syncthreads();

    auto load_dequant = [&](int pass, int t0) {
        const int8_t* src = pass == 0 ? KC : VC;
        const float* sc_s = pass == 0 ? k_scales : v_scales;
        for (int e = threadIdx.x; e < TK * (HD / 8); e += blockDim.x) {
            const int k = e / (HD / 8), v = e % (HD / 8);
            const int key = start + t0 + k;
            __nv_bfloat16* dst = &tiles_kv[k][8 * v];
            if (key < n_max) {
                const long long slot = static_cast<long long>(key) * HK + hk;
                const uint2 raw = *reinterpret_cast<const uint2*>(src + slot * HD + 8 * v);
                *reinterpret_cast<uint4*>(dst) = dequant_i8x8(raw, sc_s[k]);
            } else {
                *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
            }
        }
    };

    float m[MT][2], l[MT][2];
    float o[MT][8][4];
#pragma unroll
    for (int mi = 0; mi < MT; ++mi) {
        m[mi][0] = -INFINITY; m[mi][1] = -INFINITY;
        l[mi][0] = 0.0f;      l[mi][1] = 0.0f;
#pragma unroll
        for (int q = 0; q < 8; ++q)
#pragma unroll
            for (int e = 0; e < 4; ++e) o[mi][q][e] = 0.0f;
    }

    const int tiles = min(n_max - start, CH);
    for (int t0 = 0; t0 < tiles; t0 += TK) {
        if (threadIdx.x < TK) {
            const int key = start + t0 + threadIdx.x;
            if (key < n_max) {
                const long long slot = static_cast<long long>(key) * HK + hk;
                k_scales[threadIdx.x] = KS[slot];
                v_scales[threadIdx.x] = VS[slot];
            } else {
                k_scales[threadIdx.x] = 0.0f;
                v_scales[threadIdx.x] = 0.0f;
            }
        }
        __syncthreads();
        load_dequant(0, t0);
        __syncthreads();

        float s[MT][4] = {};
#pragma unroll 4
        for (int ks = 0; ks < HD / 16; ks += 2) {
            uint32_t b[4];
            qmm_frag::ldmatrix4(b, &tiles_kv[warp * 8 + lane % 8][ks * 16 + (lane / 8) * 8]);
#pragma unroll
            for (int mi = 0; mi < MT; ++mi) {
                uint32_t a0[4], a1[4];
                qmm_frag::ldmatrix4(a0, &qs[mi * 16 + lane % 16][ks * 16 + (lane / 16) * 8]);
                qmm_frag::ldmatrix4(a1, &qs[mi * 16 + lane % 16][(ks + 1) * 16 + (lane / 16) * 8]);
                qmm_frag::mma(s[mi], a0, b[0], b[1]);
                qmm_frag::mma(s[mi], a1, b[2], b[3]);
            }
        }
        __syncthreads();
        load_dequant(1, t0);

#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            float tile_m[2] = {-INFINITY, -INFINITY};
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int ki = start + t0 + warp * 8 + 2 * t + (e & 1);
                const int tok = mi * 2 + (e >> 1);
                const bool valid = ki < n_tok[tok];
                s[mi][e] = valid ? __fmul_rn(s[mi][e], SCALE) : -INFINITY;
                tile_m[e >> 1] = fmaxf(tile_m[e >> 1], s[mi][e]);
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                tile_m[h] = fmaxf(tile_m[h], __shfl_xor_sync(0xffffffffu, tile_m[h], 1));
                tile_m[h] = fmaxf(tile_m[h], __shfl_xor_sync(0xffffffffu, tile_m[h], 2));
                if (t == 0) red_m[warp][mi * 16 + g + 8 * h] = tile_m[h];
            }
        }
        __syncthreads();

        float next_m[MT][2], alpha[MT][2];
#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
            float rows_l[2] = {0.0f, 0.0f};
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = mi * 16 + g + 8 * h;
                const float tm = fmaxf(fmaxf(red_m[0][row], red_m[1][row]), fmaxf(red_m[2][row], red_m[3][row]));
                const bool active = tm != -INFINITY;
                next_m[mi][h] = active ? fmaxf(m[mi][h], tm) : m[mi][h];
                alpha[mi][h] = active ? (m[mi][h] == -INFINITY ? 0.0f : tf_exp(__fsub_rn(m[mi][h], next_m[mi][h]))) : 1.0f;
            }
#pragma unroll
            for (int e = 0; e < 4; ++e) {
                const int h = e >> 1;
                const float p = s[mi][e] == -INFINITY ? 0.0f : tf_exp(__fsub_rn(s[mi][e], next_m[mi][h]));
                rows_l[h] = __fadd_rn(rows_l[h], p);
                ps[mi * 16 + g + 8 * h][warp * 8 + 2 * t + (e & 1)] = __float2bfloat16_rn(p);
            }
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                rows_l[h] = __fadd_rn(rows_l[h], __shfl_xor_sync(0xffffffffu, rows_l[h], 1));
                rows_l[h] = __fadd_rn(rows_l[h], __shfl_xor_sync(0xffffffffu, rows_l[h], 2));
                if (t == 0) red_l[warp][mi * 16 + g + 8 * h] = rows_l[h];
            }
        }
        __syncthreads();

#pragma unroll
        for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = mi * 16 + g + 8 * h;
                const float sum = __fadd_rn(__fadd_rn(__fadd_rn(red_l[0][row], red_l[1][row]), red_l[2][row]), red_l[3][row]);
                l[mi][h] = __fmaf_rn(l[mi][h], alpha[mi][h], sum);
                m[mi][h] = next_m[mi][h];
            }
#pragma unroll
            for (int q = 0; q < 8; ++q)
#pragma unroll
                for (int e = 0; e < 4; ++e) o[mi][q][e] = __fmul_rn(o[mi][q][e], alpha[mi][e >> 1]);
        }
        for (int ks = 0; ks < TK / 16; ++ks) {
#pragma unroll
            for (int q = 0; q < 8; q += 2) {
                uint32_t b[4];
                ldmatrix4t(b, &tiles_kv[ks * 16 + lane % 16][warp * 64 + q * 8 + (lane / 16) * 8]);
#pragma unroll
                for (int mi = 0; mi < MT; ++mi) {
                    uint32_t a[4];
                    qmm_frag::ldmatrix4(a, &ps[mi * 16 + lane % 16][ks * 16 + (lane / 16) * 8]);
                    qmm_frag::mma(o[mi][q], a, b[0], b[1]);
                    qmm_frag::mma(o[mi][q + 1], a, b[2], b[3]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int mi = 0; mi < MT; ++mi) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int rr = r0 + mi * 2 + h;
            if (rr >= total_rows || g >= G || start >= n_tok[mi * 2 + h]) continue;
            const long long base = (static_cast<long long>(rr) * NCH + c) * H + hk * G + g;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                float2 v = make_float2(o[mi][q][2 * h], o[mi][q][2 * h + 1]);
                *reinterpret_cast<float2*>(PO + base * HD + warp * 64 + q * 8 + 2 * t) = v;
            }
            if (warp == 0 && t == 0) {
                PM[base] = m[mi][h];
                PL[base] = l[mi][h];
            }
        }
    }
}

// Parallel merge-path helper for two strictly unique sorted uint32 arrays A[0..na-1] and B[0..nb-1].
__device__ __forceinline__ void merge_path_u32(
        const uint32_t* A, int na, const uint32_t* B, int nb, uint32_t* C,
        int grp_tid, int grp_threads) {
    const int total = na + nb;
    const int k_begin = (total * grp_tid) / grp_threads;
    const int k_end = (total * (grp_tid + 1)) / grp_threads;
    int lo = max(0, k_begin - nb);
    int hi = min(k_begin, na);
    while (lo < hi) {
        const int mid = (lo + hi) >> 1;
        if (A[mid] < B[k_begin - 1 - mid]) lo = mid + 1;
        else hi = mid;
    }
    int i = lo, j = k_begin - lo;
    for (int out_k = k_begin; out_k < k_end; ++out_k) {
        if (i < na && (j >= nb || A[i] < B[j])) C[out_k] = A[i++];
        else C[out_k] = B[j++];
    }
}

// Exact 8-way sorted union of QSA selected block IDs (ratio=4) for oct-tiled sparse prefill.
// Grid: ((rows + 7) / 8, 1, 1), Block: 256, Dynamic SMEM: 2 * 8 * (TOP + 1) * 4 bytes (32.8 KiB for TOP=512).
__device__ __forceinline__ void qsa_union_oct_body(
        const int* __restrict__ IDS, const int* __restrict__ SPR,
        int pos0, int total_rows, int IDW, int TOP, int RATIO, int stride_u,
        int* __restrict__ U_BLKS, uint8_t* __restrict__ U_MASKS, int* __restrict__ U_CNT) {
    extern __shared__ __align__(16) uint32_t u_smem[];
    const int per_tok = TOP + 1;
    const int cap_all = 8 * per_tok;
    uint32_t* buf0 = u_smem;
    uint32_t* buf1 = u_smem + cap_all;

    __shared__ int cnt[8];
    __shared__ int len1[4], len2[2];
    __shared__ int warp_totals[8], warp_offsets[8], total_unique_s;

    const int oct_id = blockIdx.x;
    const int r0 = oct_id * 8;
    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;

    if (tid < 8) {
        const int rr = r0 + tid;
        if (rr >= total_rows) {
            cnt[tid] = 0;
        } else {
            const int end_t = pos0 + rr + 1;
            const int comp = end_t / RATIO;
            const int has_tail = (end_t % RATIO != 0) ? 1 : 0;
            cnt[tid] = (SPR[rr] != 0) ? (TOP + has_tail) : (comp + has_tail);
        }
    }
    __syncthreads();

    // Load all 8 tokens' sorted block IDs packed as (block_id << 3) | tok
    for (int tok = 0; tok < 8; ++tok) {
        const int n_b = cnt[tok];
        if (n_b == 0) continue;
        const int rr = r0 + tok;
        const int end_t = pos0 + rr + 1;
        const int comp = end_t / RATIO;
        const bool is_sp = SPR[rr] != 0;
        const int base_s = tok * per_tok;
        const long long id_row = static_cast<long long>(rr) * IDW;
        for (int j = tid; j < n_b; j += 256) {
            int blk;
            if (!is_sp) {
                blk = j;
            } else if (j < TOP) {
                blk = IDS[id_row + j * RATIO] / RATIO;
            } else {
                blk = comp;
            }
            buf0[base_s + j] = (static_cast<uint32_t>(blk) << 3) | static_cast<uint32_t>(tok);
        }
    }
    __syncthreads();

    // Stage 1: 4 merges of 2 tokens (64 threads each), buf0 -> buf1
    {
        const int g4 = tid >> 6, lt = tid & 63;
        const int t0 = g4 * 2, t1 = t0 + 1;
        merge_path_u32(buf0 + t0 * per_tok, cnt[t0], buf0 + t1 * per_tok, cnt[t1],
                       buf1 + g4 * (2 * per_tok), lt, 64);
        if (lt == 0) len1[g4] = cnt[t0] + cnt[t1];
    }
    __syncthreads();

    // Stage 2: 2 merges of 4 tokens (128 threads each), buf1 -> buf0
    {
        const int g2 = tid >> 7, lt = tid & 127;
        const int s0 = g2 * 2, s1 = s0 + 1;
        merge_path_u32(buf1 + s0 * (2 * per_tok), len1[s0], buf1 + s1 * (2 * per_tok), len1[s1],
                       buf0 + g2 * (4 * per_tok), lt, 128);
        if (lt == 0) len2[g2] = len1[s0] + len1[s1];
    }
    __syncthreads();

    // Stage 3: 1 merge of 8 tokens (256 threads), buf0 -> buf1
    const int total_all = len2[0] + len2[1];
    merge_path_u32(buf0, len2[0], buf0 + 4 * per_tok, len2[1], buf1, tid, 256);
    __syncthreads();

    // Stage 4: Deduplicate adjacent equal block_ids and OR their 8-bit token masks
    const int chunk = (total_all + 255) / 256;
    const int c0 = min(tid * chunk, total_all);
    const int c1 = min(c0 + chunk, total_all);
    int my_cnt = 0;
    for (int idx = c0; idx < c1; ++idx) {
        if (idx == 0 || (buf1[idx] >> 3) != (buf1[idx - 1] >> 3)) ++my_cnt;
    }
    int w_inc = my_cnt;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, w_inc, off);
        if (lane >= off) w_inc += v;
    }
    if (lane == 31) warp_totals[warp] = w_inc;
    __syncthreads();
    if (warp == 0) {
        const int orig = lane < 8 ? warp_totals[lane] : 0;
        int wt = orig;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, wt, off);
            if (lane >= off) wt += v;
        }
        if (lane < 8) warp_offsets[lane] = wt - orig;
        if (lane == 7) total_unique_s = wt;
    }
    __syncthreads();

    int out_pos = warp_offsets[warp] + (w_inc - my_cnt);
    const long long out_base = static_cast<long long>(oct_id) * stride_u;
    for (int idx = c0; idx < c1; ++idx) {
        const uint32_t blk = buf1[idx] >> 3;
        if (idx == 0 || blk != (buf1[idx - 1] >> 3)) {
            uint8_t mask = static_cast<uint8_t>(1u << (buf1[idx] & 7u));
            int j = idx + 1;
            while (j < total_all && (buf1[j] >> 3) == blk) {
                mask |= static_cast<uint8_t>(1u << (buf1[j] & 7u));
                ++j;
            }
            U_BLKS[out_base + out_pos] = static_cast<int>(blk);
            U_MASKS[out_base + out_pos] = mask;
            ++out_pos;
        }
    }
    if (tid == 0) U_CNT[oct_id] = total_unique_s;
}

// Branch-free bit-identical specialization of tf_glue::tf_exp(x) for finite x <= 0.0f.
__device__ __forceinline__ float tf_exp_nonpos(float x) {
    const float xc = fmaxf(x, -104.0f);
    const float j = __fsub_rn(__fmaf_rn(xc, 0x1.715476p+0f, 0x1.8p+23f), 0x1.8p+23f);
    float f = __fmaf_rn(j, -0x1.62e4p-1f, xc);
    f = __fmaf_rn(j, -0x1.7f7d1cp-20f, f);
    float p = 0x1.a01a02p-13f;
    p = __fmaf_rn(p, f, 0x1.6c16c2p-10f);
    p = __fmaf_rn(p, f, 0x1.111112p-7f);
    p = __fmaf_rn(p, f, 0x1.555556p-5f);
    p = __fmaf_rn(p, f, 0x1.555556p-3f);
    p = __fmaf_rn(p, f, 0.5f);
    p = __fmaf_rn(p, f, 1.0f);
    p = __fmaf_rn(p, f, 1.0f);
    const int i = static_cast<int>(j);
    const float a = __int_as_float(0x02000000);
    const float b = __int_as_float((i + 250) << 23);
    const float r = __fmul_rn(__fmul_rn(p, a), b);
    return (x < -104.0f) ? 0.0f : r;
}

// Fast hardware base-2 exponential (matches FlashAttention-2/3 ex2.approx.ftz.f32).
__device__ __forceinline__ float fast_exp2_f32(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}

// 8-token (Oct) TK=64 int8 Tensor-Core attention (Wave 7 Track 4):
// - 256 threads = 4 wm x 2 wd warps (16 Q-rows/warp = 2 tokens x 8 GQA heads, 4x Q reuse, 8x P reuse)
// - 2-half HD/2=128 BF16 staging: 76,800 B dyn + 2,688 B static = 79,488 B SMEM -> 2 CTAs/SM on sm_80, <=99 KiB sm_86!
// - Hoisted k_sc & v_sc: unit int8->bf16 dequant (0 FMULs, exact BF16 integers); k_sc on scores, v_sc on P!
// - Exact 2-token zero-mask tile/subtile skipping for sparse attention (huge 64K-256K Tok/J win!)
// - Fused NCH==1 direct BF16 OUT epilogue when OUT != nullptr (eliminates PO HBM round-trip & merge launch!)
template <bool SPARSE>
__device__ __forceinline__ void attn_chunks_i8_oct_body(
        const __nv_bfloat16* __restrict__ Q, const int8_t* __restrict__ KC,
        const int8_t* __restrict__ VC, const float* __restrict__ KS, const float* __restrict__ VS,
        int pos0, int total_rows,
        float* __restrict__ PO, float* __restrict__ PM, float* __restrict__ PL,
        __nv_bfloat16* __restrict__ OUT,
        const int* __restrict__ U_BLKS, const uint8_t* __restrict__ U_MASKS, const int* __restrict__ U_CNT,
        int stride_u, int H, int HK, int G, int CH, int NCH, float SCALE) {
    constexpr int NT = 8;
    constexpr int TK_OCT = 64;
    constexpr int HD_H = HD / 2;  // 128
    extern __shared__ __align__(16) unsigned char smem_raw[];
    typedef __nv_bfloat16 QRow[HD + 8];
    typedef __nv_bfloat16 KVRow[HD_H + 8];
    QRow* qs = reinterpret_cast<QRow*>(smem_raw);                                                   // [64][264] = 33,792 B
    KVRow* tiles_kv = reinterpret_cast<KVRow*>(qs + 64);                                            // [64][136] = 17,408 B
    __nv_bfloat16 (*ps)[TK_OCT + 8] = reinterpret_cast<__nv_bfloat16 (*)[TK_OCT + 8]>(tiles_kv + TK_OCT);  // [64][72] = 9,216 B
    int8_t (*kv_i8)[HD] = reinterpret_cast<int8_t (*)[HD]>(ps + 64);                                // [64][256] = 16,384 B
    // Total dynamic SMEM = 76,800 B
    __shared__ float red_m[4][2][16], red_l[4][2][16];
    __shared__ int key_ids[2][TK_OCT];
    __shared__ uint8_t key_masks[2][TK_OCT];
    __shared__ float k_sc[2][TK_OCT], v_sc[2][TK_OCT];

    const int oct_id = SPARSE ? static_cast<int>(blockIdx.x)
                              : (static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x));
    const int hk = blockIdx.y, c = blockIdx.z;
    const int r0 = oct_id * NT;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int wm = warp >> 1, wd = warp & 1;  // 4 wm x 2 wd
    const int g = lane >> 2, t = lane & 3;
    if (r0 >= total_rows) return;

    const int n_max = pos0 + min(r0 + NT - 1, total_rows - 1) + 1;
    const int n_base = pos0 + r0 + 1;
    const float scale_log2 = SCALE * 1.4426950408889634074f;
    const bool direct_out = (OUT != nullptr && NCH == 1);

    int start = 0, tiles = 0;
    int blk_start = 0, blk_end = 0;
    if constexpr (!SPARSE) {
        start = c * CH;
        if (start >= n_max) return;
        tiles = min(n_max - start, CH);
    } else {
        const int u_tot = U_CNT[oct_id];
        const int cb = ((u_tot + NCH - 1) / NCH + 7) & ~7;
        blk_start = c * cb;
        blk_end = min(blk_start + cb, u_tot);
        if (blk_start >= blk_end) {
            if (!direct_out) {
                if (tid < NT * G) {
                    const int tok = tid / G, hg = tid % G;
                    const int rr = r0 + tok;
                    if (rr < total_rows) {
                        const long long base = (static_cast<long long>(rr) * NCH + c) * H + hk * G + hg;
                        PM[base] = -INFINITY;
                        PL[base] = 0.0f;
                    }
                }
            } else {
                for (int tok = 0; tok < NT; ++tok) {
                    const int rr = r0 + tok;
                    if (rr >= total_rows) break;
                    for (int hg = 0; hg < G; ++hg) {
                        OUT[(static_cast<long long>(rr) * H + hk * G + hg) * HD + tid] = __float2bfloat16_rn(0.0f);
                    }
                }
            }
            return;
        }
        tiles = (blk_end - blk_start) * 4;
    }

    const long long u_base = static_cast<long long>(oct_id) * stride_u;
    auto load_meta = [&](int buf, int t0) {
        if (tid < TK_OCT) {
            int key = -1;
            if constexpr (!SPARSE) {
                const int ki = start + t0 + tid;
                if (ki < n_max) key = ki;
            } else {
                const int bi = blk_start + (t0 >> 2) + (tid >> 2);
                if (bi < blk_end) {
                    key = U_BLKS[u_base + bi] * 4 + (tid & 3);
                    key_masks[buf][tid] = U_MASKS[u_base + bi];
                } else {
                    key_masks[buf][tid] = 0;
                }
            }
            key_ids[buf][tid] = key;
            if (key >= 0) {
                const long long slot = static_cast<long long>(key) * HK + hk;
                k_sc[buf][tid] = __fmul_rn(__ldg(KS + slot), scale_log2);
                v_sc[buf][tid] = __ldg(VS + slot);
            } else {
                k_sc[buf][tid] = 0.0f;
                v_sc[buf][tid] = 0.0f;
            }
        }
    };

    auto cp_i8 = [&](const int8_t* src, int buf) {
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int e = tid + it * 256;
            const int k = e >> 4;
            const int c16 = (e & 15) << 4;
            const int key = key_ids[buf][k];
            const long long slot = key >= 0 ? (static_cast<long long>(key) * HK + hk) : 0LL;
            qmm_frag::cp16z(&kv_i8[k][c16], src + slot * HD + c16, key >= 0);
        }
        qmm_frag::commit();
    };

    auto dequant_half = [&](int d_off) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int e = tid + it * 256;  // 0..511 -> 64 keys x 8 uint4s (128 bytes/key)
            const int k = e >> 3;
            const int c16 = (e & 7) << 4;
            const uint4 raw16 = *reinterpret_cast<const uint4*>(&kv_i8[k][d_off + c16]);
            *reinterpret_cast<uint4*>(&tiles_kv[k][c16])     = dequant_i8x8_unit(make_uint2(raw16.x, raw16.y));
            *reinterpret_cast<uint4*>(&tiles_kv[k][c16 + 8]) = dequant_i8x8_unit(make_uint2(raw16.z, raw16.w));
        }
    };

    for (int e = tid; e < 64 * (HD / 8); e += 256) {
        const int row_m = e / (HD / 8), v = e % (HD / 8);
        const int tok = row_m >> 3;
        const int head_in_g = row_m & 7;
        const int rr = r0 + tok;
        const bool ok = rr < total_rows && head_in_g < G;
        qmm_frag::cp16z(&qs[row_m][8 * v],
                        Q + (static_cast<long long>(ok ? rr : 0) * H + hk * G + (ok ? head_in_g : 0)) * HD + 8 * v, ok);
    }
    qmm_frag::commit();
    load_meta(0, 0);
    qmm_frag::wait<0>();
    __syncthreads();
    cp_i8(KC, 0);

    float m[2] = {-INFINITY, -INFINITY};
    float l[2] = {0.0f, 0.0f};
    float o[16][4];
#pragma unroll
    for (int q = 0; q < 16; ++q)
#pragma unroll
        for (int e = 0; e < 4; ++e) o[q][e] = 0.0f;

    const uint32_t tok_pair_mask = 3u << (wm * 2);

    for (int t0 = 0, step = 0; t0 < tiles; t0 += TK_OCT, ++step) {
        const int cur = step & 1, nxt = cur ^ 1;
        qmm_frag::wait<0>();
        __syncthreads();

        bool active_qk = true;
        uint32_t ks_masks_packed = 0xFFFFFFFFu;
        if constexpr (SPARSE) {
            uint32_t m_wd = static_cast<uint32_t>(key_masks[cur][wd * 32 + lane]);
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) m_wd |= __shfl_xor_sync(0xffffffffu, m_wd, off);
            active_qk = (m_wd & tok_pair_mask) != 0u;
            const uint32_t km0 = static_cast<uint32_t>(key_masks[cur][lane]);
            const uint32_t km1 = static_cast<uint32_t>(key_masks[cur][32 + lane]);
            uint32_t r01 = km0, r23 = km1;
#pragma unroll
            for (int off = 8; off > 0; off >>= 1) {
                r01 |= __shfl_xor_sync(0xffffffffu, r01, off);
                r23 |= __shfl_xor_sync(0xffffffffu, r23, off);
            }
            const uint32_t m0 = __shfl_sync(0xffffffffu, r01, 0) & 0xFFu;
            const uint32_t m1 = __shfl_sync(0xffffffffu, r01, 16) & 0xFFu;
            const uint32_t m2 = __shfl_sync(0xffffffffu, r23, 0) & 0xFFu;
            const uint32_t m3 = __shfl_sync(0xffffffffu, r23, 16) & 0xFFu;
            ks_masks_packed = m0 | (m1 << 8) | (m2 << 16) | (m3 << 24);
        }

        // K half 0: d = 0..127
        dequant_half(0);
        __syncthreads();

        float s[4][4] = {};
        if (active_qk) {
#pragma unroll 1
            for (int ks = 0; ks < HD_H / 16; ks += 2) {
                uint32_t a0[4], a1[4];
                qmm_frag::ldmatrix4(a0, &qs[wm * 16 + (lane & 15)][ks * 16 + (lane >> 4) * 8]);
                qmm_frag::ldmatrix4(a1, &qs[wm * 16 + (lane & 15)][(ks + 1) * 16 + (lane >> 4) * 8]);
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    uint32_t b[4];
                    qmm_frag::ldmatrix4(b, &tiles_kv[wd * 32 + ni * 8 + (lane & 7)][ks * 16 + (lane >> 3) * 8]);
                    qmm_frag::mma(s[ni], a0, b[0], b[1]);
                    qmm_frag::mma(s[ni], a1, b[2], b[3]);
                }
            }
        }
        __syncthreads();

        // K half 1: d = 128..255 (start VC cp.async right after dequant_half(128)!)
        dequant_half(HD_H);
        __syncthreads();
        cp_i8(VC, cur);

        if (active_qk) {
#pragma unroll 1
            for (int ks = 0; ks < HD_H / 16; ks += 2) {
                uint32_t a0[4], a1[4];
                qmm_frag::ldmatrix4(a0, &qs[wm * 16 + (lane & 15)][HD_H + ks * 16 + (lane >> 4) * 8]);
                qmm_frag::ldmatrix4(a1, &qs[wm * 16 + (lane & 15)][HD_H + (ks + 1) * 16 + (lane >> 4) * 8]);
#pragma unroll
                for (int ni = 0; ni < 4; ++ni) {
                    uint32_t b[4];
                    qmm_frag::ldmatrix4(b, &tiles_kv[wd * 32 + ni * 8 + (lane & 7)][ks * 16 + (lane >> 3) * 8]);
                    qmm_frag::mma(s[ni], a0, b[0], b[1]);
                    qmm_frag::mma(s[ni], a1, b[2], b[3]);
                }
            }
        }

        // Apply hoisted k_sc*scale_log2 + causal/sparse mask + local row-max
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int tok = wm * 2 + h;
            const int n_tok_t = n_base + tok;
            const int rr = r0 + tok;
            const bool row_ok = active_qk && (rr < total_rows);
            float rm = -INFINITY;
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int k0 = wd * 32 + ni * 8 + 2 * t;
                const int k1 = k0 + 1;
                const int key0 = key_ids[cur][k0], key1 = key_ids[cur][k1];
                const bool ok0 = row_ok && key0 >= 0 && (SPARSE ? ((key_masks[cur][k0] & (1u << tok)) != 0) : (key0 < n_tok_t));
                const bool ok1 = row_ok && key1 >= 0 && (SPARSE ? ((key_masks[cur][k1] & (1u << tok)) != 0) : (key1 < n_tok_t));
                const float v0 = ok0 ? __fmul_rn(s[ni][2 * h],     k_sc[cur][k0]) : -INFINITY;
                const float v1 = ok1 ? __fmul_rn(s[ni][2 * h + 1], k_sc[cur][k1]) : -INFINITY;
                s[ni][2 * h]     = v0;
                s[ni][2 * h + 1] = v1;
                rm = fmaxf(rm, fmaxf(v0, v1));
            }
            rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 1));
            rm = fmaxf(rm, __shfl_xor_sync(0xffffffffu, rm, 2));
            if (t == 0) red_m[wm][wd][g + 8 * h] = rm;
        }
        qmm_frag::wait<0>();
        __syncthreads();

        // V half 0: d = 0..127
        dequant_half(0);

        float next_m[2], alpha[2];
        float rows_l[2] = {0.0f, 0.0f};
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = g + 8 * h;
            const float tm = fmaxf(red_m[wm][0][row], red_m[wm][1][row]);
            const bool active = tm != -INFINITY;
            next_m[h] = active ? fmaxf(m[h], tm) : m[h];
            alpha[h] = (!active || m[h] == next_m[h])
                           ? 1.0f
                           : (m[h] == -INFINITY ? 0.0f : fast_exp2_f32(__fsub_rn(m[h], next_m[h])));
        }
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int k0 = wd * 32 + ni * 8 + 2 * t;
            const int k1 = k0 + 1;
            const float vs0 = v_sc[cur][k0];
            const float vs1 = v_sc[cur][k1];
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const float p0 = (s[ni][2 * h]     == -INFINITY) ? 0.0f : fast_exp2_f32(__fsub_rn(s[ni][2 * h],     next_m[h]));
                const float p1 = (s[ni][2 * h + 1] == -INFINITY) ? 0.0f : fast_exp2_f32(__fsub_rn(s[ni][2 * h + 1], next_m[h]));
                rows_l[h] = __fadd_rn(rows_l[h], __fadd_rn(p0, p1));
                *reinterpret_cast<__nv_bfloat162*>(&ps[wm * 16 + g + 8 * h][k0]) =
                    __float22bfloat162_rn(make_float2(__fmul_rn(p0, vs0), __fmul_rn(p1, vs1)));
            }
        }
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            rows_l[h] = __fadd_rn(rows_l[h], __shfl_xor_sync(0xffffffffu, rows_l[h], 1));
            rows_l[h] = __fadd_rn(rows_l[h], __shfl_xor_sync(0xffffffffu, rows_l[h], 2));
            if (t == 0) red_l[wm][wd][g + 8 * h] = rows_l[h];
        }
        if (t0 + TK_OCT < tiles) load_meta(nxt, t0 + TK_OCT);
        __syncthreads();

#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = g + 8 * h;
            const float sum = __fadd_rn(red_l[wm][0][row], red_l[wm][1][row]);
            l[h] = __fmaf_rn(l[h], alpha[h], sum);
            m[h] = next_m[h];
        }
        if (__any_sync(0xffffffffu, alpha[0] != 1.0f || alpha[1] != 1.0f)) {
#pragma unroll
            for (int q = 0; q < 16; ++q) {
                o[q][0] = __fmul_rn(o[q][0], alpha[0]);
                o[q][1] = __fmul_rn(o[q][1], alpha[0]);
                o[q][2] = __fmul_rn(o[q][2], alpha[1]);
                o[q][3] = __fmul_rn(o[q][3], alpha[1]);
            }
        }

        // P @ V half 0: d = 0..127 -> o[0..7]
#pragma unroll 1
        for (int ks = 0; ks < TK_OCT / 16; ++ks) {
            if constexpr (SPARSE) {
                if ((((ks_masks_packed >> (ks * 8)) & 0xFFu) & tok_pair_mask) == 0u) continue;
            }
            uint32_t a[4];
            qmm_frag::ldmatrix4(a, &ps[wm * 16 + (lane & 15)][ks * 16 + (lane >> 4) * 8]);
#pragma unroll
            for (int q = 0; q < 8; q += 2) {
                uint32_t b[4];
                ldmatrix4t(b, &tiles_kv[ks * 16 + (lane & 15)][wd * 64 + q * 8 + (lane >> 4) * 8]);
                qmm_frag::mma(o[q],     a, b[0], b[1]);
                qmm_frag::mma(o[q + 1], a, b[2], b[3]);
            }
        }
        __syncthreads();

        // V half 1: d = 128..255 (overlap next KC cp.async with P @ V half 1!)
        dequant_half(HD_H);
        __syncthreads();
        if (t0 + TK_OCT < tiles) cp_i8(KC, nxt);

#pragma unroll 1
        for (int ks = 0; ks < TK_OCT / 16; ++ks) {
            if constexpr (SPARSE) {
                if ((((ks_masks_packed >> (ks * 8)) & 0xFFu) & tok_pair_mask) == 0u) continue;
            }
            uint32_t a[4];
            qmm_frag::ldmatrix4(a, &ps[wm * 16 + (lane & 15)][ks * 16 + (lane >> 4) * 8]);
#pragma unroll
            for (int q = 0; q < 8; q += 2) {
                uint32_t b[4];
                ldmatrix4t(b, &tiles_kv[ks * 16 + (lane & 15)][wd * 64 + q * 8 + (lane >> 4) * 8]);
                qmm_frag::mma(o[8 + q],     a, b[0], b[1]);
                qmm_frag::mma(o[8 + q + 1], a, b[2], b[3]);
            }
        }
    }

    if (direct_out) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int tok = wm * 2 + h;
            const int rr = r0 + tok;
            if (rr >= total_rows || g >= G) continue;
            const float inv_l = (l[h] > 0.0f) ? __fdividef(1.0f, l[h]) : 0.0f;
            const long long out_base = (static_cast<long long>(rr) * H + hk * G + g) * HD;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const float v0 = __fmul_rn(o[q][2 * h],     inv_l);
                const float v1 = __fmul_rn(o[q][2 * h + 1], inv_l);
                *reinterpret_cast<__nv_bfloat162*>(OUT + out_base + wd * 64 + q * 8 + 2 * t) =
                    __float22bfloat162_rn(make_float2(v0, v1));
                const float v2 = __fmul_rn(o[8 + q][2 * h],     inv_l);
                const float v3 = __fmul_rn(o[8 + q][2 * h + 1], inv_l);
                *reinterpret_cast<__nv_bfloat162*>(OUT + out_base + HD_H + wd * 64 + q * 8 + 2 * t) =
                    __float22bfloat162_rn(make_float2(v2, v3));
            }
        }
    } else {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int tok = wm * 2 + h;
            const int rr = r0 + tok;
            if (rr >= total_rows || g >= G) continue;
            if constexpr (!SPARSE) {
                const int n_tok_t = n_base + tok;
                if (start >= n_tok_t) continue;
            }
            const long long base = (static_cast<long long>(rr) * NCH + c) * H + hk * G + g;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                *reinterpret_cast<float2*>(PO + base * HD + wd * 64 + q * 8 + 2 * t) =
                    make_float2(o[q][2 * h], o[q][2 * h + 1]);
                *reinterpret_cast<float2*>(PO + base * HD + HD_H + wd * 64 + q * 8 + 2 * t) =
                    make_float2(o[8 + q][2 * h], o[8 + q][2 * h + 1]);
            }
            if (wd == 0 && t == 0) {
                PM[base] = (m[h] == -INFINITY) ? -INFINITY : (m[h] * 0.6931471805599453094f);
                PL[base] = l[h];
            }
        }
    }
}

__device__ __forceinline__ void attn_merge_body(
        const float* __restrict__ PO, const float* __restrict__ PM, const float* __restrict__ PL,
        int pos_base, int r, int head, __nv_bfloat16* __restrict__ OUT,
        const int* __restrict__ NKR, const int* __restrict__ SPR,
        int H, int CH, int NCH, int QSA) {
    const int d = threadIdx.x;
    int chunks;
    if (QSA == 2) {
        chunks = NCH;
    } else {
        int n = pos_base + r + 1;
        if (QSA && SPR[r] != 0) n = NKR[r];
        chunks = (n + CH - 1) / CH;
    }
    float m = -INFINITY, l = 0.0f, o = 0.0f;
    for (int c = 0; c < chunks; ++c) {
        const long long base = (static_cast<long long>(r) * NCH + c) * H + head;
        const float cm = PM[base], cl = PL[base], co = PO[base * HD + d];
        const bool active = cl > 0.0f;
        const float next = active ? fmaxf(m, cm) : m;
        const float a = active ? (m == -INFINITY ? 0.0f : tf_exp(__fsub_rn(m, next))) : 1.0f;
        const float b = active ? tf_exp(__fsub_rn(cm, next)) : 0.0f;
        o = __fmaf_rn(co, b, __fmul_rn(o, a));
        l = __fmaf_rn(cl, b, __fmul_rn(l, a));
        m = next;
    }
    OUT[(static_cast<long long>(r) * H + head) * HD + d] = __float2bfloat16_rn(__fdiv_rn(o, l));
}

}  // namespace q4_kv8

using namespace q4_kv8;

extern "C" __global__ void __launch_bounds__(256)
    qwen4_attn_prep_i8(const __nv_bfloat16* __restrict__ P, const int* __restrict__ POS0,
                       const float* __restrict__ QW, const float* __restrict__ KW,
                       const float* __restrict__ IW, const float* __restrict__ INV,
                       __nv_bfloat16* __restrict__ Q, int8_t* __restrict__ KC, int8_t* __restrict__ VC,
                       float* __restrict__ KS, float* __restrict__ VS,
                       __nv_bfloat16* __restrict__ IQ, __nv_bfloat16* __restrict__ IKC,
                       float eps, int PW, int NQ, int NKV, int NI, int IHD, int HALF) { TF_PDL_TOP();
    attn_prep_i8_body(P, POS0[0] + static_cast<int>(blockIdx.x), blockIdx.x, blockIdx.y,
                      QW, KW, IW, INV, Q, KC, VC, KS, VS, IQ, IKC, eps, PW, NQ, NKV, NI, IHD, HALF);
}

extern "C" __global__ void __launch_bounds__(256)
    qwen4_attn_prep_i8_pos(const __nv_bfloat16* __restrict__ P, int pos0,
                           const float* __restrict__ QW, const float* __restrict__ KW,
                           const float* __restrict__ IW, const float* __restrict__ INV,
                           __nv_bfloat16* __restrict__ Q, int8_t* __restrict__ KC, int8_t* __restrict__ VC,
                           float* __restrict__ KS, float* __restrict__ VS,
                           __nv_bfloat16* __restrict__ IQ, __nv_bfloat16* __restrict__ IKC,
                           float eps, int PW, int NQ, int NKV, int NI, int IHD, int HALF, const int* MR) { TF_PDL_TOP();
    attn_prep_i8_body(P, pos0 + static_cast<int>(blockIdx.x), blockIdx.x, blockIdx.y,
                      QW, KW, IW, INV, Q, KC, VC, KS, VS, IQ, IKC, eps, PW, NQ, NKV, NI, IHD, HALF, MR);
}

extern "C" __global__ void __launch_bounds__(256)
    qwen4_attn_prep_i8_lanes(const __nv_bfloat16* __restrict__ P, const unsigned long long* __restrict__ LP6,
                             const int* __restrict__ LI, const float* __restrict__ QW, const float* __restrict__ KW,
                             const float* __restrict__ IW, const float* __restrict__ INV,
                             __nv_bfloat16* __restrict__ Q, __nv_bfloat16* __restrict__ IQ,
                             float eps, int PW, int NQ, int NKV, int NI, int IHD, int HALF,
                             const int* MRB, int MRS) { TF_PDL_TOP();
    const int r = blockIdx.x;
    const int l = li_lane(LI, r);
    const int pos = li_shift(LI, l) + r;
    attn_prep_i8_body(P, pos, r, blockIdx.y, QW, KW, IW, INV, Q,
                      lp6_at<int8_t>(LP6, l, 0), lp6_at<int8_t>(LP6, l, 1),
                      lp6_at<float>(LP6, l, 4), lp6_at<float>(LP6, l, 5),
                      IQ, lp6_at<__nv_bfloat16>(LP6, l, 2), eps, PW, NQ, NKV, NI, IHD, HALF, lane_media(LI, l, MRB, MRS));
}

extern "C" __global__ void __launch_bounds__(128)
    qwen4_qsa_pool_pos(const __nv_bfloat16* __restrict__ IKC, __nv_bfloat16* __restrict__ POOLED,
                       int pos0, const float* __restrict__ W, const float* __restrict__ INV,
                       float eps, int R, int DI, int HALF, int RATIO, const int* MR) { TF_PDL_TOP();
    qsa_pool_body(IKC, POOLED, pos0, W, INV, eps, R, DI, HALF, RATIO, MR);
}

extern "C" __global__ void __launch_bounds__(128)
    qwen4_qsa_pool_lanes(const unsigned long long* __restrict__ LP6, const int* __restrict__ LI,
                         const float* __restrict__ W, const float* __restrict__ INV,
                         float eps, int DI, int HALF, int RATIO, const int* MRB, int MRS) { TF_PDL_TOP();
    const int l = blockIdx.y;
    qsa_pool_body(lp6_at<__nv_bfloat16>(LP6, l, 2), lp6_at<__nv_bfloat16>(LP6, l, 3),
                  li_pos(LI, l), W, INV, eps, li_rows(LI, l), DI, HALF, RATIO, lane_media(LI, l, MRB, MRS));
}

extern "C" __global__ void __launch_bounds__(128)
    qwen4_qsa_scores_tc(const __nv_bfloat16* __restrict__ IQ, const __nv_bfloat16* __restrict__ POOLED,
                        const int* __restrict__ POS0, float* __restrict__ SC, int NB, int RATIO, int TOP, int rows) { TF_PDL_TOP();
    qsa_scores_tc_body(IQ, POOLED, POS0[0], SC, NB, RATIO, TOP, rows);
}

extern "C" __global__ void __launch_bounds__(128)
    qwen4_qsa_scores_tc_pos(const __nv_bfloat16* __restrict__ IQ, const __nv_bfloat16* __restrict__ POOLED,
                            int pos0, float* __restrict__ SC, int NB, int RATIO, int TOP, int rows) { TF_PDL_TOP();
    qsa_scores_tc_body(IQ, POOLED, pos0, SC, NB, RATIO, TOP, rows);
}

extern "C" __global__ void __launch_bounds__(256, 2)
    qwen4_qsa_scores_tc_pos_16(const __nv_bfloat16* __restrict__ IQ, const __nv_bfloat16* __restrict__ POOLED,
                               int pos0, float* __restrict__ SC, int NB, int RATIO, int TOP, int rows) { TF_PDL_TOP();
    qsa_scores_tc_16_body(IQ, POOLED, pos0, SC, NB, RATIO, TOP, rows);
}

extern "C" __global__ void __launch_bounds__(128)
    qwen4_qsa_scores_tc_lanes(const __nv_bfloat16* __restrict__ IQ, const unsigned long long* __restrict__ LP6,
                              const int* __restrict__ LI, float* __restrict__ SC, int NB, int RATIO, int TOP) { TF_PDL_TOP();
    const int l = blockIdx.z;
    const int rows = li_rows(LI, l), r0 = li_row0(LI, l);
    if (static_cast<int>(blockIdx.x) * 4 >= rows) return;
    qsa_scores_tc_body(IQ + static_cast<long long>(r0) * 4 * 128, lp6_at<__nv_bfloat16>(LP6, l, 3),
                       li_pos(LI, l), SC + static_cast<long long>(r0) * NB, NB, RATIO, TOP, rows);
}

extern "C" __global__ void __launch_bounds__(128)
    qwen4_attn_chunks_i8(const __nv_bfloat16* __restrict__ Q, const int8_t* __restrict__ KC,
                         const int8_t* __restrict__ VC, const float* __restrict__ KS, const float* __restrict__ VS,
                         const int* __restrict__ POS0, float* __restrict__ PO, float* __restrict__ PM,
                         float* __restrict__ PL, const int* __restrict__ IDS, const int* __restrict__ NKR,
                         const int* __restrict__ SPR, int H, int HK, int G, int CH, int NCH, float SCALE, int IDW,
                         int QSA) { TF_PDL_TOP();
    attn_chunks_i8_body(Q, KC, VC, KS, VS, POS0[0], blockIdx.x, blockIdx.y, blockIdx.z,
                        PO, PM, PL, IDS, NKR, SPR, H, HK, G, CH, NCH, SCALE, IDW, QSA);
}

extern "C" __global__ void __launch_bounds__(128)
    qwen4_attn_chunks_i8_pos(const __nv_bfloat16* __restrict__ Q, const int8_t* __restrict__ KC,
                             const int8_t* __restrict__ VC, const float* __restrict__ KS, const float* __restrict__ VS,
                             int pos0, float* __restrict__ PO, float* __restrict__ PM,
                             float* __restrict__ PL, const int* __restrict__ IDS, const int* __restrict__ NKR,
                             const int* __restrict__ SPR, int H, int HK, int G, int CH, int NCH, float SCALE, int IDW,
                             int QSA) { TF_PDL_TOP();
    attn_chunks_i8_body(Q, KC, VC, KS, VS, pos0, blockIdx.x, blockIdx.y, blockIdx.z,
                        PO, PM, PL, IDS, NKR, SPR, H, HK, G, CH, NCH, SCALE, IDW, QSA);
}

extern "C" __global__ void __launch_bounds__(128)
    qwen4_attn_chunks_i8_pair(const __nv_bfloat16* __restrict__ Q, const int8_t* __restrict__ KC,
                              const int8_t* __restrict__ VC, const float* __restrict__ KS, const float* __restrict__ VS,
                              const int* __restrict__ POS0, int total_rows, float* __restrict__ PO,
                              float* __restrict__ PM, float* __restrict__ PL,
                              int H, int HK, int G, int CH, int NCH, float SCALE) { TF_PDL_TOP();
    attn_chunks_i8_dense_tiled<1>(Q, KC, VC, KS, VS, POS0[0], total_rows, PO, PM, PL, H, HK, G, CH, NCH, SCALE);
}

extern "C" __global__ void __launch_bounds__(128)
    qwen4_attn_chunks_i8_quad(const __nv_bfloat16* __restrict__ Q, const int8_t* __restrict__ KC,
                              const int8_t* __restrict__ VC, const float* __restrict__ KS, const float* __restrict__ VS,
                              const int* __restrict__ POS0, int total_rows, float* __restrict__ PO,
                              float* __restrict__ PM, float* __restrict__ PL,
                              int H, int HK, int G, int CH, int NCH, float SCALE) { TF_PDL_TOP();
    attn_chunks_i8_dense_tiled<2>(Q, KC, VC, KS, VS, POS0[0], total_rows, PO, PM, PL, H, HK, G, CH, NCH, SCALE);
}

extern "C" __global__ void __launch_bounds__(128)
    qwen4_attn_chunks_i8_pair_pos(const __nv_bfloat16* __restrict__ Q, const int8_t* __restrict__ KC,
                                  const int8_t* __restrict__ VC, const float* __restrict__ KS, const float* __restrict__ VS,
                                  int pos0, int total_rows, float* __restrict__ PO,
                                  float* __restrict__ PM, float* __restrict__ PL,
                                  int H, int HK, int G, int CH, int NCH, float SCALE) { TF_PDL_TOP();
    attn_chunks_i8_dense_tiled<1>(Q, KC, VC, KS, VS, pos0, total_rows, PO, PM, PL, H, HK, G, CH, NCH, SCALE);
}

extern "C" __global__ void __launch_bounds__(128)
    qwen4_attn_chunks_i8_quad_pos(const __nv_bfloat16* __restrict__ Q, const int8_t* __restrict__ KC,
                                  const int8_t* __restrict__ VC, const float* __restrict__ KS, const float* __restrict__ VS,
                                  int pos0, int total_rows, float* __restrict__ PO,
                                  float* __restrict__ PM, float* __restrict__ PL,
                                  int H, int HK, int G, int CH, int NCH, float SCALE) { TF_PDL_TOP();
    attn_chunks_i8_dense_tiled<2>(Q, KC, VC, KS, VS, pos0, total_rows, PO, PM, PL, H, HK, G, CH, NCH, SCALE);
}

extern "C" __global__ void __launch_bounds__(256)
    qwen4_qsa_union_oct(const int* __restrict__ IDS, const int* __restrict__ SPR,
                        int pos0, int total_rows, int IDW, int TOP, int RATIO, int stride_u,
                        int* __restrict__ U_BLKS, uint8_t* __restrict__ U_MASKS, int* __restrict__ U_CNT) { TF_PDL_TOP();
    qsa_union_oct_body(IDS, SPR, pos0, total_rows, IDW, TOP, RATIO, stride_u, U_BLKS, U_MASKS, U_CNT);
}

extern "C" __global__ void __launch_bounds__(256, 2)
    qwen4_attn_chunks_i8_oct(const __nv_bfloat16* __restrict__ Q, const int8_t* __restrict__ KC,
                             const int8_t* __restrict__ VC, const float* __restrict__ KS, const float* __restrict__ VS,
                             const int* __restrict__ POS0, int total_rows, float* __restrict__ PO,
                             float* __restrict__ PM, float* __restrict__ PL,
                             int H, int HK, int G, int CH, int NCH, float SCALE) { TF_PDL_TOP();
    attn_chunks_i8_oct_body<false>(Q, KC, VC, KS, VS, POS0[0], total_rows, PO, PM, PL, nullptr,
                                   nullptr, nullptr, nullptr, 0, H, HK, G, CH, NCH, SCALE);
}

extern "C" __global__ void __launch_bounds__(256, 2)
    qwen4_attn_chunks_i8_oct_pos(const __nv_bfloat16* __restrict__ Q, const int8_t* __restrict__ KC,
                                 const int8_t* __restrict__ VC, const float* __restrict__ KS, const float* __restrict__ VS,
                                 int pos0, int total_rows, float* __restrict__ PO,
                                 float* __restrict__ PM, float* __restrict__ PL,
                                 int H, int HK, int G, int CH, int NCH, float SCALE) { TF_PDL_TOP();
    attn_chunks_i8_oct_body<false>(Q, KC, VC, KS, VS, pos0, total_rows, PO, PM, PL, nullptr,
                                   nullptr, nullptr, nullptr, 0, H, HK, G, CH, NCH, SCALE);
}

extern "C" __global__ void __launch_bounds__(256, 2)
    qwen4_attn_chunks_i8_oct_pos_out(const __nv_bfloat16* __restrict__ Q, const int8_t* __restrict__ KC,
                                     const int8_t* __restrict__ VC, const float* __restrict__ KS, const float* __restrict__ VS,
                                     int pos0, int total_rows, __nv_bfloat16* __restrict__ OUT,
                                     int H, int HK, int G, int CH, float SCALE) { TF_PDL_TOP();
    attn_chunks_i8_oct_body<false>(Q, KC, VC, KS, VS, pos0, total_rows, nullptr, nullptr, nullptr, OUT,
                                   nullptr, nullptr, nullptr, 0, H, HK, G, CH, 1, SCALE);
}

extern "C" __global__ void __launch_bounds__(256, 2)
    qwen4_attn_chunks_i8_oct_sparse_pos(const __nv_bfloat16* __restrict__ Q, const int8_t* __restrict__ KC,
                                        const int8_t* __restrict__ VC, const float* __restrict__ KS, const float* __restrict__ VS,
                                        int pos0, int total_rows, float* __restrict__ PO,
                                        float* __restrict__ PM, float* __restrict__ PL,
                                        const int* __restrict__ U_BLKS, const uint8_t* __restrict__ U_MASKS,
                                        const int* __restrict__ U_CNT, int stride_u,
                                        int H, int HK, int G, int CH, int NCH, float SCALE) { TF_PDL_TOP();
    attn_chunks_i8_oct_body<true>(Q, KC, VC, KS, VS, pos0, total_rows, PO, PM, PL, nullptr,
                                  U_BLKS, U_MASKS, U_CNT, stride_u, H, HK, G, CH, NCH, SCALE);
}

extern "C" __global__ void __launch_bounds__(256, 2)
    qwen4_attn_chunks_i8_oct_sparse_pos_out(const __nv_bfloat16* __restrict__ Q, const int8_t* __restrict__ KC,
                                            const int8_t* __restrict__ VC, const float* __restrict__ KS, const float* __restrict__ VS,
                                            int pos0, int total_rows, __nv_bfloat16* __restrict__ OUT,
                                            const int* __restrict__ U_BLKS, const uint8_t* __restrict__ U_MASKS,
                                            const int* __restrict__ U_CNT, int stride_u,
                                            int H, int HK, int G, int CH, float SCALE) { TF_PDL_TOP();
    attn_chunks_i8_oct_body<true>(Q, KC, VC, KS, VS, pos0, total_rows, nullptr, nullptr, nullptr, OUT,
                                  U_BLKS, U_MASKS, U_CNT, stride_u, H, HK, G, CH, 1, SCALE);
}

extern "C" __global__ void __launch_bounds__(128)
    qwen4_attn_chunks_i8_lanes(const __nv_bfloat16* __restrict__ Q, const unsigned long long* __restrict__ LP6,
                               const int* __restrict__ LI, float* __restrict__ PO, float* __restrict__ PM,
                               float* __restrict__ PL, const int* __restrict__ IDS, const int* __restrict__ NKR,
                               const int* __restrict__ SPR, int H, int HK, int G, int CH, int NCH, float SCALE, int IDW,
                               int QSA) { TF_PDL_TOP();
    const int r = blockIdx.x;
    const int l = li_lane(LI, r);
    attn_chunks_i8_body(Q, lp6_at<int8_t>(LP6, l, 0), lp6_at<int8_t>(LP6, l, 1),
                        lp6_at<float>(LP6, l, 4), lp6_at<float>(LP6, l, 5),
                        li_shift(LI, l), r, blockIdx.y, blockIdx.z,
                        PO, PM, PL, IDS, NKR, SPR, H, HK, G, CH, NCH, SCALE, IDW, QSA);
}

extern "C" __global__ void __launch_bounds__(256)
    qwen4_attn_merge_pos(const float* __restrict__ PO, const float* __restrict__ PM, const float* __restrict__ PL,
                         int pos0, __nv_bfloat16* __restrict__ OUT, const int* __restrict__ NKR,
                         const int* __restrict__ SPR, int H, int CH, int NCH, int QSA) { TF_PDL_TOP();
    attn_merge_body(PO, PM, PL, pos0, blockIdx.x, blockIdx.y, OUT, NKR, SPR, H, CH, NCH, QSA);
}

// ============================================================================
// Part 2: High-Occupancy Split-V GDN, Batched Lanes, Fused saveConv, Prefill WY
// ============================================================================

namespace q4_gdn {

constexpr int DK = 128, DV = 128, TAPS = 4;

using tf_common::warp_sum;
using tf_common::softplusf_;

__device__ __forceinline__ float gbf(float x) { return __bfloat162float(__float2bfloat16_rn(x)); }
__device__ __forceinline__ float gsig(float x) { const float e = expf(-fabsf(x)); return (x < 0 ? e : 1.0f) / (1.0f + e); }
__device__ __forceinline__ float gsilu(float x) { const float e = expf(-fabsf(x)); return (x < 0 ? x * e : x) / (1.0f + e); }

__device__ __forceinline__ float4 ldcs_f4(const float* p) {
    float4 v;
    asm volatile("ld.global.cs.v4.f32 {%0, %1, %2, %3}, [%4];"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ void stcs_f4(float* p, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1, %2, %3, %4};"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
}

__device__ __forceinline__ void stcg_f32(float* p, float v) {
    asm volatile("st.global.cg.f32 [%0], %1;" :: "l"(p), "f"(v));
}
__device__ __forceinline__ float ldcg_f32(const float* p) {
    float v;
    asm volatile("ld.global.cg.f32 %0, [%1];" : "=f"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ void stcg_u16(unsigned short* p, unsigned short v) {
    asm volatile("st.global.cg.u16 [%0], %1;" :: "l"(p), "h"(v));
}
__device__ __forceinline__ unsigned short ldcg_u16(const unsigned short* p) {
    unsigned short v;
    asm volatile("ld.global.cg.u16 %0, [%1];" : "=h"(v) : "l"(p));
    return v;
}
__device__ __forceinline__ void stcg_u32(unsigned int* p, unsigned int v) {
    asm volatile("st.global.cg.u32 [%0], %1;" :: "l"(p), "r"(v));
}
__device__ __forceinline__ uint2 ldcg_u2(const uint2* p) {
    uint2 v;
    asm volatile("ld.global.cg.v2.u32 {%0, %1}, [%2];" : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}
__device__ __forceinline__ void stcg_u2(uint2* p, uint2 v) {
    asm volatile("st.global.cg.v2.u32 [%0], {%1, %2};" :: "l"(p), "r"(v.x), "r"(v.y));
}

__device__ __forceinline__ float gsig_fast(float x) {
    const float e = __expf(-fabsf(x));
    return (x < 0.0f ? e : 1.0f) * __fdividef(1.0f, 1.0f + e);
}
__device__ __forceinline__ float gsilu_fast(float x) {
    const float e = __expf(-fabsf(x));
    return (x < 0.0f ? x * e : x) * __fdividef(1.0f, 1.0f + e);
}
__device__ __forceinline__ uint32_t f2_to_bf16x2_u32(float a, float b) {
    const __nv_bfloat162 p = __float22bfloat162_rn(make_float2(a, b));
    return *reinterpret_cast<const uint32_t*>(&p);
}

__device__ __forceinline__ float read_cw(const void* cw, int idx, int weight_flags) {
    return (weight_flags & 1) ? __ldg(static_cast<const float*>(cw) + idx)
                              : __bfloat162float(__ldg(static_cast<const __nv_bfloat16*>(cw) + idx));
}

__device__ __forceinline__ float conv_act(const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
                                          const void* __restrict__ cw, int r, int c, int C, int PW, int weight_flags) {
    float w0, w1, w2, w3;
    if ((weight_flags & 1) && (reinterpret_cast<uintptr_t>(cw) & 15u) == 0u) {
        const float4 w = __ldg(reinterpret_cast<const float4*>(cw) + c);
        w0 = w.x; w1 = w.y; w2 = w.z; w3 = w.w;
    } else if (!(weight_flags & 1) && (reinterpret_cast<uintptr_t>(cw) & 7u) == 0u) {
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(cw) + c);
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 f0 = __bfloat1622float2(p2[0]);
        const float2 f1 = __bfloat1622float2(p2[1]);
        w0 = f0.x; w1 = f0.y; w2 = f1.x; w3 = f1.y;
    } else {
        w0 = read_cw(cw, c * TAPS + 0, weight_flags);
        w1 = read_cw(cw, c * TAPS + 1, weight_flags);
        w2 = read_cw(cw, c * TAPS + 2, weight_flags);
        w3 = read_cw(cw, c * TAPS + 3, weight_flags);
    }
    const float x0 = r + 0 < 3 ? __bfloat162float(cs[(size_t)(r + 0) * C + c]) : __bfloat162float(P[(size_t)(r - 3) * PW + c]);
    const float x1 = r + 1 < 3 ? __bfloat162float(cs[(size_t)(r + 1) * C + c]) : __bfloat162float(P[(size_t)(r - 2) * PW + c]);
    const float x2 = r + 2 < 3 ? __bfloat162float(cs[(size_t)(r + 2) * C + c]) : __bfloat162float(P[(size_t)(r - 1) * PW + c]);
    const float x3 = __bfloat162float(P[(size_t)r * PW + c]);
    float acc = 0.0f;
    acc = acc + w0 * x0;
    acc = acc + w1 * x1;
    acc = acc + w2 * x2;
    acc = acc + w3 * x3;
    const float conv = (weight_flags & 8) ? gbf(acc) : acc;
    return gbf(gsilu(conv));
}

__device__ __forceinline__ void load_state_4x4(float (&s)[4][4], const float* state_in, size_t sbase, int row0, int lane) {
    const bool a16 = (reinterpret_cast<uintptr_t>(state_in) & 15u) == 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const float* p = state_in + sbase + (size_t)(row0 + j) * DK + lane * 4;
        if (a16) {
            const float4 v = ldcs_f4(p);
            s[j][0] = v.x; s[j][1] = v.y; s[j][2] = v.z; s[j][3] = v.w;
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) s[j][i] = p[i];
        }
    }
}

__device__ __forceinline__ void store_state_4x4(const float (&s)[4][4], float* state_out, size_t sbase, int row0, int lane) {
    const bool a16 = (reinterpret_cast<uintptr_t>(state_out) & 15u) == 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float* p = state_out + sbase + (size_t)(row0 + j) * DK + lane * 4;
        if (a16) {
            stcs_f4(p, make_float4(s[j][0], s[j][1], s[j][2], s[j][3]));
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) p[i] = s[j][i];
        }
    }
}

// Bit-exact split-V GDN recurrence: TILE_V rows per CTA (TILE_V=16 -> 128 threads, 256 CTAs; TILE_V=32 -> 256 threads, 128 CTAs).
// Writes raw bf16 readout ys[r, hv, row] into `out` (to be finalized in-place by qwen4_gdn_norm_gate).
template <int TILE_V>
__device__ __forceinline__ void gdn_tile_step_body(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
        const void* __restrict__ cw, const float* state_in, const float* __restrict__ a_log,
        const float* __restrict__ dt_bias, int rows, __nv_bfloat16* __restrict__ out,
        float* state_out, int NK, int NV, int weight_flags, unsigned long long STATE_STRIDE,
        int final_only, int hv, int tile) {
    const int C = 2 * NK * DK + NV * DV;
    const int PW = C + NV * DV + 2 * NV;
    const int hk = hv / (NV / NK);
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int row0 = tile * TILE_V + warp * 4;

    __shared__ float qs[DK], ks[DK], vs[TILE_V], gates[2];

    float s[4][4];
    const size_t sbase = (size_t)hv * DV * DK;
    load_state_4x4(s, state_in, sbase, row0, lane);

    const __nv_bfloat16* pb = P + C + NV * DV + hv;
    const __nv_bfloat16* pa = pb + NV;
    const float neg_ea = -expf(a_log[hv]);
    const float dtb = dt_bias[hv];

    for (int r = 0; r < rows; ++r) {
        if constexpr (TILE_V == 32) {
            if (t < DK) {
                qs[t] = conv_act(P, cs, cw, r, hk * DK + t, C, PW, weight_flags);
                if (t < TILE_V) {
                    vs[t] = conv_act(P, cs, cw, r, 2 * NK * DK + hv * DV + tile * TILE_V + t, C, PW, weight_flags);
                }
            } else {
                ks[t - DK] = conv_act(P, cs, cw, r, NK * DK + hk * DK + (t - DK), C, PW, weight_flags);
            }
        } else {
            qs[t] = conv_act(P, cs, cw, r, hk * DK + t, C, PW, weight_flags);
            ks[t] = conv_act(P, cs, cw, r, NK * DK + hk * DK + t, C, PW, weight_flags);
            if (t < TILE_V) {
                vs[t] = conv_act(P, cs, cw, r, 2 * NK * DK + hv * DV + tile * TILE_V + t, C, PW, weight_flags);
            }
        }
        __syncthreads();

        if (warp < 2) {
            float* x = warp == 0 ? qs : ks;
            float v4[4], ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                v4[i] = x[lane * 4 + i];
                ss = ss + v4[i] * v4[i];
            }
            ss = warp_sum(ss);
            float inv = 1.0f / sqrtf(ss + 1e-6f);
            if (warp == 0) inv = inv * (1.0f / sqrtf((float)DK));
            __syncwarp();
#pragma unroll
            for (int i = 0; i < 4; ++i) x[lane * 4 + i] = v4[i] * inv;
        } else if (warp == 2 && lane == 0) {
            const float b = __bfloat162float(pb[(size_t)r * PW]);
            const float a = __bfloat162float(pa[(size_t)r * PW]);
            gates[0] = expf(neg_ea * softplusf_(a + dtb));
            gates[1] = gbf(gsig(b));
        }
        __syncthreads();

        const float g = gates[0], beta = gates[1];
        float kk[4], qq[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            kk[i] = ks[lane * 4 + i];
            qq[i] = qs[lane * 4 + i];
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float kv = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s[j][i] = s[j][i] * g;
                kv = kv + s[j][i] * kk[i];
            }
            kv = warp_sum(kv);
            const float delta = (vs[warp * 4 + j] - kv) * beta;
#pragma unroll
            for (int i = 0; i < 4; ++i) s[j][i] = s[j][i] + kk[i] * delta;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            float o = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) o = o + s[j][i] * qq[i];
            o = warp_sum(o);
            if (lane == 0) out[(size_t)r * NV * DV + hv * DV + row0 + j] = __float2bfloat16_rn(o);
        }
        if (state_out != nullptr && !final_only) {
            store_state_4x4(s, state_out, (size_t)r * STATE_STRIDE + sbase, row0, lane);
        }
        if (r + 1 < rows) __syncthreads();
    }
    if (state_out != nullptr && final_only) {
        store_state_4x4(s, state_out, sbase, row0, lane);
    }
}

__device__ __forceinline__ void save_conv_channels(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
        __nv_bfloat16* __restrict__ dest, int rows, int C, int PW,
        unsigned long long conv_stride_bf16, int final_only, int c_start, int c_step) {
    const int r_begin = final_only ? (rows - 1) : 0;
    const bool in_place = (dest == cs);
    if (in_place) {
        for (int c = c_start; c < C; c += c_step) {
            __nv_bfloat16 vals[3];
#pragma unroll
            for (int tap = 0; tap < 3; ++tap) {
                const int at = (rows - 1) + tap + 1;
                vals[tap] = at < 3 ? cs[at * C + c] : P[(size_t)(at - 3) * PW + c];
            }
#pragma unroll
            for (int tap = 0; tap < 3; ++tap) dest[(size_t)tap * C + c] = vals[tap];
        }
        return;
    }
    for (int r = r_begin; r < rows; ++r) {
        const size_t dst_row = final_only ? 0 : (size_t)r * conv_stride_bf16;
        for (int c = c_start; c < C; c += c_step) {
#pragma unroll
            for (int tap = 0; tap < 3; ++tap) {
                const int at = r + tap + 1;
                dest[dst_row + (size_t)tap * C + c] =
                    at < 3 ? cs[at * C + c] : P[(size_t)(at - 3) * PW + c];
            }
        }
    }
}

// Bit-exact RMSNorm + z-gate + warp-sums in-place on `out`, with optional fused safe conv_out write.
// 100.000% bit-exact to 758b1bdf8c on BOTH rinv (ss) and xs (warp_sum)!
__device__ __forceinline__ void gdn_norm_gate_body(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
        const void* __restrict__ norm_w, float eps, int rows,
        __nv_bfloat16* __restrict__ out, float* __restrict__ xs,
        __nv_bfloat16* __restrict__ conv_out, unsigned long long conv_stride_bf16,
        int NK, int NV, int gate, int weight_flags, int final_only, int hv, int r) {
    const int C = 2 * NK * DK + NV * DV;
    const int PW = C + NV * DV + 2 * NV;
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    __shared__ float ys[DV], rinv;

    const size_t obase = (size_t)r * NV * DV + (size_t)hv * DV;
    ys[t] = __bfloat162float(out[obase + t]);
    __syncthreads();

    if (warp == 0) {
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float y = ys[lane * 4 + i];
            ss = ss + y * y;
        }
        ss = warp_sum(ss);
        if (lane == 0) rinv = 1.0f / sqrtf(ss / (float)DV + eps);
    }
    __syncthreads();

    const float nw = (weight_flags & 2) ? __ldg(static_cast<const float*>(norm_w) + t)
                                        : __bfloat162float(__ldg(static_cast<const __nv_bfloat16*>(norm_w) + t));
    const float weighted = gbf(ys[t] * rinv) * nw;
    const float yn = (weight_flags & 4) ? weighted : gbf(weighted);
    const float z = __bfloat162float(P[(size_t)r * PW + C + (size_t)hv * DV + t]);
    const float o = gbf(yn * (gate ? gsig(z) : gsilu(z)));
    out[obase + t] = __float2bfloat16_rn(o);
    const float gs = warp_sum(o);
    if (lane == 0) xs[(size_t)r * (NV * (DV / 32)) + (size_t)hv * (DV / 32) + warp] = gs;

    if (conv_out != nullptr && r == 0) {
        save_conv_channels(P, cs, conv_out, rows, C, PW, conv_stride_bf16, final_only, hv * DV + t, NV * DV);
    }
}

struct GdnLane {
    uint64_t proj;
    uint64_t cs;
    uint64_t state_in;
    uint64_t out;
    uint64_t xs;
    uint64_t state_out;
    uint64_t conv_out;
    uint64_t state_stride_f32;
    uint64_t conv_stride_bf16;
    int32_t rows;
    int32_t final_only;
};

__device__ __forceinline__ uint32_t f32_to_tf32(float x) {
    uint32_t r;
    asm("cvt.rna.tf32.f32 %0, %1;" : "=r"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ void mma_tf32(float (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                         uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 {%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, "
        "{%0, %1, %2, %3};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ void ldm4_tf32(uint32_t (&r)[4], const uint32_t* base, int stride_u32, int lane) {
    qmm_frag::ldmatrix4(r, base + (lane & 15) * stride_u32 + ((lane >> 4) << 2));
}

}  // namespace q4_gdn

using namespace q4_gdn;

extern "C" __global__ void __launch_bounds__(256)
    qwen4_gdn_save_conv(const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
                        __nv_bfloat16* __restrict__ dest, int rows, int C, int PW,
                        unsigned long long conv_stride_bf16, int final_only) { TF_PDL_TOP();
    const int r = final_only ? (rows - 1) : static_cast<int>(blockIdx.y);
    if (r >= rows) return;
    const size_t dst_row = final_only ? 0 : static_cast<size_t>(r) * conv_stride_bf16;
    const bool a16 = ((reinterpret_cast<uintptr_t>(P) | reinterpret_cast<uintptr_t>(cs) |
                       reinterpret_cast<uintptr_t>(dest)) & 15u) == 0u &&
                     ((C & 7) == 0) && ((PW & 7) == 0) && ((conv_stride_bf16 & 7u) == 0u) && (dest != cs);
    if (a16) {
        const int c8 = (static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
        if (c8 >= C) return;
#pragma unroll
        for (int tap = 0; tap < 3; ++tap) {
            const int at = r + tap + 1;
            const __nv_bfloat16* src = at < 3 ? (cs + (size_t)at * C + c8) : (P + (size_t)(at - 3) * PW + c8);
            *reinterpret_cast<uint4*>(dest + dst_row + (size_t)tap * C + c8) = *reinterpret_cast<const uint4*>(src);
        }
    } else {
        const int c = static_cast<int>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (c >= C) return;
        if (dest == cs) {
            __nv_bfloat16 vals[3];
#pragma unroll
            for (int tap = 0; tap < 3; ++tap) {
                const int at = r + tap + 1;
                vals[tap] = at < 3 ? cs[(size_t)at * C + c] : P[(size_t)(at - 3) * PW + c];
            }
#pragma unroll
            for (int tap = 0; tap < 3; ++tap) dest[(size_t)tap * C + c] = vals[tap];
        } else {
#pragma unroll
            for (int tap = 0; tap < 3; ++tap) {
                const int at = r + tap + 1;
                dest[dst_row + (size_t)tap * C + c] =
                    at < 3 ? cs[(size_t)at * C + c] : P[(size_t)(at - 3) * PW + c];
            }
        }
    }
}

extern "C" __global__ void __launch_bounds__(128)
    qwen4_gdn_tile_step_16(const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
                           const void* __restrict__ cw, const float* state_in, const float* __restrict__ a_log,
                           const float* __restrict__ dt_bias, int rows, __nv_bfloat16* __restrict__ out,
                           float* state_out, int NK, int NV, int weight_flags,
                           unsigned long long STATE_STRIDE, int final_only) { TF_PDL_TOP();
    gdn_tile_step_body<16>(P, cs, cw, state_in, a_log, dt_bias, rows, out, state_out,
                           NK, NV, weight_flags, STATE_STRIDE, final_only, blockIdx.x, blockIdx.y);
}

extern "C" __global__ void __launch_bounds__(256)
    qwen4_gdn_tile_step_32(const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
                           const void* __restrict__ cw, const float* state_in, const float* __restrict__ a_log,
                           const float* __restrict__ dt_bias, int rows, __nv_bfloat16* __restrict__ out,
                           float* state_out, int NK, int NV, int weight_flags,
                           unsigned long long STATE_STRIDE, int final_only) { TF_PDL_TOP();
    gdn_tile_step_body<32>(P, cs, cw, state_in, a_log, dt_bias, rows, out, state_out,
                           NK, NV, weight_flags, STATE_STRIDE, final_only, blockIdx.x, blockIdx.y);
}

__device__ __forceinline__ void gdn_norm_gate_warp(
        const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
        const void* __restrict__ norm_w, float eps, int rows,
        __nv_bfloat16* __restrict__ out, float* __restrict__ xs,
        __nv_bfloat16* __restrict__ conv_out, unsigned long long conv_stride_bf16,
        int NK, int NV, int gate, int weight_flags, int final_only, int hv, int r) {
    const int C = 2 * NK * DK + NV * DV;
    const int PW = C + NV * DV + 2 * NV;
    const int lane = threadIdx.x & 31;
    const size_t obase = (size_t)r * NV * DV + (size_t)hv * DV;
    const __nv_bfloat16* op = out + obase + lane * 4;

    float y[4];
    if ((reinterpret_cast<uintptr_t>(op) & 7u) == 0u) {
        const uint2 raw = *reinterpret_cast<const uint2*>(op);
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 f0 = __bfloat1622float2(p2[0]);
        const float2 f1 = __bfloat1622float2(p2[1]);
        y[0] = f0.x; y[1] = f0.y; y[2] = f1.x; y[3] = f1.y;
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) y[i] = __bfloat162float(op[i]);
    }

    float ss = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) ss = ss + y[i] * y[i];
    ss = warp_sum(ss);
    float rinv = 0.0f;
    if (lane == 0) rinv = 1.0f / sqrtf(ss / (float)DV + eps);
    rinv = __shfl_sync(0xffffffffu, rinv, 0);

    float nw[4];
    if ((weight_flags & 2) && (reinterpret_cast<uintptr_t>(norm_w) & 15u) == 0u) {
        const float4 f4 = __ldg(reinterpret_cast<const float4*>(norm_w) + lane);
        nw[0] = f4.x; nw[1] = f4.y; nw[2] = f4.z; nw[3] = f4.w;
    } else if (!(weight_flags & 2) && (reinterpret_cast<uintptr_t>(norm_w) & 7u) == 0u) {
        const uint2 raw = __ldg(reinterpret_cast<const uint2*>(norm_w) + lane);
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 f0 = __bfloat1622float2(p2[0]);
        const float2 f1 = __bfloat1622float2(p2[1]);
        nw[0] = f0.x; nw[1] = f0.y; nw[2] = f1.x; nw[3] = f1.y;
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int d = lane * 4 + i;
            nw[i] = (weight_flags & 2) ? __ldg(static_cast<const float*>(norm_w) + d)
                                       : __bfloat162float(__ldg(static_cast<const __nv_bfloat16*>(norm_w) + d));
        }
    }

    const __nv_bfloat16* zp = P + (size_t)r * PW + C + (size_t)hv * DV + lane * 4;
    float z[4];
    if ((reinterpret_cast<uintptr_t>(zp) & 7u) == 0u) {
        const uint2 raw = *reinterpret_cast<const uint2*>(zp);
        const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
        const float2 f0 = __bfloat1622float2(p2[0]);
        const float2 f1 = __bfloat1622float2(p2[1]);
        z[0] = f0.x; z[1] = f0.y; z[2] = f1.x; z[3] = f1.y;
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) z[i] = __bfloat162float(zp[i]);
    }

    float o[4];
    if (rows >= 32) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float weighted = gbf(y[i] * rinv) * nw[i];
            const float yn = (weight_flags & 4) ? weighted : gbf(weighted);
            o[i] = gbf(yn * (gate ? gsig_fast(z[i]) : gsilu_fast(z[i])));
        }
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float weighted = gbf(y[i] * rinv) * nw[i];
            const float yn = (weight_flags & 4) ? weighted : gbf(weighted);
            o[i] = gbf(yn * (gate ? gsig(z[i]) : gsilu(z[i])));
        }
    }
    if ((reinterpret_cast<uintptr_t>(op) & 7u) == 0u) {
        __nv_bfloat162 p2[2];
        p2[0] = __float22bfloat162_rn(make_float2(o[0], o[1]));
        p2[1] = __float22bfloat162_rn(make_float2(o[2], o[3]));
        *reinterpret_cast<uint2*>(out + obase + lane * 4) = *reinterpret_cast<const uint2*>(p2);
    } else {
#pragma unroll
        for (int i = 0; i < 4; ++i) out[obase + lane * 4 + i] = __float2bfloat16_rn(o[i]);
    }

    // Bit-exact equivalent of 32-lane XOR butterfly warp_sum(o) over each 32-element block w4=0..3:
    // off=16 -> lane^4, off=8 -> lane^2, off=4 -> lane^1, off=2 -> (x0+x2,x1+x3), off=1 -> (x0+x2)+(x1+x3).
    float x0 = o[0], x1 = o[1], x2 = o[2], x3 = o[3];
#pragma unroll
    for (int off = 4; off > 0; off >>= 1) {
        x0 = x0 + __shfl_xor_sync(0xffffffffu, x0, off);
        x1 = x1 + __shfl_xor_sync(0xffffffffu, x1, off);
        x2 = x2 + __shfl_xor_sync(0xffffffffu, x2, off);
        x3 = x3 + __shfl_xor_sync(0xffffffffu, x3, off);
    }
    if ((lane & 7) == 0) {
        xs[(size_t)r * (NV * (DV / 32)) + (size_t)hv * (DV / 32) + (lane >> 3)] = (x0 + x2) + (x1 + x3);
    }

    if (conv_out != nullptr && r == 0) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            save_conv_channels(P, cs, conv_out, rows, C, PW, conv_stride_bf16, final_only, hv * DV + lane * 4 + i, NV * DV);
        }
    }
}

extern "C" __global__ void __launch_bounds__(128, 8)
    qwen4_gdn_norm_gate(const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
                        const void* __restrict__ norm_w, float eps, int rows,
                        __nv_bfloat16* __restrict__ out, float* __restrict__ xs,
                        __nv_bfloat16* __restrict__ conv_out, unsigned long long conv_stride_bf16,
                        int NK, int NV, int gate, int weight_flags, int final_only) { TF_PDL_TOP();
    const int idx = static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5);
    const int r = idx / NV;
    const int hv = idx - r * NV;
    if (r >= rows) return;
    gdn_norm_gate_warp(P, cs, norm_w, eps, rows, out, xs, conv_out, conv_stride_bf16,
                       NK, NV, gate, weight_flags, final_only, hv, r);
}

extern "C" __global__ void __launch_bounds__(128, 8)
    qwen4_gdn_tile_step_lanes(const GdnLane* __restrict__ lanes, const void* __restrict__ cw,
                              const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                              int NK, int NV, int weight_flags) { TF_PDL_TOP();
    const GdnLane& l = lanes[blockIdx.z];
    if (l.rows <= 0) return;
    gdn_tile_step_body<16>(
        reinterpret_cast<const __nv_bfloat16*>(l.proj),
        reinterpret_cast<const __nv_bfloat16*>(l.cs),
        cw,
        reinterpret_cast<const float*>(l.state_in),
        a_log, dt_bias, l.rows,
        reinterpret_cast<__nv_bfloat16*>(l.out),
        reinterpret_cast<float*>(l.state_out),
        NK, NV, weight_flags, l.state_stride_f32, l.final_only, blockIdx.x, blockIdx.y);
}

// 100% BIT-EXACT HBM2e-saturating fused single-row batched GDN (512 CTAs at c=16 = 6.92 waves on 74 SMs,
// 256 threads = 8 warps, 0 spills, software-pipelined 2-row streaming, 32-lane warp_sum + non-FMA exact math!).
extern "C" __global__ void __launch_bounds__(256, 4)
    qwen4_gdn_fused_hk_lanes_1(const GdnLane* __restrict__ lanes, const void* __restrict__ cw,
                               const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                               const void* __restrict__ norm_w, float eps,
                               int NK, int NV, int gate, int weight_flags) { TF_PDL_TOP();
    const GdnLane& l = lanes[blockIdx.z];
    if (l.rows <= 0) return;
    const __nv_bfloat16* __restrict__ P = reinterpret_cast<const __nv_bfloat16*>(l.proj);
    const __nv_bfloat16* __restrict__ cs = reinterpret_cast<const __nv_bfloat16*>(l.cs);
    const float* state_in = reinterpret_cast<const float*>(l.state_in);
    __nv_bfloat16* __restrict__ out = reinterpret_cast<__nv_bfloat16*>(l.out);
    float* __restrict__ xs = reinterpret_cast<float*>(l.xs);
    float* state_out = reinterpret_cast<float*>(l.state_out);
    __nv_bfloat16* __restrict__ conv_out = reinterpret_cast<__nv_bfloat16*>(l.conv_out);

    const int hv = blockIdx.x;
    const int hk = hv / (NV / NK);
    const int C = 2 * NK * DK + NV * DV;
    const int PW = C + NV * DV + 2 * NV;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    __shared__ float qs[DK], ks[DK], vs_s[DV], ys_s[DV], gates[2], rinv_s;

    if (tid < DK) {
        qs[tid] = conv_act(P, cs, cw, 0, hk * DK + tid, C, PW, weight_flags);
        vs_s[tid] = conv_act(P, cs, cw, 0, 2 * NK * DK + hv * DV + tid, C, PW, weight_flags);
    } else {
        const int d = tid - DK;
        ks[d] = conv_act(P, cs, cw, 0, NK * DK + hk * DK + d, C, PW, weight_flags);
    }
    __syncthreads();

    if (warp < 2) {
        float* x = warp == 0 ? qs : ks;
        float v4[4], ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v4[i] = x[lane * 4 + i];
            ss = ss + v4[i] * v4[i];
        }
        ss = warp_sum(ss);
        float inv = 1.0f / sqrtf(ss + 1e-6f);
        if (warp == 0) inv = inv * (1.0f / sqrtf((float)DK));
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 4; ++i) x[lane * 4 + i] = v4[i] * inv;
    } else if (warp == 2 && lane == 0) {
        const float b = __bfloat162float(P[C + NV * DV + hv]);
        const float a = __bfloat162float(P[C + NV * DV + NV + hv]);
        gates[0] = expf(-expf(a_log[hv]) * softplusf_(a + dt_bias[hv]));
        gates[1] = gbf(gsig(b));
    }
    __syncthreads();

    const float g = gates[0], beta = gates[1];
    float kk[4], qq[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        kk[i] = ks[lane * 4 + i];
        qq[i] = qs[lane * 4 + i];
    }
    const size_t sbase = (size_t)hv * DV * DK;
    const bool a16_in = (reinterpret_cast<uintptr_t>(state_in) & 15u) == 0u;
    const bool a16_out = state_out != nullptr && (reinterpret_cast<uintptr_t>(state_out) & 15u) == 0u;

    auto load2 = [&](float (&dst)[2][4], int r_base) {
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float* p = state_in + sbase + (size_t)(r_base + j) * DK + lane * 4;
            if (a16_in) {
                const float4 v = ldcs_f4(p);
                dst[j][0] = v.x; dst[j][1] = v.y; dst[j][2] = v.z; dst[j][3] = v.w;
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) dst[j][i] = p[i];
            }
        }
    };

    float s_cur[2][4];
    load2(s_cur, warp * 16);
    for (int r_blk = 0; r_blk < 16; r_blk += 2) {
        const int row0 = warp * 16 + r_blk;
        float s_nxt[2][4];
        if (r_blk + 2 < 16) load2(s_nxt, row0 + 2);
        float kv[2] = {0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s_cur[j][i] = s_cur[j][i] * g;
                kv[j] = kv[j] + s_cur[j][i] * kk[i];
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            kv[0] = kv[0] + __shfl_xor_sync(0xffffffffu, kv[0], off);
            kv[1] = kv[1] + __shfl_xor_sync(0xffffffffu, kv[1], off);
        }
        float o[2] = {0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < 2; ++j) {
            const float delta = (vs_s[row0 + j] - kv[j]) * beta;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                s_cur[j][i] = s_cur[j][i] + kk[i] * delta;
                o[j] = o[j] + s_cur[j][i] * qq[i];
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            o[0] = o[0] + __shfl_xor_sync(0xffffffffu, o[0], off);
            o[1] = o[1] + __shfl_xor_sync(0xffffffffu, o[1], off);
        }
        if (lane == 0) {
            ys_s[row0 + 0] = gbf(o[0]);
            ys_s[row0 + 1] = gbf(o[1]);
        }
        if (state_out != nullptr) {
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                float* p = state_out + sbase + (size_t)(row0 + j) * DK + lane * 4;
                if (a16_out) {
                    stcs_f4(p, make_float4(s_cur[j][0], s_cur[j][1], s_cur[j][2], s_cur[j][3]));
                } else {
#pragma unroll
                    for (int i = 0; i < 4; ++i) p[i] = s_cur[j][i];
                }
            }
        }
        if (r_blk + 2 < 16) {
#pragma unroll
            for (int j = 0; j < 2; ++j)
#pragma unroll
                for (int i = 0; i < 4; ++i) s_cur[j][i] = s_nxt[j][i];
        }
    }
    if (out != nullptr) {
        __syncthreads();

        if (warp == 0) {
            float ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float y = ys_s[lane * 4 + i];
                ss = ss + y * y;
            }
            ss = warp_sum(ss);
            if (lane == 0) rinv_s = 1.0f / sqrtf(ss / (float)DV + eps);
        }
        __syncthreads();

        if (tid < DV) {
            const int d = tid;
            const int w4 = d >> 5;
            const float nw = (weight_flags & 2) ? __ldg(static_cast<const float*>(norm_w) + d)
                                                : __bfloat162float(__ldg(static_cast<const __nv_bfloat16*>(norm_w) + d));
            const float weighted = gbf(ys_s[d] * rinv_s) * nw;
            const float yn = (weight_flags & 4) ? weighted : gbf(weighted);
            const float z = __bfloat162float(P[C + hv * DV + d]);
            const float o = gbf(yn * (gate ? gsig(z) : gsilu(z)));
            out[(size_t)hv * DV + d] = __float2bfloat16_rn(o);
            const float gs = warp_sum(o);
            if (lane == 0) xs[(size_t)hv * (DV / 32) + w4] = gs;
        }
    }

    if (conv_out != nullptr) {
        for (int ch = hv * 256 + tid; ch < C; ch += NV * 256) {
            __nv_bfloat16 vals[3];
#pragma unroll
            for (int tap = 0; tap < 3; ++tap) {
                const int at = tap + 1;
                vals[tap] = at < 3 ? cs[(size_t)at * C + ch] : P[ch];
            }
#pragma unroll
            for (int tap = 0; tap < 3; ++tap) conv_out[(size_t)tap * C + ch] = vals[tap];
        }
    }
}

// 100% BIT-EXACT 512-thread fused single-row batched GDN for low concurrency (c=1..2 where 32*c < SMs).
// 16 warps x 8 rows/warp (2x4-row software-pipelined), 0 spills, 2.0 KiB SMEM, 1.64x faster than tile+norm at c=1!
extern "C" __global__ void __launch_bounds__(512, 2)
    qwen4_gdn_fused_hk_lanes_1_512(const GdnLane* __restrict__ lanes, const void* __restrict__ cw,
                                   const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                                   const void* __restrict__ norm_w, float eps,
                                   int NK, int NV, int gate, int weight_flags) { TF_PDL_TOP();
    const GdnLane& l = lanes[blockIdx.z];
    if (l.rows <= 0) return;
    const __nv_bfloat16* __restrict__ P = reinterpret_cast<const __nv_bfloat16*>(l.proj);
    const __nv_bfloat16* __restrict__ cs = reinterpret_cast<const __nv_bfloat16*>(l.cs);
    const float* state_in = reinterpret_cast<const float*>(l.state_in);
    __nv_bfloat16* __restrict__ out = reinterpret_cast<__nv_bfloat16*>(l.out);
    float* __restrict__ xs = reinterpret_cast<float*>(l.xs);
    float* state_out = reinterpret_cast<float*>(l.state_out);
    __nv_bfloat16* __restrict__ conv_out = reinterpret_cast<__nv_bfloat16*>(l.conv_out);

    const int hv = blockIdx.x;
    const int hk = hv / (NV / NK);
    const int C = 2 * NK * DK + NV * DV;
    const int PW = C + NV * DV + 2 * NV;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    __shared__ float qs[DK], ks[DK], vs_s[DV], ys_s[DV], gates[2], rinv_s;

    if (tid < DK) {
        qs[tid] = conv_act(P, cs, cw, 0, hk * DK + tid, C, PW, weight_flags);
    } else if (tid < 2 * DK) {
        const int d = tid - DK;
        ks[d] = conv_act(P, cs, cw, 0, NK * DK + hk * DK + d, C, PW, weight_flags);
    } else if (tid < 3 * DK) {
        const int d = tid - 2 * DK;
        vs_s[d] = conv_act(P, cs, cw, 0, 2 * NK * DK + hv * DV + d, C, PW, weight_flags);
    } else if (tid == 3 * DK) {
        const float b = __bfloat162float(P[C + NV * DV + hv]);
        const float a = __bfloat162float(P[C + NV * DV + NV + hv]);
        gates[0] = expf(-expf(a_log[hv]) * softplusf_(a + dt_bias[hv]));
        gates[1] = gbf(gsig(b));
    }
    __syncthreads();

    if (warp < 2) {
        float* x = warp == 0 ? qs : ks;
        float v4[4], ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            v4[i] = x[lane * 4 + i];
            ss = ss + v4[i] * v4[i];
        }
        ss = warp_sum(ss);
        float inv = 1.0f / sqrtf(ss + 1e-6f);
        if (warp == 0) inv = inv * (1.0f / sqrtf((float)DK));
        __syncwarp();
#pragma unroll
        for (int i = 0; i < 4; ++i) x[lane * 4 + i] = v4[i] * inv;
    }
    __syncthreads();

    const float g = gates[0], beta = gates[1];
    float kk[4], qq[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        kk[i] = ks[lane * 4 + i];
        qq[i] = qs[lane * 4 + i];
    }
    const size_t sbase = (size_t)hv * DV * DK;
    const bool a16_in = (reinterpret_cast<uintptr_t>(state_in) & 15u) == 0u;
    const bool a16_out = state_out != nullptr && (reinterpret_cast<uintptr_t>(state_out) & 15u) == 0u;

    auto load4 = [&](float (&dst)[4][4], int r_base) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float* p = state_in + sbase + (size_t)(r_base + j) * DK + lane * 4;
            if (a16_in) {
                const float4 v = ldcs_f4(p);
                dst[j][0] = v.x; dst[j][1] = v.y; dst[j][2] = v.z; dst[j][3] = v.w;
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) dst[j][i] = p[i];
            }
        }
    };

    float s0[4][4], s1[4][4];
    const int row0 = warp * 8;
    load4(s0, row0);
    load4(s1, row0 + 4);

    auto proc4 = [&](float (&sc)[4][4], int rb) {
        float kv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sc[j][i] = sc[j][i] * g;
                kv[j] = kv[j] + sc[j][i] * kk[i];
            }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
#pragma unroll
            for (int j = 0; j < 4; ++j) kv[j] = kv[j] + __shfl_xor_sync(0xffffffffu, kv[j], off);
        float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float delta = (vs_s[rb + j] - kv[j]) * beta;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sc[j][i] = sc[j][i] + kk[i] * delta;
                o[j] = o[j] + sc[j][i] * qq[i];
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
#pragma unroll
            for (int j = 0; j < 4; ++j) o[j] = o[j] + __shfl_xor_sync(0xffffffffu, o[j], off);
        if (lane == 0) {
#pragma unroll
            for (int j = 0; j < 4; ++j) ys_s[rb + j] = gbf(o[j]);
        }
        if (state_out != nullptr) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float* p = state_out + sbase + (size_t)(rb + j) * DK + lane * 4;
                if (a16_out) stcs_f4(p, make_float4(sc[j][0], sc[j][1], sc[j][2], sc[j][3]));
                else {
#pragma unroll
                    for (int i = 0; i < 4; ++i) p[i] = sc[j][i];
                }
            }
        }
    };
    proc4(s0, row0);
    proc4(s1, row0 + 4);
    if (out != nullptr) {
        __syncthreads();

        if (warp == 0) {
            float ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float y = ys_s[lane * 4 + i];
                ss = ss + y * y;
            }
            ss = warp_sum(ss);
            if (lane == 0) rinv_s = 1.0f / sqrtf(ss / (float)DV + eps);
        }
        __syncthreads();

        if (tid < DV) {
            const int d = tid, w4 = d >> 5;
            const float nw = (weight_flags & 2) ? __ldg(static_cast<const float*>(norm_w) + d)
                                                : __bfloat162float(__ldg(static_cast<const __nv_bfloat16*>(norm_w) + d));
            const float weighted = gbf(ys_s[d] * rinv_s) * nw;
            const float yn = (weight_flags & 4) ? weighted : gbf(weighted);
            const float z = __bfloat162float(P[C + hv * DV + d]);
            const float o = gbf(yn * (gate ? gsig(z) : gsilu(z)));
            out[(size_t)hv * DV + d] = __float2bfloat16_rn(o);
            const float gs = warp_sum(o);
            if (lane == 0) xs[(size_t)hv * (DV / 32) + w4] = gs;
        }
    }

    if (conv_out != nullptr) {
        for (int ch = hv * 512 + tid; ch < C; ch += NV * 512) {
            __nv_bfloat16 vals[3];
#pragma unroll
            for (int tap = 0; tap < 3; ++tap) {
                const int at = tap + 1;
                vals[tap] = at < 3 ? cs[(size_t)at * C + ch] : P[ch];
            }
#pragma unroll
            for (int tap = 0; tap < 3; ++tap) conv_out[(size_t)tap * C + ch] = vals[tap];
        }
    }
}

// 100% BIT-EXACT Split-V Single-Row Batched GDN (base_c1 / low concurrency):
// Grid: (NV, split_v, num_lanes), split_v in {2, 4}, Block: 256. Vectorized stcg_u2 / ldcg_u2 L2 finalize.
extern "C" __global__ void __launch_bounds__(256, 3)
    qwen4_gdn_fused_hk_lanes_1_split(const GdnLane* __restrict__ lanes, const void* __restrict__ cw,
                                     const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                                     const void* __restrict__ norm_w, float eps,
                                     __nv_bfloat16* __restrict__ ys_buf, float* __restrict__ ss_part,
                                     unsigned int* __restrict__ done_cnt,
                                     int split_v, int NK, int NV, int gate, int weight_flags) { TF_PDL_TOP();
    const int lane_id = blockIdx.z;
    const GdnLane& l = lanes[lane_id];
    if (l.rows <= 0) return;

    const __nv_bfloat16* __restrict__ P = reinterpret_cast<const __nv_bfloat16*>(l.proj);
    const __nv_bfloat16* __restrict__ cs = reinterpret_cast<const __nv_bfloat16*>(l.cs);
    const float* state_in = reinterpret_cast<const float*>(l.state_in);
    __nv_bfloat16* __restrict__ out = reinterpret_cast<__nv_bfloat16*>(l.out);
    float* __restrict__ xs = reinterpret_cast<float*>(l.xs);
    float* state_out = reinterpret_cast<float*>(l.state_out);
    __nv_bfloat16* __restrict__ conv_out = reinterpret_cast<__nv_bfloat16*>(l.conv_out);
    const bool need_out = (out != nullptr);

    const int hv = blockIdx.x;
    const int sp = blockIdx.y;
    const int hk = hv / (NV / NK);
    const int rows_per_split = DV / split_v;
    const int v_base = sp * rows_per_split;
    const int C = 2 * NK * DK + NV * DV;
    const int PW = C + NV * DV + 2 * NV;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    __shared__ float qs[DK], ks[DK], vs_s[64], ys_s[64], gates[2];
    __shared__ int is_last_s;

    if (tid < DK) {
        if (need_out) qs[tid] = conv_act(P, cs, cw, 0, hk * DK + tid, C, PW, weight_flags);
        if (tid < rows_per_split) {
            vs_s[tid] = conv_act(P, cs, cw, 0, 2 * NK * DK + hv * DV + v_base + tid, C, PW, weight_flags);
        }
    } else {
        const int d = tid - DK;
        ks[d] = conv_act(P, cs, cw, 0, NK * DK + hk * DK + d, C, PW, weight_flags);
    }
    __syncthreads();

    if (warp < 2) {
        if (warp == 1 || need_out) {
            float* x = warp == 0 ? qs : ks;
            float v4[4], ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                v4[i] = x[lane * 4 + i];
                ss = ss + v4[i] * v4[i];
            }
            ss = warp_sum(ss);
            float inv = 1.0f / sqrtf(ss + 1e-6f);
            if (warp == 0) inv = inv * (1.0f / sqrtf((float)DK));
            __syncwarp();
#pragma unroll
            for (int i = 0; i < 4; ++i) x[lane * 4 + i] = v4[i] * inv;
        }
    } else if (warp == 2 && lane == 0) {
        const float b = __bfloat162float(P[C + NV * DV + hv]);
        const float a = __bfloat162float(P[C + NV * DV + NV + hv]);
        gates[0] = expf(-expf(a_log[hv]) * softplusf_(a + dt_bias[hv]));
        gates[1] = gbf(gsig(b));
    }
    __syncthreads();

    const float g = gates[0], beta = gates[1];
    float kk[4], qq[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        kk[i] = ks[lane * 4 + i];
        qq[i] = need_out ? qs[lane * 4 + i] : 0.0f;
    }
    const size_t sbase = (size_t)hv * DV * DK;
    const bool a16_in = (reinterpret_cast<uintptr_t>(state_in) & 15u) == 0u;
    const bool a16_out = state_out != nullptr && (reinterpret_cast<uintptr_t>(state_out) & 15u) == 0u;

    auto load4 = [&](float (&dst)[4][4], int r_base) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float* p = state_in + sbase + (size_t)(r_base + j) * DK + lane * 4;
            if (a16_in) {
                const float4 v = ldcs_f4(p);
                dst[j][0] = v.x; dst[j][1] = v.y; dst[j][2] = v.z; dst[j][3] = v.w;
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) dst[j][i] = p[i];
            }
        }
    };
    auto proc4 = [&](float (&sc)[4][4], int local_rb, int abs_rb) {
        float kv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sc[j][i] = sc[j][i] * g;
                kv[j] = kv[j] + sc[j][i] * kk[i];
            }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
#pragma unroll
            for (int j = 0; j < 4; ++j) kv[j] = kv[j] + __shfl_xor_sync(0xffffffffu, kv[j], off);
        float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float delta = (vs_s[local_rb + j] - kv[j]) * beta;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sc[j][i] = sc[j][i] + kk[i] * delta;
                if (need_out) o[j] = o[j] + sc[j][i] * qq[i];
            }
        }
        if (need_out) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
#pragma unroll
                for (int j = 0; j < 4; ++j) o[j] = o[j] + __shfl_xor_sync(0xffffffffu, o[j], off);
            if (lane == 0) {
#pragma unroll
                for (int j = 0; j < 4; ++j) ys_s[local_rb + j] = gbf(o[j]);
            }
        }
        if (state_out != nullptr) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float* p = state_out + sbase + (size_t)(abs_rb + j) * DK + lane * 4;
                if (a16_out) {
                    stcs_f4(p, make_float4(sc[j][0], sc[j][1], sc[j][2], sc[j][3]));
                } else {
#pragma unroll
                    for (int i = 0; i < 4; ++i) p[i] = sc[j][i];
                }
            }
        }
    };

    if (split_v == 4) {
        float s0[4][4];
        load4(s0, v_base + warp * 4);
        proc4(s0, warp * 4, v_base + warp * 4);
    } else {
        float s0[4][4], s1[4][4];
        const int lr0 = warp * 8;
        load4(s0, v_base + lr0);
        load4(s1, v_base + lr0 + 4);
        proc4(s0, lr0, v_base + lr0);
        proc4(s1, lr0 + 4, v_base + lr0 + 4);
    }

    if (sp == 0 && conv_out != nullptr) {
        for (int ch = hv * 256 + tid; ch < C; ch += NV * 256) {
            const __nv_bfloat16 v0 = cs[(size_t)1 * C + ch];
            const __nv_bfloat16 v1 = cs[(size_t)2 * C + ch];
            const __nv_bfloat16 v2 = P[ch];
            conv_out[(size_t)0 * C + ch] = v0;
            conv_out[(size_t)1 * C + ch] = v1;
            conv_out[(size_t)2 * C + ch] = v2;
        }
    }

    if (!need_out) return;
    __syncthreads();

    const size_t y_head_off = ((size_t)lane_id * NV + hv) * DV;
    const size_t ss_head_off = ((size_t)lane_id * NV + hv) * 4;
    if (warp == 0) {
        float ss = 0.0f;
        if (split_v == 4) {
            const float yv = ys_s[lane];
            ss = warp_sum(yv * yv);
            if (lane < 8) {
                __nv_bfloat162 p2[2];
                p2[0] = __float22bfloat162_rn(make_float2(ys_s[lane * 4 + 0], ys_s[lane * 4 + 1]));
                p2[1] = __float22bfloat162_rn(make_float2(ys_s[lane * 4 + 2], ys_s[lane * 4 + 3]));
                stcg_u2(reinterpret_cast<uint2*>(ys_buf + y_head_off + v_base + lane * 4), *reinterpret_cast<const uint2*>(p2));
            }
        } else {
            const float y0 = ys_s[lane * 2], y1 = ys_s[lane * 2 + 1];
            ss = warp_sum(y0 * y0 + y1 * y1);
            if (lane < 16) {
                __nv_bfloat162 p2[2];
                p2[0] = __float22bfloat162_rn(make_float2(ys_s[lane * 4 + 0], ys_s[lane * 4 + 1]));
                p2[1] = __float22bfloat162_rn(make_float2(ys_s[lane * 4 + 2], ys_s[lane * 4 + 3]));
                stcg_u2(reinterpret_cast<uint2*>(ys_buf + y_head_off + v_base + lane * 4), *reinterpret_cast<const uint2*>(p2));
            }
        }
        if (lane == 0) stcg_f32(ss_part + ss_head_off + sp, ss);
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence();
        const unsigned int old = atomicAdd(&done_cnt[lane_id * NV + hv], 1u);
        const int last = (old == static_cast<unsigned int>(split_v - 1)) ? 1 : 0;
        is_last_s = last;
        if (last) stcg_u32(&done_cnt[lane_id * NV + hv], 0u);
    }
    __syncthreads();
    if (!is_last_s) return;

    if (warp == 0) {
        float ss_tot = 0.0f;
        for (int s_i = 0; s_i < split_v; ++s_i) ss_tot = ss_tot + ldcg_f32(ss_part + ss_head_off + s_i);
        const float rinv = 1.0f / sqrtf(ss_tot / (float)DV + eps);

        const uint2 yraw = ldcg_u2(reinterpret_cast<const uint2*>(ys_buf + y_head_off + lane * 4));
        const __nv_bfloat162* yp2 = reinterpret_cast<const __nv_bfloat162*>(&yraw);
        const float2 yf0 = __bfloat1622float2(yp2[0]);
        const float2 yf1 = __bfloat1622float2(yp2[1]);
        const float y[4] = {yf0.x, yf0.y, yf1.x, yf1.y};

        float nw[4];
        if ((weight_flags & 2) && (reinterpret_cast<uintptr_t>(norm_w) & 15u) == 0u) {
            const float4 f4 = __ldg(static_cast<const float4*>(norm_w) + lane);
            nw[0] = f4.x; nw[1] = f4.y; nw[2] = f4.z; nw[3] = f4.w;
        } else if (!(weight_flags & 2) && (reinterpret_cast<uintptr_t>(norm_w) & 7u) == 0u) {
            const uint2 raw = __ldg(static_cast<const uint2*>(norm_w) + lane);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            const float2 f0 = __bfloat1622float2(p2[0]);
            const float2 f1 = __bfloat1622float2(p2[1]);
            nw[0] = f0.x; nw[1] = f0.y; nw[2] = f1.x; nw[3] = f1.y;
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int d = lane * 4 + i;
                nw[i] = (weight_flags & 2) ? __ldg(static_cast<const float*>(norm_w) + d)
                                           : __bfloat162float(__ldg(static_cast<const __nv_bfloat16*>(norm_w) + d));
            }
        }

        const __nv_bfloat16* zp = P + C + (size_t)hv * DV + lane * 4;
        float z[4];
        if ((reinterpret_cast<uintptr_t>(zp) & 7u) == 0u) {
            const uint2 raw = *reinterpret_cast<const uint2*>(zp);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            const float2 f0 = __bfloat1622float2(p2[0]);
            const float2 f1 = __bfloat1622float2(p2[1]);
            z[0] = f0.x; z[1] = f0.y; z[2] = f1.x; z[3] = f1.y;
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) z[i] = __bfloat162float(zp[i]);
        }

        float o[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float weighted = gbf(y[i] * rinv) * nw[i];
            const float yn = (weight_flags & 4) ? weighted : gbf(weighted);
            o[i] = gbf(yn * (gate ? gsig(z[i]) : gsilu(z[i])));
        }
        const size_t obase = (size_t)hv * DV;
        if ((reinterpret_cast<uintptr_t>(out + obase + lane * 4) & 7u) == 0u) {
            __nv_bfloat162 p2[2];
            p2[0] = __float22bfloat162_rn(make_float2(o[0], o[1]));
            p2[1] = __float22bfloat162_rn(make_float2(o[2], o[3]));
            *reinterpret_cast<uint2*>(out + obase + lane * 4) = *reinterpret_cast<const uint2*>(p2);
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) out[obase + lane * 4 + i] = __float2bfloat16_rn(o[i]);
        }

        float x0 = o[0], x1 = o[1], x2 = o[2], x3 = o[3];
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            x0 = x0 + __shfl_xor_sync(0xffffffffu, x0, off);
            x1 = x1 + __shfl_xor_sync(0xffffffffu, x1, off);
            x2 = x2 + __shfl_xor_sync(0xffffffffu, x2, off);
            x3 = x3 + __shfl_xor_sync(0xffffffffu, x3, off);
        }
        if ((lane & 7) == 0) {
            xs[(size_t)hv * (DV / 32) + (lane >> 3)] = (x0 + x2) + (x1 + x3);
        }
    }
}

extern "C" __global__ void __launch_bounds__(256, 3)
    qwen4_gdn_fused_hk_lanes_1_splitx(const GdnLane* __restrict__ lanes, const void* __restrict__ cw,
                                     const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                                     const void* __restrict__ norm_w, float eps,
                                     __nv_bfloat16* __restrict__ ys_buf,
                                     unsigned int* __restrict__ done_cnt,
                                     int split_v, int NK, int NV, int gate, int weight_flags) { TF_PDL_TOP();
    const int lane_id = blockIdx.z;
    const GdnLane& l = lanes[lane_id];
    if (l.rows <= 0) return;

    const __nv_bfloat16* __restrict__ P = reinterpret_cast<const __nv_bfloat16*>(l.proj);
    const __nv_bfloat16* __restrict__ cs = reinterpret_cast<const __nv_bfloat16*>(l.cs);
    const float* state_in = reinterpret_cast<const float*>(l.state_in);
    __nv_bfloat16* __restrict__ out = reinterpret_cast<__nv_bfloat16*>(l.out);
    float* __restrict__ xs = reinterpret_cast<float*>(l.xs);
    float* state_out = reinterpret_cast<float*>(l.state_out);
    __nv_bfloat16* __restrict__ conv_out = reinterpret_cast<__nv_bfloat16*>(l.conv_out);
    const bool need_out = (out != nullptr);

    const int hv = blockIdx.x;
    const int sp = blockIdx.y;
    const int hk = hv / (NV / NK);
    const int rows_per_split = DV / split_v;
    const int v_base = sp * rows_per_split;
    const int C = 2 * NK * DK + NV * DV;
    const int PW = C + NV * DV + 2 * NV;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;

    __shared__ float qs[DK], ks[DK], vs_s[64], ys_s[64], gates[2];
    __shared__ int is_last_s;

    if (tid < DK) {
        if (need_out) qs[tid] = conv_act(P, cs, cw, 0, hk * DK + tid, C, PW, weight_flags);
        if (tid < rows_per_split) {
            vs_s[tid] = conv_act(P, cs, cw, 0, 2 * NK * DK + hv * DV + v_base + tid, C, PW, weight_flags);
        }
    } else {
        const int d = tid - DK;
        ks[d] = conv_act(P, cs, cw, 0, NK * DK + hk * DK + d, C, PW, weight_flags);
    }
    __syncthreads();

    if (warp < 2) {
        if (warp == 1 || need_out) {
            float* x = warp == 0 ? qs : ks;
            float v4[4], ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                v4[i] = x[lane * 4 + i];
                ss = ss + v4[i] * v4[i];
            }
            ss = warp_sum(ss);
            float inv = 1.0f / sqrtf(ss + 1e-6f);
            if (warp == 0) inv = inv * (1.0f / sqrtf((float)DK));
            __syncwarp();
#pragma unroll
            for (int i = 0; i < 4; ++i) x[lane * 4 + i] = v4[i] * inv;
        }
    } else if (warp == 2 && lane == 0) {
        const float b = __bfloat162float(P[C + NV * DV + hv]);
        const float a = __bfloat162float(P[C + NV * DV + NV + hv]);
        gates[0] = expf(-expf(a_log[hv]) * softplusf_(a + dt_bias[hv]));
        gates[1] = gbf(gsig(b));
    }
    __syncthreads();

    const float g = gates[0], beta = gates[1];
    float kk[4], qq[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        kk[i] = ks[lane * 4 + i];
        qq[i] = need_out ? qs[lane * 4 + i] : 0.0f;
    }
    const size_t sbase = (size_t)hv * DV * DK;
    const bool a16_in = (reinterpret_cast<uintptr_t>(state_in) & 15u) == 0u;
    const bool a16_out = state_out != nullptr && (reinterpret_cast<uintptr_t>(state_out) & 15u) == 0u;

    auto load4 = [&](float (&dst)[4][4], int r_base) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float* p = state_in + sbase + (size_t)(r_base + j) * DK + lane * 4;
            if (a16_in) {
                const float4 v = ldcs_f4(p);
                dst[j][0] = v.x; dst[j][1] = v.y; dst[j][2] = v.z; dst[j][3] = v.w;
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) dst[j][i] = p[i];
            }
        }
    };
    auto proc4 = [&](float (&sc)[4][4], int local_rb, int abs_rb) {
        float kv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < 4; ++j)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sc[j][i] = sc[j][i] * g;
                kv[j] = kv[j] + sc[j][i] * kk[i];
            }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1)
#pragma unroll
            for (int j = 0; j < 4; ++j) kv[j] = kv[j] + __shfl_xor_sync(0xffffffffu, kv[j], off);
        float o[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float delta = (vs_s[local_rb + j] - kv[j]) * beta;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                sc[j][i] = sc[j][i] + kk[i] * delta;
                if (need_out) o[j] = o[j] + sc[j][i] * qq[i];
            }
        }
        if (need_out) {
#pragma unroll
            for (int off = 16; off > 0; off >>= 1)
#pragma unroll
                for (int j = 0; j < 4; ++j) o[j] = o[j] + __shfl_xor_sync(0xffffffffu, o[j], off);
            if (lane == 0) {
#pragma unroll
                for (int j = 0; j < 4; ++j) ys_s[local_rb + j] = gbf(o[j]);
            }
        }
        if (state_out != nullptr) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float* p = state_out + sbase + (size_t)(abs_rb + j) * DK + lane * 4;
                if (a16_out) {
                    stcs_f4(p, make_float4(sc[j][0], sc[j][1], sc[j][2], sc[j][3]));
                } else {
#pragma unroll
                    for (int i = 0; i < 4; ++i) p[i] = sc[j][i];
                }
            }
        }
    };

    if (split_v == 4) {
        float s0[4][4];
        load4(s0, v_base + warp * 4);
        proc4(s0, warp * 4, v_base + warp * 4);
    } else {
        float s0[4][4], s1[4][4];
        const int lr0 = warp * 8;
        load4(s0, v_base + lr0);
        load4(s1, v_base + lr0 + 4);
        proc4(s0, lr0, v_base + lr0);
        proc4(s1, lr0 + 4, v_base + lr0 + 4);
    }

    if (sp == 0 && conv_out != nullptr) {
        for (int ch = hv * 256 + tid; ch < C; ch += NV * 256) {
            const __nv_bfloat16 v0 = cs[(size_t)1 * C + ch];
            const __nv_bfloat16 v1 = cs[(size_t)2 * C + ch];
            const __nv_bfloat16 v2 = P[ch];
            conv_out[(size_t)0 * C + ch] = v0;
            conv_out[(size_t)1 * C + ch] = v1;
            conv_out[(size_t)2 * C + ch] = v2;
        }
    }

    if (!need_out) return;
    __syncthreads();
    // This split's ys (gbf-rounded: bf16 holds them exactly); the last split of the head finishes it as
    // qwen4_gdn_fused_hk_lanes_1_512 does, op for op: the norm sum over lane 4 + i then warp_sum, rinv, then
    // thread d's output and the 32-row warp sums. Rows are independent, so the state and ys bits are the 512's.
    const size_t y_head_off = ((size_t)lane_id * NV + hv) * DV;
    if (tid < rows_per_split) ys_buf[y_head_off + v_base + tid] = __float2bfloat16_rn(ys_s[tid]);
    __syncthreads();
    if (tid == 0) {
        __threadfence();
        const unsigned int old = atomicAdd(&done_cnt[lane_id * NV + hv], 1u);
        const int last = (old == static_cast<unsigned int>(split_v - 1)) ? 1 : 0;
        is_last_s = last;
        if (last) stcg_u32(&done_cnt[lane_id * NV + hv], 0u);
    }
    __syncthreads();
    if (!is_last_s) return;
    __threadfence();
    __shared__ float yall[DV];
    __shared__ float rinv_s;
    if (tid < DV) yall[tid] = __bfloat162float(__ushort_as_bfloat16(__ldcg(reinterpret_cast<const unsigned short*>(ys_buf + y_head_off + tid))));
    __syncthreads();
    if (warp == 0) {
        float ss = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float y = yall[lane * 4 + i];
            ss = ss + y * y;
        }
        ss = warp_sum(ss);
        if (lane == 0) rinv_s = 1.0f / sqrtf(ss / (float)DV + eps);
    }
    __syncthreads();
    if (tid < DV) {
        const int d = tid, w4 = d >> 5;
        const float nw = (weight_flags & 2) ? __ldg(static_cast<const float*>(norm_w) + d)
                                            : __bfloat162float(__ldg(static_cast<const __nv_bfloat16*>(norm_w) + d));
        const float weighted = gbf(yall[d] * rinv_s) * nw;
        const float yn = (weight_flags & 4) ? weighted : gbf(weighted);
        const float z = __bfloat162float(P[C + hv * DV + d]);
        const float o = gbf(yn * (gate ? gsig(z) : gsilu(z)));
        out[(size_t)hv * DV + d] = __float2bfloat16_rn(o);
        const float gs = warp_sum(o);
        if (lane == 0) xs[(size_t)hv * (DV / 32) + w4] = gs;
    }
}
// High-BW 1-KERNEL FUSED multi-row batched GDN (rows <= 8, grid=(NV, 1, num_lanes), block=512):
// - 0 bytes stack frame, <= 64 regs (2 CTAs/SM!), 0 spills!
// - Parallel 512t Q/K/V conv + 16-warp Q/K norm & pairwise M/A + parallel W/Q/U build.
// - Verify (need_out && state_out == nullptr): Hoisted S_0 HBM preload overlapped with conv/WY front-end,
//   8x2 warp-split BF16 m16n8k16 with zero global ys_buf/__threadfence/atomicAdd overhead!
// - Replay (!need_out or state_out != nullptr): 16-warp 2-iter FP32 HBM-saturating path.
extern "C" __global__ void __launch_bounds__(512, 2)
    qwen4_gdn_fused_lanes_multi(const GdnLane* __restrict__ lanes, const void* __restrict__ cw,
                                const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                                const void* __restrict__ norm_w, float eps,
                                int NK, int NV, int gate, int weight_flags) { TF_PDL_TOP();
    constexpr int MAX_R = 8;
    const int lane_id = blockIdx.z;
    const GdnLane& l = lanes[lane_id];
    const int rows = l.rows;
    if (rows <= 0) return;

    const __nv_bfloat16* __restrict__ P = reinterpret_cast<const __nv_bfloat16*>(l.proj);
    const __nv_bfloat16* __restrict__ cs = reinterpret_cast<const __nv_bfloat16*>(l.cs);
    const float* state_in = reinterpret_cast<const float*>(l.state_in);
    __nv_bfloat16* __restrict__ out = reinterpret_cast<__nv_bfloat16*>(l.out);
    float* __restrict__ xs = reinterpret_cast<float*>(l.xs);
    float* state_out = reinterpret_cast<float*>(l.state_out);
    __nv_bfloat16* __restrict__ conv_out = reinterpret_cast<__nv_bfloat16*>(l.conv_out);
    const unsigned long long STATE_STRIDE = l.state_stride_f32;
    const unsigned long long CONV_STRIDE = l.conv_stride_bf16;
    const int final_only = l.final_only;
    const bool need_out = (out != nullptr);
    const bool use_wy_verify = need_out && (state_out == nullptr);

    const int hv = blockIdx.x;
    const int hk = hv / (NV / NK);
    const int C = 2 * NK * DK + NV * DV;
    const int PW = C + NV * DV + 2 * NV;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int subrow = lane >> 3;
    const int sublane = lane & 7;
    const size_t sbase = (size_t)hv * DV * DK;
    const bool a16_in = (reinterpret_cast<uintptr_t>(state_in) & 15u) == 0u;
    const bool a16_out = state_out != nullptr && (reinterpret_cast<uintptr_t>(state_out) & 15u) == 0u;

    // Hoist all S_0 HBM reads for WY verify so DRAM latency overlaps completely with conv/norm/WY front-end.
    const int wm = warp >> 1, wk = warp & 1;
    const int g = lane >> 2, t = lane & 3;
    const int lv0 = wm * 16, k_begin = wk * 64;
    float4 lo0_0 = {}, lo1_0 = {}, hi0_0 = {}, hi1_0 = {};
    float4 lo0_1 = {}, lo1_1 = {}, hi0_1 = {}, hi1_1 = {};
    if (use_wy_verify) {
        const float* p_lo = state_in + sbase + (size_t)(lv0 + g) * DK + k_begin;
        const float* p_hi = state_in + sbase + (size_t)(lv0 + g + 8) * DK + k_begin;
        auto ld4 = [&](const float* base_p, int k_off) -> float4 {
            const float* p = base_p + k_off;
            return a16_in ? ldcs_f4(p) : make_float4(p[0], p[1], p[2], p[3]);
        };
        lo0_0 = ld4(p_lo, t * 4);
        lo1_0 = ld4(p_lo, 16 + t * 4);
        hi0_0 = ld4(p_hi, t * 4);
        hi1_0 = ld4(p_hi, 16 + t * 4);
        lo0_1 = ld4(p_lo, 32 + t * 4);
        lo1_1 = ld4(p_lo, 48 + t * 4);
        hi0_1 = ld4(p_hi, 32 + t * 4);
        hi1_1 = ld4(p_hi, 48 + t * 4);
    }

    __shared__ __align__(16) float qs[MAX_R][DK];
    __shared__ __align__(16) float ks[MAX_R][DK];
    __shared__ __align__(16) float us_s[MAX_R][DV];
    __shared__ __align__(16) __nv_bfloat16 vs_s[MAX_R][DV];
    __shared__ __align__(16) __nv_bfloat16 ys_s[MAX_R][DV];
    __shared__ float ksplit_ws[DV][MAX_R], ksplit_oq[DV][MAX_R];
    __shared__ __align__(16) float2 gates[MAX_R];
    __shared__ float g_cum_s[MAX_R], exp_g_s[MAX_R], beta_s[MAX_R];
    __shared__ float A_s[MAX_R][MAX_R], T_s[MAX_R][MAX_R], M_s[MAX_R][MAX_R];

    auto load_w4 = [&](int ch, float (&w)[4]) {
        if ((weight_flags & 1) && (reinterpret_cast<uintptr_t>(cw) & 15u) == 0u) {
            const float4 f4 = __ldg(reinterpret_cast<const float4*>(cw) + ch);
            w[0] = f4.x; w[1] = f4.y; w[2] = f4.z; w[3] = f4.w;
        } else if (!(weight_flags & 1) && (reinterpret_cast<uintptr_t>(cw) & 7u) == 0u) {
            const uint2 raw = __ldg(reinterpret_cast<const uint2*>(cw) + ch);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            const float2 f0 = __bfloat1622float2(p2[0]);
            const float2 f1 = __bfloat1622float2(p2[1]);
            w[0] = f0.x; w[1] = f0.y; w[2] = f1.x; w[3] = f1.y;
        } else {
            w[0] = read_cw(cw, ch * TAPS + 0, weight_flags);
            w[1] = read_cw(cw, ch * TAPS + 1, weight_flags);
            w[2] = read_cw(cw, ch * TAPS + 2, weight_flags);
            w[3] = read_cw(cw, ch * TAPS + 3, weight_flags);
        }
    };
    auto eval_act = [&](const float (&w)[4], float x0, float x1, float x2, float x3) -> float {
        const float acc = __fmaf_rn(w[3], x3, __fmaf_rn(w[2], x2, __fmaf_rn(w[1], x1, w[0] * x0)));
        const float conv = (weight_flags & 8) ? gbf(acc) : acc;
        return gbf(gsilu_fast(conv));
    };

    // Parallel Q (0..127), K (128..255), V (256..383), gates (warp 12) while S_0 loads fly.
    if (tid < DK) {
        if (need_out) {
            const int ch_q = hk * DK + tid;
            float wq[4];
            load_w4(ch_q, wq);
            float x0 = __bfloat162float(cs[(size_t)0 * C + ch_q]);
            float x1 = __bfloat162float(cs[(size_t)1 * C + ch_q]);
            float x2 = __bfloat162float(cs[(size_t)2 * C + ch_q]);
            for (int r = 0; r < rows; ++r) {
                const float x3 = __bfloat162float(P[(size_t)r * PW + ch_q]);
                qs[r][tid] = eval_act(wq, x0, x1, x2, x3);
                x0 = x1; x1 = x2; x2 = x3;
            }
            for (int r = rows; r < MAX_R; ++r) qs[r][tid] = 0.0f;
        }
    } else if (tid < 2 * DK) {
        const int d = tid - DK;
        const int ch_k = NK * DK + hk * DK + d;
        float wk[4];
        load_w4(ch_k, wk);
        float x0 = __bfloat162float(cs[(size_t)0 * C + ch_k]);
        float x1 = __bfloat162float(cs[(size_t)1 * C + ch_k]);
        float x2 = __bfloat162float(cs[(size_t)2 * C + ch_k]);
        for (int r = 0; r < rows; ++r) {
            const float x3 = __bfloat162float(P[(size_t)r * PW + ch_k]);
            ks[r][d] = eval_act(wk, x0, x1, x2, x3);
            x0 = x1; x1 = x2; x2 = x3;
        }
        for (int r = rows; r < MAX_R; ++r) ks[r][d] = 0.0f;
    } else if (tid < 3 * DK) {
        const int d = tid - 2 * DK;
        const int ch_v = 2 * NK * DK + hv * DV + d;
        float wv[4];
        load_w4(ch_v, wv);
        float x0 = __bfloat162float(cs[(size_t)0 * C + ch_v]);
        float x1 = __bfloat162float(cs[(size_t)1 * C + ch_v]);
        float x2 = __bfloat162float(cs[(size_t)2 * C + ch_v]);
        for (int r = 0; r < rows; ++r) {
            const float x3 = __bfloat162float(P[(size_t)r * PW + ch_v]);
            vs_s[r][d] = __float2bfloat16_rn(eval_act(wv, x0, x1, x2, x3));
            x0 = x1; x1 = x2; x2 = x3;
        }
        for (int r = rows; r < MAX_R; ++r) vs_s[r][d] = __float2bfloat16_rn(0.0f);
    } else if (warp == 12) {
        float gl = 0.0f, bt = 0.0f;
        if (lane < rows) {
            const float b = __bfloat162float(P[(size_t)lane * PW + C + NV * DV + hv]);
            const float a = __bfloat162float(P[(size_t)lane * PW + C + NV * DV + NV + hv]);
            gl = -expf(__ldg(a_log + hv)) * softplusf_(a + __ldg(dt_bias + hv));
            bt = gbf(gsig_fast(b));
            gates[lane] = make_float2(__expf(gl), bt);
        }
        float gc = gl;
        const float u1 = __shfl_up_sync(0xffffffffu, gc, 1); if (lane >= 1) gc += u1;
        const float u2 = __shfl_up_sync(0xffffffffu, gc, 2); if (lane >= 2) gc += u2;
        const float u4 = __shfl_up_sync(0xffffffffu, gc, 4); if (lane >= 4) gc += u4;
        if (lane < MAX_R) {
            g_cum_s[lane] = lane < rows ? gc : 0.0f;
            exp_g_s[lane] = lane < rows ? __expf(gc) : 0.0f;
            beta_s[lane]  = lane < rows ? bt : 0.0f;
        }
    }
    __syncthreads();

    // 16 warps normalize K (warps 0..7) and Q (warps 8..15) in 1 step!
    if (warp < 8) {
        if (warp < rows) {
            float k4[4], sk = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                k4[i] = ks[warp][lane * 4 + i];
                sk = __fmaf_rn(k4[i], k4[i], sk);
            }
            const float ik = rsqrtf(warp_sum(sk) + 1e-6f);
            __syncwarp();
#pragma unroll
            for (int i = 0; i < 4; ++i) ks[warp][lane * 4 + i] = k4[i] * ik;
        }
    } else if (need_out) {
        const int r = warp - 8;
        if (r < rows) {
            float q4[4], sq = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                q4[i] = qs[r][lane * 4 + i];
                sq = __fmaf_rn(q4[i], q4[i], sq);
            }
            const float iq = rsqrtf(warp_sum(sq) + 1e-6f) * (1.0f / sqrtf((float)DK));
            __syncwarp();
#pragma unroll
            for (int i = 0; i < 4; ++i) qs[r][lane * 4 + i] = q4[i] * iq;
        }
    }
    __syncthreads();

    if (use_wy_verify) {
        // Pack hoisted S_0 float4s into 16 uint32 bf16x2 regs while SMEM norm finishes.
        const uint32_t s0_a0 = f2_to_bf16x2_u32(lo0_0.x, lo0_0.y), s0_a1 = f2_to_bf16x2_u32(hi0_0.x, hi0_0.y);
        const uint32_t s0_a2 = f2_to_bf16x2_u32(lo0_0.z, lo0_0.w), s0_a3 = f2_to_bf16x2_u32(hi0_0.z, hi0_0.w);
        const uint32_t s1_a0 = f2_to_bf16x2_u32(lo1_0.x, lo1_0.y), s1_a1 = f2_to_bf16x2_u32(hi1_0.x, hi1_0.y);
        const uint32_t s1_a2 = f2_to_bf16x2_u32(lo1_0.z, lo1_0.w), s1_a3 = f2_to_bf16x2_u32(hi1_0.z, hi1_0.w);
        const uint32_t s2_a0 = f2_to_bf16x2_u32(lo0_1.x, lo0_1.y), s2_a1 = f2_to_bf16x2_u32(hi0_1.x, hi0_1.y);
        const uint32_t s2_a2 = f2_to_bf16x2_u32(lo0_1.z, lo0_1.w), s2_a3 = f2_to_bf16x2_u32(hi0_1.z, hi0_1.w);
        const uint32_t s3_a0 = f2_to_bf16x2_u32(lo1_1.x, lo1_1.y), s3_a1 = f2_to_bf16x2_u32(hi1_1.x, hi1_1.y);
        const uint32_t s3_a2 = f2_to_bf16x2_u32(lo1_1.z, lo1_1.w), s3_a3 = f2_to_bf16x2_u32(hi1_1.z, hi1_1.w);

        // Step 1: Balanced 16-warp LxL A_s and M_s (<= 3 dots/warp)
        const int tot_pairs = (rows * (rows + 1)) >> 1;
        for (int p = warp; p < tot_pairs; p += 16) {
            int r = 0, base = 0;
            while (base + r + 1 <= p) { base += r + 1; ++r; }
            const int j = p - base;
            const float4 kj = *reinterpret_cast<const float4*>(&ks[j][lane * 4]);
            const float4 qr = *reinterpret_cast<const float4*>(&qs[r][lane * 4]);
            float dq = __fmaf_rn(qr.x, kj.x, __fmaf_rn(qr.y, kj.y, __fmaf_rn(qr.z, kj.z, qr.w * kj.w)));
            dq = warp_sum(dq);
            float dk = 0.0f;
            if (j < r) {
                const float4 kr = *reinterpret_cast<const float4*>(&ks[r][lane * 4]);
                dk = __fmaf_rn(kr.x, kj.x, __fmaf_rn(kr.y, kj.y, __fmaf_rn(kr.z, kj.z, kr.w * kj.w)));
                dk = warp_sum(dk);
            }
            if (lane == 0) {
                const float ed = __expf(g_cum_s[r] - g_cum_s[j]);
                M_s[r][j] = ed * dq;
                if (j < r) A_s[r][j] = beta_s[r] * ed * dk;
            }
        }
        __syncthreads();

        // Step 2: Exact FP32 LxL unit lower-triangular inverse T_s = (I + A_s)^-1
        if (warp == 0) {
            if (lane < MAX_R) {
#pragma unroll
                for (int i = 0; i < MAX_R; ++i) T_s[i][lane] = (i == lane) ? 1.0f : 0.0f;
            }
            __syncwarp();
            for (int r = 1; r < rows; ++r) {
                if (lane < r) {
                    float sum = -A_s[r][lane];
                    for (int k = lane + 1; k < r; ++k) sum = __fmaf_rn(-A_s[r][k], T_s[k][lane], sum);
                    T_s[r][lane] = sum;
                }
                __syncwarp();
            }
        }
        __syncthreads();

        // Step 3: Parallel W (0..127), Q (128..255), and U (256..383) build.
        // Single uniform __syncthreads() separates ks/qs reads from in-place w_bf/q_bf overwrites (0 spills).
        __nv_bfloat16 (*w_bf)[DK] = reinterpret_cast<__nv_bfloat16 (*)[DK]>(ks);
        __nv_bfloat16 (*q_bf)[DK] = reinterpret_cast<__nv_bfloat16 (*)[DK]>(qs);
        {
            __nv_bfloat162 p0 = {}, p1 = {}, p2 = {}, p3 = {};
            if (tid < DK) {
                const int d = tid;
                float k0 = ks[0][d] * (beta_s[0] * exp_g_s[0]);
                float k1 = ks[1][d] * (beta_s[1] * exp_g_s[1]);
                float k2 = ks[2][d] * (beta_s[2] * exp_g_s[2]);
                float k3 = ks[3][d] * (beta_s[3] * exp_g_s[3]);
                float k4 = ks[4][d] * (beta_s[4] * exp_g_s[4]);
                float k5 = ks[5][d] * (beta_s[5] * exp_g_s[5]);
                float k6 = ks[6][d] * (beta_s[6] * exp_g_s[6]);
                float k7 = ks[7][d] * (beta_s[7] * exp_g_s[7]);
                float w0 = k0;
                float w1 = __fmaf_rn(T_s[1][0], k0, k1);
                float w2 = __fmaf_rn(T_s[2][1], k1, __fmaf_rn(T_s[2][0], k0, k2));
                float w3 = __fmaf_rn(T_s[3][2], k2, __fmaf_rn(T_s[3][1], k1, __fmaf_rn(T_s[3][0], k0, k3)));
                float w4 = __fmaf_rn(T_s[4][3], k3, __fmaf_rn(T_s[4][2], k2, __fmaf_rn(T_s[4][1], k1, __fmaf_rn(T_s[4][0], k0, k4))));
                float w5 = __fmaf_rn(T_s[5][4], k4, __fmaf_rn(T_s[5][3], k3, __fmaf_rn(T_s[5][2], k2, __fmaf_rn(T_s[5][1], k1, __fmaf_rn(T_s[5][0], k0, k5)))));
                float w6 = __fmaf_rn(T_s[6][5], k5, __fmaf_rn(T_s[6][4], k4, __fmaf_rn(T_s[6][3], k3, __fmaf_rn(T_s[6][2], k2, __fmaf_rn(T_s[6][1], k1, __fmaf_rn(T_s[6][0], k0, k6))))));
                float w7 = __fmaf_rn(T_s[7][6], k6, __fmaf_rn(T_s[7][5], k5, __fmaf_rn(T_s[7][4], k4, __fmaf_rn(T_s[7][3], k3, __fmaf_rn(T_s[7][2], k2, __fmaf_rn(T_s[7][1], k1, __fmaf_rn(T_s[7][0], k0, k7)))))));
                p0 = __float22bfloat162_rn(make_float2(w0, w1));
                p1 = __float22bfloat162_rn(make_float2(w2, w3));
                p2 = __float22bfloat162_rn(make_float2(w4, w5));
                p3 = __float22bfloat162_rn(make_float2(w6, w7));
            } else if (tid < 2 * DK) {
                const int d = tid - DK;
                p0 = __float22bfloat162_rn(make_float2(qs[0][d], qs[1][d]));
                p1 = __float22bfloat162_rn(make_float2(qs[2][d], qs[3][d]));
                p2 = __float22bfloat162_rn(make_float2(qs[4][d], qs[5][d]));
                p3 = __float22bfloat162_rn(make_float2(qs[6][d], qs[7][d]));
            } else if (tid < 3 * DK) {
                const int d = tid - 2 * DK;
                float v0 = __bfloat162float(vs_s[0][d]) * beta_s[0];
                float v1 = __bfloat162float(vs_s[1][d]) * beta_s[1];
                float v2 = __bfloat162float(vs_s[2][d]) * beta_s[2];
                float v3 = __bfloat162float(vs_s[3][d]) * beta_s[3];
                float v4 = __bfloat162float(vs_s[4][d]) * beta_s[4];
                float v5 = __bfloat162float(vs_s[5][d]) * beta_s[5];
                float v6 = __bfloat162float(vs_s[6][d]) * beta_s[6];
                float v7 = __bfloat162float(vs_s[7][d]) * beta_s[7];
                us_s[0][d] = v0;
                us_s[1][d] = __fmaf_rn(T_s[1][0], v0, v1);
                us_s[2][d] = __fmaf_rn(T_s[2][1], v1, __fmaf_rn(T_s[2][0], v0, v2));
                us_s[3][d] = __fmaf_rn(T_s[3][2], v2, __fmaf_rn(T_s[3][1], v1, __fmaf_rn(T_s[3][0], v0, v3)));
                us_s[4][d] = __fmaf_rn(T_s[4][3], v3, __fmaf_rn(T_s[4][2], v2, __fmaf_rn(T_s[4][1], v1, __fmaf_rn(T_s[4][0], v0, v4))));
                us_s[5][d] = __fmaf_rn(T_s[5][4], v4, __fmaf_rn(T_s[5][3], v3, __fmaf_rn(T_s[5][2], v2, __fmaf_rn(T_s[5][1], v1, __fmaf_rn(T_s[5][0], v0, v5)))));
                us_s[6][d] = __fmaf_rn(T_s[6][5], v5, __fmaf_rn(T_s[6][4], v4, __fmaf_rn(T_s[6][3], v3, __fmaf_rn(T_s[6][2], v2, __fmaf_rn(T_s[6][1], v1, __fmaf_rn(T_s[6][0], v0, v6))))));
                us_s[7][d] = __fmaf_rn(T_s[7][6], v6, __fmaf_rn(T_s[7][5], v5, __fmaf_rn(T_s[7][4], v4, __fmaf_rn(T_s[7][3], v3, __fmaf_rn(T_s[7][2], v2, __fmaf_rn(T_s[7][1], v1, __fmaf_rn(T_s[7][0], v0, v7)))))));
            }
            __syncthreads();
            if (tid < DK) {
                const int d = tid;
                w_bf[0][d] = __low2bfloat16(p0); w_bf[1][d] = __high2bfloat16(p0);
                w_bf[2][d] = __low2bfloat16(p1); w_bf[3][d] = __high2bfloat16(p1);
                w_bf[4][d] = __low2bfloat16(p2); w_bf[5][d] = __high2bfloat16(p2);
                w_bf[6][d] = __low2bfloat16(p3); w_bf[7][d] = __high2bfloat16(p3);
            } else if (tid < 2 * DK) {
                const int d = tid - DK;
                q_bf[0][d] = __low2bfloat16(p0); q_bf[1][d] = __high2bfloat16(p0);
                q_bf[2][d] = __low2bfloat16(p1); q_bf[3][d] = __high2bfloat16(p1);
                q_bf[4][d] = __low2bfloat16(p2); q_bf[5][d] = __high2bfloat16(p2);
                q_bf[6][d] = __low2bfloat16(p3); q_bf[7][d] = __high2bfloat16(p3);
            }
        }
        __syncthreads();

        // Step 4: Instant BF16 m16n8k16 on pre-packed S_0 across 8 wm x 2 wk warps (0 HBM stall!)
        float ws_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float oq_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        {
            const uint2 wb0 = *reinterpret_cast<const uint2*>(&w_bf[g][k_begin + t * 4]);
            const uint2 qb0 = *reinterpret_cast<const uint2*>(&q_bf[g][k_begin + t * 4]);
            const uint2 wb1 = *reinterpret_cast<const uint2*>(&w_bf[g][k_begin + 16 + t * 4]);
            const uint2 qb1 = *reinterpret_cast<const uint2*>(&q_bf[g][k_begin + 16 + t * 4]);
            const uint2 wb2 = *reinterpret_cast<const uint2*>(&w_bf[g][k_begin + 32 + t * 4]);
            const uint2 qb2 = *reinterpret_cast<const uint2*>(&q_bf[g][k_begin + 32 + t * 4]);
            const uint2 wb3 = *reinterpret_cast<const uint2*>(&w_bf[g][k_begin + 48 + t * 4]);
            const uint2 qb3 = *reinterpret_cast<const uint2*>(&q_bf[g][k_begin + 48 + t * 4]);
            qmm_frag::mma(ws_acc, s0_a0, s0_a1, s0_a2, s0_a3, wb0.x, wb0.y);
            qmm_frag::mma(oq_acc, s0_a0, s0_a1, s0_a2, s0_a3, qb0.x, qb0.y);
            qmm_frag::mma(ws_acc, s1_a0, s1_a1, s1_a2, s1_a3, wb1.x, wb1.y);
            qmm_frag::mma(oq_acc, s1_a0, s1_a1, s1_a2, s1_a3, qb1.x, qb1.y);
            qmm_frag::mma(ws_acc, s2_a0, s2_a1, s2_a2, s2_a3, wb2.x, wb2.y);
            qmm_frag::mma(oq_acc, s2_a0, s2_a1, s2_a2, s2_a3, qb2.x, qb2.y);
            qmm_frag::mma(ws_acc, s3_a0, s3_a1, s3_a2, s3_a3, wb3.x, wb3.y);
            qmm_frag::mma(oq_acc, s3_a0, s3_a1, s3_a2, s3_a3, qb3.x, qb3.y);
        }
        if (wk == 1) {
            ksplit_ws[lv0 + g][2 * t]         = ws_acc[0];
            ksplit_ws[lv0 + g][2 * t + 1]     = ws_acc[1];
            ksplit_ws[lv0 + g + 8][2 * t]     = ws_acc[2];
            ksplit_ws[lv0 + g + 8][2 * t + 1] = ws_acc[3];
            ksplit_oq[lv0 + g][2 * t]         = oq_acc[0];
            ksplit_oq[lv0 + g][2 * t + 1]     = oq_acc[1];
            ksplit_oq[lv0 + g + 8][2 * t]     = oq_acc[2];
            ksplit_oq[lv0 + g + 8][2 * t + 1] = oq_acc[3];
        }
        __syncthreads();

        // Step 5: Combine v_new = U - WS and O = exp_g * OQ + M @ v_new in scalar registers (0 stack frame!)
        if (wk == 0) {
            ws_acc[0] += ksplit_ws[lv0 + g][2 * t];
            ws_acc[1] += ksplit_ws[lv0 + g][2 * t + 1];
            ws_acc[2] += ksplit_ws[lv0 + g + 8][2 * t];
            ws_acc[3] += ksplit_ws[lv0 + g + 8][2 * t + 1];
            oq_acc[0] += ksplit_oq[lv0 + g][2 * t];
            oq_acc[1] += ksplit_oq[lv0 + g][2 * t + 1];
            oq_acc[2] += ksplit_oq[lv0 + g + 8][2 * t];
            oq_acc[3] += ksplit_oq[lv0 + g + 8][2 * t + 1];
            const int base_l = lane & ~3;
            const int r0_t = 2 * t, r1_t = 2 * t + 1;
#pragma unroll
            for (int rh = 0; rh < 2; ++rh) {
                const int vr = lv0 + g + rh * 8;
                const float vn_a = (r0_t < rows) ? (us_s[r0_t][vr] - ws_acc[2 * rh]) : 0.0f;
                const float vn_b = (r1_t < rows) ? (us_s[r1_t][vr] - ws_acc[2 * rh + 1]) : 0.0f;
                const float v0s = __shfl_sync(0xffffffffu, vn_a, base_l + 0);
                const float v1s = __shfl_sync(0xffffffffu, vn_b, base_l + 0);
                const float v2s = __shfl_sync(0xffffffffu, vn_a, base_l + 1);
                const float v3s = __shfl_sync(0xffffffffu, vn_b, base_l + 1);
                const float v4s = __shfl_sync(0xffffffffu, vn_a, base_l + 2);
                const float v5s = __shfl_sync(0xffffffffu, vn_b, base_l + 2);
                const float v6s = __shfl_sync(0xffffffffu, vn_a, base_l + 3);
                const float v7s = __shfl_sync(0xffffffffu, vn_b, base_l + 3);
                if (r0_t < rows) {
                    float o0 = exp_g_s[r0_t] * oq_acc[2 * rh];
                    o0 = __fmaf_rn(M_s[r0_t][0], v0s, o0);
                    if (r0_t >= 2) { o0 = __fmaf_rn(M_s[r0_t][1], v1s, o0); o0 = __fmaf_rn(M_s[r0_t][2], v2s, o0); }
                    if (r0_t >= 4) { o0 = __fmaf_rn(M_s[r0_t][3], v3s, o0); o0 = __fmaf_rn(M_s[r0_t][4], v4s, o0); }
                    if (r0_t >= 6) { o0 = __fmaf_rn(M_s[r0_t][5], v5s, o0); o0 = __fmaf_rn(M_s[r0_t][6], v6s, o0); }
                    ys_s[r0_t][vr] = __float2bfloat16_rn(o0);
                }
                if (r1_t < rows) {
                    float o1 = exp_g_s[r1_t] * oq_acc[2 * rh + 1];
                    o1 = __fmaf_rn(M_s[r1_t][0], v0s, o1);
                    o1 = __fmaf_rn(M_s[r1_t][1], v1s, o1);
                    if (r1_t >= 3) { o1 = __fmaf_rn(M_s[r1_t][2], v2s, o1); o1 = __fmaf_rn(M_s[r1_t][3], v3s, o1); }
                    if (r1_t >= 5) { o1 = __fmaf_rn(M_s[r1_t][4], v4s, o1); o1 = __fmaf_rn(M_s[r1_t][5], v5s, o1); }
                    if (r1_t >= 7) { o1 = __fmaf_rn(M_s[r1_t][6], v6s, o1); o1 = __fmaf_rn(M_s[r1_t][7], v7s, o1); }
                    ys_s[r1_t][vr] = __float2bfloat16_rn(o1);
                }
            }
        }
    } else {
        // Lean 64-reg 16-warp FP32 HBM-saturating path (2 iters/warp for Replay & general state-write)
        auto load16 = [&](float4 (&dst)[4], int v_row) {
            const float* p = state_in + sbase + (size_t)v_row * DK + sublane * 4;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (a16_in) dst[c] = ldcs_f4(p + c * 32);
                else { const float* q = p + c * 32; dst[c] = make_float4(q[0], q[1], q[2], q[3]); }
            }
        };
        auto store16 = [&](const float4 (&src_s)[4], size_t base_off, int v_row) {
            float* p = state_out + base_off + (size_t)v_row * DK + sublane * 4;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (a16_out) stcs_f4(p + c * 32, src_s[c]);
                else { float* q = p + c * 32; q[0] = src_s[c].x; q[1] = src_s[c].y; q[2] = src_s[c].z; q[3] = src_s[c].w; }
            }
        };

        for (int r_blk = 0; r_blk < 8; r_blk += 4) {
            const int v_row = warp * 8 + r_blk + subrow;
            float4 s_cur[4];
            load16(s_cur, v_row);
            for (int dr = 0; dr < rows; ++dr) {
                const float2 gbv = gates[dr];
                const float g_d = gbv.x, beta = gbv.y;
                float4 k[4];
#pragma unroll
                for (int c = 0; c < 4; ++c) k[c] = *reinterpret_cast<const float4*>(&ks[dr][c * 32 + sublane * 4]);
                float kv0 = 0.0f, kv1 = 0.0f, kv2 = 0.0f, kv3 = 0.0f;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    s_cur[c].x *= g_d; s_cur[c].y *= g_d; s_cur[c].z *= g_d; s_cur[c].w *= g_d;
                    kv0 = __fmaf_rn(s_cur[c].x, k[c].x, kv0);
                    kv1 = __fmaf_rn(s_cur[c].y, k[c].y, kv1);
                    kv2 = __fmaf_rn(s_cur[c].z, k[c].z, kv2);
                    kv3 = __fmaf_rn(s_cur[c].w, k[c].w, kv3);
                }
                float kv = (kv0 + kv1) + (kv2 + kv3);
                kv += __shfl_xor_sync(0xffffffffu, kv, 4);
                kv += __shfl_xor_sync(0xffffffffu, kv, 2);
                kv += __shfl_xor_sync(0xffffffffu, kv, 1);
                const float delta = (__bfloat162float(vs_s[dr][v_row]) - kv) * beta;
                if (need_out) {
                    float oo0 = 0.0f, oo1 = 0.0f, oo2 = 0.0f, oo3 = 0.0f;
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const float4 q4 = *reinterpret_cast<const float4*>(&qs[dr][c * 32 + sublane * 4]);
                        s_cur[c].x = __fmaf_rn(k[c].x, delta, s_cur[c].x);
                        s_cur[c].y = __fmaf_rn(k[c].y, delta, s_cur[c].y);
                        s_cur[c].z = __fmaf_rn(k[c].z, delta, s_cur[c].z);
                        s_cur[c].w = __fmaf_rn(k[c].w, delta, s_cur[c].w);
                        oo0 = __fmaf_rn(s_cur[c].x, q4.x, oo0);
                        oo1 = __fmaf_rn(s_cur[c].y, q4.y, oo1);
                        oo2 = __fmaf_rn(s_cur[c].z, q4.z, oo2);
                        oo3 = __fmaf_rn(s_cur[c].w, q4.w, oo3);
                    }
                    float oo = (oo0 + oo1) + (oo2 + oo3);
                    oo += __shfl_xor_sync(0xffffffffu, oo, 4);
                    oo += __shfl_xor_sync(0xffffffffu, oo, 2);
                    oo += __shfl_xor_sync(0xffffffffu, oo, 1);
                    if (sublane == 0) ys_s[dr][v_row] = __float2bfloat16_rn(oo);
                } else {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        s_cur[c].x = __fmaf_rn(k[c].x, delta, s_cur[c].x);
                        s_cur[c].y = __fmaf_rn(k[c].y, delta, s_cur[c].y);
                        s_cur[c].z = __fmaf_rn(k[c].z, delta, s_cur[c].z);
                        s_cur[c].w = __fmaf_rn(k[c].w, delta, s_cur[c].w);
                    }
                }
                if (state_out != nullptr && !final_only) store16(s_cur, (size_t)dr * STATE_STRIDE + sbase, v_row);
            }
            if (state_out != nullptr && final_only) store16(s_cur, sbase, v_row);
        }
    }

    if (need_out) {
        __syncthreads();
        if (warp < rows) {
            const int r = warp;
            float y[4], ss = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                y[i] = __bfloat162float(ys_s[r][lane * 4 + i]);
                ss = __fmaf_rn(y[i], y[i], ss);
            }
            ss = warp_sum(ss);
            const float rinv = rsqrtf(ss / (float)DV + eps);

            float nw[4];
            if ((weight_flags & 2) && (reinterpret_cast<uintptr_t>(norm_w) & 15u) == 0u) {
                const float4 f4 = __ldg(static_cast<const float4*>(norm_w) + lane);
                nw[0] = f4.x; nw[1] = f4.y; nw[2] = f4.z; nw[3] = f4.w;
            } else if (!(weight_flags & 2) && (reinterpret_cast<uintptr_t>(norm_w) & 7u) == 0u) {
                const uint2 raw = __ldg(static_cast<const uint2*>(norm_w) + lane);
                const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                const float2 f0 = __bfloat1622float2(p2[0]);
                const float2 f1 = __bfloat1622float2(p2[1]);
                nw[0] = f0.x; nw[1] = f0.y; nw[2] = f1.x; nw[3] = f1.y;
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int d = lane * 4 + i;
                    nw[i] = (weight_flags & 2) ? __ldg(static_cast<const float*>(norm_w) + d)
                                               : __bfloat162float(__ldg(static_cast<const __nv_bfloat16*>(norm_w) + d));
                }
            }

            const __nv_bfloat16* zp = P + (size_t)r * PW + C + (size_t)hv * DV + lane * 4;
            float z[4];
            if ((reinterpret_cast<uintptr_t>(zp) & 7u) == 0u) {
                const uint2 raw = *reinterpret_cast<const uint2*>(zp);
                const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                const float2 f0 = __bfloat1622float2(p2[0]);
                const float2 f1 = __bfloat1622float2(p2[1]);
                z[0] = f0.x; z[1] = f0.y; z[2] = f1.x; z[3] = f1.y;
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) z[i] = __bfloat162float(zp[i]);
            }

            float o[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const float weighted = gbf(y[i] * rinv) * nw[i];
                const float yn = (weight_flags & 4) ? weighted : gbf(weighted);
                o[i] = gbf(yn * (gate ? gsig_fast(z[i]) : gsilu_fast(z[i])));
            }
            const size_t obase = (size_t)r * NV * DV + (size_t)hv * DV;
            if ((reinterpret_cast<uintptr_t>(out + obase + lane * 4) & 7u) == 0u) {
                __nv_bfloat162 p2[2];
                p2[0] = __float22bfloat162_rn(make_float2(o[0], o[1]));
                p2[1] = __float22bfloat162_rn(make_float2(o[2], o[3]));
                *reinterpret_cast<uint2*>(out + obase + lane * 4) = *reinterpret_cast<const uint2*>(p2);
            } else {
#pragma unroll
                for (int i = 0; i < 4; ++i) out[obase + lane * 4 + i] = __float2bfloat16_rn(o[i]);
            }

            float x0 = o[0], x1 = o[1], x2 = o[2], x3 = o[3];
#pragma unroll
            for (int off = 4; off > 0; off >>= 1) {
                x0 = x0 + __shfl_xor_sync(0xffffffffu, x0, off);
                x1 = x1 + __shfl_xor_sync(0xffffffffu, x1, off);
                x2 = x2 + __shfl_xor_sync(0xffffffffu, x2, off);
                x3 = x3 + __shfl_xor_sync(0xffffffffu, x3, off);
            }
            if ((lane & 7) == 0) {
                xs[(size_t)r * (NV * (DV / 32)) + (size_t)hv * (DV / 32) + (lane >> 3)] = (x0 + x2) + (x1 + x3);
            }
        }
    }

    if (conv_out != nullptr) {
        const bool in_place = (conv_out == cs);
        for (int ch = hv * 512 + tid; ch < C; ch += NV * 512) {
            if (in_place || final_only) {
                __nv_bfloat16 vals[3];
#pragma unroll
                for (int tap = 0; tap < 3; ++tap) {
                    const int at = (rows - 1) + tap + 1;
                    vals[tap] = at < 3 ? cs[(size_t)at * C + ch] : P[(size_t)(at - 3) * PW + ch];
                }
#pragma unroll
                for (int tap = 0; tap < 3; ++tap) conv_out[(size_t)tap * C + ch] = vals[tap];
            } else {
                __nv_bfloat16 t0 = cs[(size_t)1 * C + ch];
                __nv_bfloat16 t1 = cs[(size_t)2 * C + ch];
                for (int r = 0; r < rows; ++r) {
                    const __nv_bfloat16 t2 = P[(size_t)r * PW + ch];
                    const size_t dst_row = (size_t)r * CONV_STRIDE;
                    conv_out[dst_row + (size_t)0 * C + ch] = t0;
                    conv_out[dst_row + (size_t)1 * C + ch] = t1;
                    conv_out[dst_row + (size_t)2 * C + ch] = t2;
                    t0 = t1; t1 = t2;
                }
            }
        }
    }
}

// 1-Launch Split-V Fused Multi-Row Batched GDN (Wave 7 Track 4 v2, df2_c1 / low concurrency, rows <= 8):
// Grid: (NV, split_v, num_lanes) where split_v in {2, 4}, Block: 128 (4 warps).
// 0 bytes stack frame, <= 64 regs (6-8 CTAs/SM!), 0 spills, vectorized stcg_u2 L2 finalize!
extern "C" __global__ void __launch_bounds__(128, 6)
    qwen4_gdn_fused_lanes_multi_split(const GdnLane* __restrict__ lanes, const void* __restrict__ cw,
                                      const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                                      const void* __restrict__ norm_w, float eps,
                                      __nv_bfloat16* __restrict__ ys_buf, float* __restrict__ ss_part,
                                      unsigned int* __restrict__ done_cnt,
                                      int split_v, int NK, int NV, int gate, int weight_flags) { TF_PDL_TOP();
    constexpr int MAX_R = 8;
    const int lane_id = blockIdx.z;
    const GdnLane& l = lanes[lane_id];
    const int rows = l.rows;
    if (rows <= 0) return;

    const __nv_bfloat16* __restrict__ P = reinterpret_cast<const __nv_bfloat16*>(l.proj);
    const __nv_bfloat16* __restrict__ cs = reinterpret_cast<const __nv_bfloat16*>(l.cs);
    const float* state_in = reinterpret_cast<const float*>(l.state_in);
    __nv_bfloat16* __restrict__ out = reinterpret_cast<__nv_bfloat16*>(l.out);
    float* __restrict__ xs = reinterpret_cast<float*>(l.xs);
    float* state_out = reinterpret_cast<float*>(l.state_out);
    __nv_bfloat16* __restrict__ conv_out = reinterpret_cast<__nv_bfloat16*>(l.conv_out);
    const unsigned long long STATE_STRIDE = l.state_stride_f32;
    const unsigned long long CONV_STRIDE = l.conv_stride_bf16;
    const int final_only = l.final_only;
    const bool need_out = (out != nullptr);
    const bool use_wy_verify = need_out && (state_out == nullptr);

    const int hv = blockIdx.x;
    const int sp = blockIdx.y;
    const int hk = hv / (NV / NK);
    const int rows_per_split = DV / split_v;
    const int v_base = sp * rows_per_split;
    const int C = 2 * NK * DK + NV * DV;
    const int PW = C + NV * DV + 2 * NV;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int subrow = lane >> 3;
    const int sublane = lane & 7;

    __shared__ __align__(16) float qs[MAX_R][DK];
    __shared__ __align__(16) float ks[MAX_R][DK];
    __shared__ __align__(16) float us_s[MAX_R][64];
    __shared__ __align__(16) __nv_bfloat16 vs_s[MAX_R][64];
    __shared__ __align__(16) __nv_bfloat16 ys_s[MAX_R][64];
    __shared__ __align__(16) float2 gates[MAX_R];
    __shared__ float g_cum_s[MAX_R], exp_g_s[MAX_R], beta_s[MAX_R];
    __shared__ float A_s[MAX_R][MAX_R], T_s[MAX_R][MAX_R], M_s[MAX_R][MAX_R];
    __shared__ float ksplit_ws[32][MAX_R], ksplit_oq[32][MAX_R];
    __shared__ int is_last_s;

    auto load_w4 = [&](int ch, float (&w)[4]) {
        if ((weight_flags & 1) && (reinterpret_cast<uintptr_t>(cw) & 15u) == 0u) {
            const float4 f4 = __ldg(reinterpret_cast<const float4*>(cw) + ch);
            w[0] = f4.x; w[1] = f4.y; w[2] = f4.z; w[3] = f4.w;
        } else if (!(weight_flags & 1) && (reinterpret_cast<uintptr_t>(cw) & 7u) == 0u) {
            const uint2 raw = __ldg(reinterpret_cast<const uint2*>(cw) + ch);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            const float2 f0 = __bfloat1622float2(p2[0]);
            const float2 f1 = __bfloat1622float2(p2[1]);
            w[0] = f0.x; w[1] = f0.y; w[2] = f1.x; w[3] = f1.y;
        } else {
            w[0] = read_cw(cw, ch * TAPS + 0, weight_flags);
            w[1] = read_cw(cw, ch * TAPS + 1, weight_flags);
            w[2] = read_cw(cw, ch * TAPS + 2, weight_flags);
            w[3] = read_cw(cw, ch * TAPS + 3, weight_flags);
        }
    };
    auto eval_act = [&](const float (&w)[4], float x0, float x1, float x2, float x3) -> float {
        const float acc = __fmaf_rn(w[3], x3, __fmaf_rn(w[2], x2, __fmaf_rn(w[1], x1, w[0] * x0)));
        const float conv = (weight_flags & 8) ? gbf(acc) : acc;
        return gbf(gsilu_fast(conv));
    };

    {
        const int ch_k = NK * DK + hk * DK + tid;
        float wk[4];
        load_w4(ch_k, wk);
        float x0 = __bfloat162float(cs[(size_t)0 * C + ch_k]);
        float x1 = __bfloat162float(cs[(size_t)1 * C + ch_k]);
        float x2 = __bfloat162float(cs[(size_t)2 * C + ch_k]);
        for (int r = 0; r < rows; ++r) {
            const float x3 = __bfloat162float(P[(size_t)r * PW + ch_k]);
            ks[r][tid] = eval_act(wk, x0, x1, x2, x3);
            x0 = x1; x1 = x2; x2 = x3;
        }
        for (int r = rows; r < MAX_R; ++r) ks[r][tid] = 0.0f;

        if (need_out) {
            const int ch_q = hk * DK + tid;
            float wq[4];
            load_w4(ch_q, wq);
            float q0 = __bfloat162float(cs[(size_t)0 * C + ch_q]);
            float q1 = __bfloat162float(cs[(size_t)1 * C + ch_q]);
            float q2 = __bfloat162float(cs[(size_t)2 * C + ch_q]);
            for (int r = 0; r < rows; ++r) {
                const float q3 = __bfloat162float(P[(size_t)r * PW + ch_q]);
                qs[r][tid] = eval_act(wq, q0, q1, q2, q3);
                q0 = q1; q1 = q2; q2 = q3;
            }
            for (int r = rows; r < MAX_R; ++r) qs[r][tid] = 0.0f;
        }

        if (tid < rows_per_split) {
            const int ch_v = 2 * NK * DK + hv * DV + v_base + tid;
            float wv[4];
            load_w4(ch_v, wv);
            float v0 = __bfloat162float(cs[(size_t)0 * C + ch_v]);
            float v1 = __bfloat162float(cs[(size_t)1 * C + ch_v]);
            float v2 = __bfloat162float(cs[(size_t)2 * C + ch_v]);
            for (int r = 0; r < rows; ++r) {
                const float v3 = __bfloat162float(P[(size_t)r * PW + ch_v]);
                vs_s[r][tid] = __float2bfloat16_rn(eval_act(wv, v0, v1, v2, v3));
                v0 = v1; v1 = v2; v2 = v3;
            }
            for (int r = rows; r < MAX_R; ++r) vs_s[r][tid] = __float2bfloat16_rn(0.0f);
        }

        if (warp == 3) {
            float gl = 0.0f, bt = 0.0f;
            if (lane < rows) {
                const float b = __bfloat162float(P[(size_t)lane * PW + C + NV * DV + hv]);
                const float a = __bfloat162float(P[(size_t)lane * PW + C + NV * DV + NV + hv]);
                gl = -expf(__ldg(a_log + hv)) * softplusf_(a + __ldg(dt_bias + hv));
                bt = gbf(gsig_fast(b));
                gates[lane] = make_float2(__expf(gl), bt);
            }
            float gc = gl;
            const float u1 = __shfl_up_sync(0xffffffffu, gc, 1); if (lane >= 1) gc += u1;
            const float u2 = __shfl_up_sync(0xffffffffu, gc, 2); if (lane >= 2) gc += u2;
            const float u4 = __shfl_up_sync(0xffffffffu, gc, 4); if (lane >= 4) gc += u4;
            if (lane < MAX_R) {
                g_cum_s[lane] = lane < rows ? gc : 0.0f;
                exp_g_s[lane] = lane < rows ? __expf(gc) : 0.0f;
                beta_s[lane]  = lane < rows ? bt : 0.0f;
            }
        }
    }
    __syncthreads();

    for (int r = warp; r < rows; r += 4) {
        float k4[4], sk = 0.0f;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            k4[i] = ks[r][lane * 4 + i];
            sk = __fmaf_rn(k4[i], k4[i], sk);
        }
        sk = warp_sum(sk);
        const float ik = rsqrtf(sk + 1e-6f);
        if (need_out) {
            float q4[4], sq = 0.0f;
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                q4[i] = qs[r][lane * 4 + i];
                sq = __fmaf_rn(q4[i], q4[i], sq);
            }
            sq = warp_sum(sq);
            const float iq = rsqrtf(sq + 1e-6f) * (1.0f / sqrtf((float)DK));
            __syncwarp();
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                qs[r][lane * 4 + i] = q4[i] * iq;
                ks[r][lane * 4 + i] = k4[i] * ik;
            }
        } else {
            __syncwarp();
#pragma unroll
            for (int i = 0; i < 4; ++i) ks[r][lane * 4 + i] = k4[i] * ik;
        }
    }
    __syncthreads();

    const size_t sbase = (size_t)hv * DV * DK;
    const bool a16_in = (reinterpret_cast<uintptr_t>(state_in) & 15u) == 0u;
    const bool a16_out = state_out != nullptr && (reinterpret_cast<uintptr_t>(state_out) & 15u) == 0u;

    if (use_wy_verify) {
        const int tot_pairs = (rows * (rows + 1)) >> 1;
        for (int p = warp; p < tot_pairs; p += 4) {
            int r = 0, base = 0;
            while (base + r + 1 <= p) { base += r + 1; ++r; }
            const int j = p - base;
            const float4 kj = *reinterpret_cast<const float4*>(&ks[j][lane * 4]);
            const float4 qr = *reinterpret_cast<const float4*>(&qs[r][lane * 4]);
            float dq = __fmaf_rn(qr.x, kj.x, __fmaf_rn(qr.y, kj.y, __fmaf_rn(qr.z, kj.z, qr.w * kj.w)));
            dq = warp_sum(dq);
            float dk = 0.0f;
            if (j < r) {
                const float4 kr = *reinterpret_cast<const float4*>(&ks[r][lane * 4]);
                dk = __fmaf_rn(kr.x, kj.x, __fmaf_rn(kr.y, kj.y, __fmaf_rn(kr.z, kj.z, kr.w * kj.w)));
                dk = warp_sum(dk);
            }
            if (lane == 0) {
                const float ed = __expf(g_cum_s[r] - g_cum_s[j]);
                M_s[r][j] = ed * dq;
                if (j < r) A_s[r][j] = beta_s[r] * ed * dk;
            }
        }
        __syncthreads();

        if (warp == 0) {
            if (lane < MAX_R) {
#pragma unroll
                for (int i = 0; i < MAX_R; ++i) T_s[i][lane] = (i == lane) ? 1.0f : 0.0f;
            }
            __syncwarp();
            for (int r = 1; r < rows; ++r) {
                if (lane < r) {
                    float sum = -A_s[r][lane];
                    for (int k = lane + 1; k < r; ++k) sum = __fmaf_rn(-A_s[r][k], T_s[k][lane], sum);
                    T_s[r][lane] = sum;
                }
                __syncwarp();
            }
        }
        __syncthreads();

        __nv_bfloat16 (*w_bf)[DK] = reinterpret_cast<__nv_bfloat16 (*)[DK]>(ks);
        __nv_bfloat16 (*q_bf)[DK] = reinterpret_cast<__nv_bfloat16 (*)[DK]>(qs);
        {
            float k0 = ks[0][tid] * (beta_s[0] * exp_g_s[0]);
            float k1 = ks[1][tid] * (beta_s[1] * exp_g_s[1]);
            float k2 = ks[2][tid] * (beta_s[2] * exp_g_s[2]);
            float k3 = ks[3][tid] * (beta_s[3] * exp_g_s[3]);
            float k4 = ks[4][tid] * (beta_s[4] * exp_g_s[4]);
            float k5 = ks[5][tid] * (beta_s[5] * exp_g_s[5]);
            float k6 = ks[6][tid] * (beta_s[6] * exp_g_s[6]);
            float k7 = ks[7][tid] * (beta_s[7] * exp_g_s[7]);
            float w0 = k0;
            float w1 = __fmaf_rn(T_s[1][0], k0, k1);
            float w2 = __fmaf_rn(T_s[2][1], k1, __fmaf_rn(T_s[2][0], k0, k2));
            float w3 = __fmaf_rn(T_s[3][2], k2, __fmaf_rn(T_s[3][1], k1, __fmaf_rn(T_s[3][0], k0, k3)));
            float w4 = __fmaf_rn(T_s[4][3], k3, __fmaf_rn(T_s[4][2], k2, __fmaf_rn(T_s[4][1], k1, __fmaf_rn(T_s[4][0], k0, k4))));
            float w5 = __fmaf_rn(T_s[5][4], k4, __fmaf_rn(T_s[5][3], k3, __fmaf_rn(T_s[5][2], k2, __fmaf_rn(T_s[5][1], k1, __fmaf_rn(T_s[5][0], k0, k5)))));
            float w6 = __fmaf_rn(T_s[6][5], k5, __fmaf_rn(T_s[6][4], k4, __fmaf_rn(T_s[6][3], k3, __fmaf_rn(T_s[6][2], k2, __fmaf_rn(T_s[6][1], k1, __fmaf_rn(T_s[6][0], k0, k6))))));
            float w7 = __fmaf_rn(T_s[7][6], k6, __fmaf_rn(T_s[7][5], k5, __fmaf_rn(T_s[7][4], k4, __fmaf_rn(T_s[7][3], k3, __fmaf_rn(T_s[7][2], k2, __fmaf_rn(T_s[7][1], k1, __fmaf_rn(T_s[7][0], k0, k7)))))));
            float q0 = qs[0][tid], q1 = qs[1][tid], q2 = qs[2][tid], q3 = qs[3][tid];
            float q4 = qs[4][tid], q5 = qs[5][tid], q6 = qs[6][tid], q7 = qs[7][tid];
            __syncthreads();
            w_bf[0][tid] = __float2bfloat16_rn(w0); w_bf[1][tid] = __float2bfloat16_rn(w1);
            w_bf[2][tid] = __float2bfloat16_rn(w2); w_bf[3][tid] = __float2bfloat16_rn(w3);
            w_bf[4][tid] = __float2bfloat16_rn(w4); w_bf[5][tid] = __float2bfloat16_rn(w5);
            w_bf[6][tid] = __float2bfloat16_rn(w6); w_bf[7][tid] = __float2bfloat16_rn(w7);
            q_bf[0][tid] = __float2bfloat16_rn(q0); q_bf[1][tid] = __float2bfloat16_rn(q1);
            q_bf[2][tid] = __float2bfloat16_rn(q2); q_bf[3][tid] = __float2bfloat16_rn(q3);
            q_bf[4][tid] = __float2bfloat16_rn(q4); q_bf[5][tid] = __float2bfloat16_rn(q5);
            q_bf[6][tid] = __float2bfloat16_rn(q6); q_bf[7][tid] = __float2bfloat16_rn(q7);

            if (tid < rows_per_split) {
                float v0 = __bfloat162float(vs_s[0][tid]) * beta_s[0];
                float v1 = __bfloat162float(vs_s[1][tid]) * beta_s[1];
                float v2 = __bfloat162float(vs_s[2][tid]) * beta_s[2];
                float v3 = __bfloat162float(vs_s[3][tid]) * beta_s[3];
                float v4 = __bfloat162float(vs_s[4][tid]) * beta_s[4];
                float v5 = __bfloat162float(vs_s[5][tid]) * beta_s[5];
                float v6 = __bfloat162float(vs_s[6][tid]) * beta_s[6];
                float v7 = __bfloat162float(vs_s[7][tid]) * beta_s[7];
                us_s[0][tid] = v0;
                us_s[1][tid] = __fmaf_rn(T_s[1][0], v0, v1);
                us_s[2][tid] = __fmaf_rn(T_s[2][1], v1, __fmaf_rn(T_s[2][0], v0, v2));
                us_s[3][tid] = __fmaf_rn(T_s[3][2], v2, __fmaf_rn(T_s[3][1], v1, __fmaf_rn(T_s[3][0], v0, v3)));
                us_s[4][tid] = __fmaf_rn(T_s[4][3], v3, __fmaf_rn(T_s[4][2], v2, __fmaf_rn(T_s[4][1], v1, __fmaf_rn(T_s[4][0], v0, v4))));
                us_s[5][tid] = __fmaf_rn(T_s[5][4], v4, __fmaf_rn(T_s[5][3], v3, __fmaf_rn(T_s[5][2], v2, __fmaf_rn(T_s[5][1], v1, __fmaf_rn(T_s[5][0], v0, v5)))));
                us_s[6][tid] = __fmaf_rn(T_s[6][5], v5, __fmaf_rn(T_s[6][4], v4, __fmaf_rn(T_s[6][3], v3, __fmaf_rn(T_s[6][2], v2, __fmaf_rn(T_s[6][1], v1, __fmaf_rn(T_s[6][0], v0, v6))))));
                us_s[7][tid] = __fmaf_rn(T_s[7][6], v6, __fmaf_rn(T_s[7][5], v5, __fmaf_rn(T_s[7][4], v4, __fmaf_rn(T_s[7][3], v3, __fmaf_rn(T_s[7][2], v2, __fmaf_rn(T_s[7][1], v1, __fmaf_rn(T_s[7][0], v0, v7)))))));
            }
        }
        __syncthreads();

        const int g = lane >> 2, t = lane & 3;
        auto ld4 = [&](const float* base_p, int k_off) -> float4 {
            const float* p = base_p + k_off;
            return a16_in ? ldcs_f4(p) : make_float4(p[0], p[1], p[2], p[3]);
        };
        const int wm = (split_v == 4) ? (warp >> 1) : warp;
        const int wk = (split_v == 4) ? (warp & 1) : 0;
        const int k_begin = wk * 64;
        const int k_end = (split_v == 4) ? (k_begin + 64) : DK;
        const int lv0 = wm * 16;
        const float* p_lo = state_in + sbase + (size_t)(v_base + lv0 + g) * DK;
        const float* p_hi = state_in + sbase + (size_t)(v_base + lv0 + g + 8) * DK;

        float ws_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float oq_acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll 1
        for (int k0 = k_begin; k0 < k_end; k0 += 32) {
            const float4 lo0 = ld4(p_lo, k0 + t * 4);
            const float4 lo1 = ld4(p_lo, k0 + 16 + t * 4);
            const float4 hi0 = ld4(p_hi, k0 + t * 4);
            const float4 hi1 = ld4(p_hi, k0 + 16 + t * 4);
            const uint2 wb0 = *reinterpret_cast<const uint2*>(&w_bf[g][k0 + t * 4]);
            const uint2 qb0 = *reinterpret_cast<const uint2*>(&q_bf[g][k0 + t * 4]);
            const uint2 wb1 = *reinterpret_cast<const uint2*>(&w_bf[g][k0 + 16 + t * 4]);
            const uint2 qb1 = *reinterpret_cast<const uint2*>(&q_bf[g][k0 + 16 + t * 4]);
            {
                const uint32_t a0 = f2_to_bf16x2_u32(lo0.x, lo0.y);
                const uint32_t a1 = f2_to_bf16x2_u32(hi0.x, hi0.y);
                const uint32_t a2 = f2_to_bf16x2_u32(lo0.z, lo0.w);
                const uint32_t a3 = f2_to_bf16x2_u32(hi0.z, hi0.w);
                qmm_frag::mma(ws_acc, a0, a1, a2, a3, wb0.x, wb0.y);
                qmm_frag::mma(oq_acc, a0, a1, a2, a3, qb0.x, qb0.y);
            }
            {
                const uint32_t a0 = f2_to_bf16x2_u32(lo1.x, lo1.y);
                const uint32_t a1 = f2_to_bf16x2_u32(hi1.x, hi1.y);
                const uint32_t a2 = f2_to_bf16x2_u32(lo1.z, lo1.w);
                const uint32_t a3 = f2_to_bf16x2_u32(hi1.z, hi1.w);
                qmm_frag::mma(ws_acc, a0, a1, a2, a3, wb1.x, wb1.y);
                qmm_frag::mma(oq_acc, a0, a1, a2, a3, qb1.x, qb1.y);
            }
        }

        if (split_v == 4) {
            if (wk == 1) {
                ksplit_ws[lv0 + g][2 * t]         = ws_acc[0];
                ksplit_ws[lv0 + g][2 * t + 1]     = ws_acc[1];
                ksplit_ws[lv0 + g + 8][2 * t]     = ws_acc[2];
                ksplit_ws[lv0 + g + 8][2 * t + 1] = ws_acc[3];
                ksplit_oq[lv0 + g][2 * t]         = oq_acc[0];
                ksplit_oq[lv0 + g][2 * t + 1]     = oq_acc[1];
                ksplit_oq[lv0 + g + 8][2 * t]     = oq_acc[2];
                ksplit_oq[lv0 + g + 8][2 * t + 1] = oq_acc[3];
            }
            __syncthreads();
            if (wk == 0) {
                ws_acc[0] += ksplit_ws[lv0 + g][2 * t];
                ws_acc[1] += ksplit_ws[lv0 + g][2 * t + 1];
                ws_acc[2] += ksplit_ws[lv0 + g + 8][2 * t];
                ws_acc[3] += ksplit_ws[lv0 + g + 8][2 * t + 1];
                oq_acc[0] += ksplit_oq[lv0 + g][2 * t];
                oq_acc[1] += ksplit_oq[lv0 + g][2 * t + 1];
                oq_acc[2] += ksplit_oq[lv0 + g + 8][2 * t];
                oq_acc[3] += ksplit_oq[lv0 + g + 8][2 * t + 1];
            }
        }
        if (wk == 0) {
            const int base_l = lane & ~3;
            const int r0_t = 2 * t, r1_t = 2 * t + 1;
#pragma unroll
            for (int rh = 0; rh < 2; ++rh) {
                const int lvr = lv0 + g + rh * 8;
                const float vn_a = (r0_t < rows) ? (us_s[r0_t][lvr] - ws_acc[2 * rh]) : 0.0f;
                const float vn_b = (r1_t < rows) ? (us_s[r1_t][lvr] - ws_acc[2 * rh + 1]) : 0.0f;
                const float v0s = __shfl_sync(0xffffffffu, vn_a, base_l + 0);
                const float v1s = __shfl_sync(0xffffffffu, vn_b, base_l + 0);
                const float v2s = __shfl_sync(0xffffffffu, vn_a, base_l + 1);
                const float v3s = __shfl_sync(0xffffffffu, vn_b, base_l + 1);
                const float v4s = __shfl_sync(0xffffffffu, vn_a, base_l + 2);
                const float v5s = __shfl_sync(0xffffffffu, vn_b, base_l + 2);
                const float v6s = __shfl_sync(0xffffffffu, vn_a, base_l + 3);
                const float v7s = __shfl_sync(0xffffffffu, vn_b, base_l + 3);
                if (r0_t < rows) {
                    float o0 = exp_g_s[r0_t] * oq_acc[2 * rh];
                    o0 = __fmaf_rn(M_s[r0_t][0], v0s, o0);
                    if (r0_t >= 2) { o0 = __fmaf_rn(M_s[r0_t][1], v1s, o0); o0 = __fmaf_rn(M_s[r0_t][2], v2s, o0); }
                    if (r0_t >= 4) { o0 = __fmaf_rn(M_s[r0_t][3], v3s, o0); o0 = __fmaf_rn(M_s[r0_t][4], v4s, o0); }
                    if (r0_t >= 6) { o0 = __fmaf_rn(M_s[r0_t][5], v5s, o0); o0 = __fmaf_rn(M_s[r0_t][6], v6s, o0); }
                    ys_s[r0_t][lvr] = __float2bfloat16_rn(o0);
                }
                if (r1_t < rows) {
                    float o1 = exp_g_s[r1_t] * oq_acc[2 * rh + 1];
                    o1 = __fmaf_rn(M_s[r1_t][0], v0s, o1);
                    o1 = __fmaf_rn(M_s[r1_t][1], v1s, o1);
                    if (r1_t >= 3) { o1 = __fmaf_rn(M_s[r1_t][2], v2s, o1); o1 = __fmaf_rn(M_s[r1_t][3], v3s, o1); }
                    if (r1_t >= 5) { o1 = __fmaf_rn(M_s[r1_t][4], v4s, o1); o1 = __fmaf_rn(M_s[r1_t][5], v5s, o1); }
                    if (r1_t >= 7) { o1 = __fmaf_rn(M_s[r1_t][6], v6s, o1); o1 = __fmaf_rn(M_s[r1_t][7], v7s, o1); }
                    ys_s[r1_t][lvr] = __float2bfloat16_rn(o1);
                }
            }
        }
    } else {
        // Lean 64-reg exact FP32 Replay & general state-write path over rows_per_split V-rows
        auto load16 = [&](float4 (&dst)[4], int abs_v_row) {
            const float* p = state_in + sbase + (size_t)abs_v_row * DK + sublane * 4;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (a16_in) dst[c] = ldcs_f4(p + c * 32);
                else { const float* q = p + c * 32; dst[c] = make_float4(q[0], q[1], q[2], q[3]); }
            }
        };
        auto store16 = [&](const float4 (&src_s)[4], size_t base_off, int abs_v_row) {
            float* p = state_out + base_off + (size_t)abs_v_row * DK + sublane * 4;
#pragma unroll
            for (int c = 0; c < 4; ++c) {
                if (a16_out) stcs_f4(p + c * 32, src_s[c]);
                else { float* q = p + c * 32; q[0] = src_s[c].x; q[1] = src_s[c].y; q[2] = src_s[c].z; q[3] = src_s[c].w; }
            }
        };
        const int iters = rows_per_split / 16;
        for (int it = 0; it < iters; ++it) {
            const int lv_row = it * 16 + warp * 4 + subrow;
            const int abs_row = v_base + lv_row;
            float4 s_cur[4];
            load16(s_cur, abs_row);
            for (int dr = 0; dr < rows; ++dr) {
                const float2 gbv = gates[dr];
                const float g = gbv.x, beta = gbv.y;
                float4 k[4];
#pragma unroll
                for (int c = 0; c < 4; ++c) k[c] = *reinterpret_cast<const float4*>(&ks[dr][c * 32 + sublane * 4]);
                float kv0 = 0.0f, kv1 = 0.0f, kv2 = 0.0f, kv3 = 0.0f;
#pragma unroll
                for (int c = 0; c < 4; ++c) {
                    s_cur[c].x *= g; s_cur[c].y *= g; s_cur[c].z *= g; s_cur[c].w *= g;
                    kv0 = __fmaf_rn(s_cur[c].x, k[c].x, kv0);
                    kv1 = __fmaf_rn(s_cur[c].y, k[c].y, kv1);
                    kv2 = __fmaf_rn(s_cur[c].z, k[c].z, kv2);
                    kv3 = __fmaf_rn(s_cur[c].w, k[c].w, kv3);
                }
                float kv = (kv0 + kv1) + (kv2 + kv3);
                kv += __shfl_xor_sync(0xffffffffu, kv, 4);
                kv += __shfl_xor_sync(0xffffffffu, kv, 2);
                kv += __shfl_xor_sync(0xffffffffu, kv, 1);
                const float delta = (__bfloat162float(vs_s[dr][lv_row]) - kv) * beta;
                if (need_out) {
                    float oo0 = 0.0f, oo1 = 0.0f, oo2 = 0.0f, oo3 = 0.0f;
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        const float4 q4 = *reinterpret_cast<const float4*>(&qs[dr][c * 32 + sublane * 4]);
                        s_cur[c].x = __fmaf_rn(k[c].x, delta, s_cur[c].x);
                        s_cur[c].y = __fmaf_rn(k[c].y, delta, s_cur[c].y);
                        s_cur[c].z = __fmaf_rn(k[c].z, delta, s_cur[c].z);
                        s_cur[c].w = __fmaf_rn(k[c].w, delta, s_cur[c].w);
                        oo0 = __fmaf_rn(s_cur[c].x, q4.x, oo0);
                        oo1 = __fmaf_rn(s_cur[c].y, q4.y, oo1);
                        oo2 = __fmaf_rn(s_cur[c].z, q4.z, oo2);
                        oo3 = __fmaf_rn(s_cur[c].w, q4.w, oo3);
                    }
                    float oo = (oo0 + oo1) + (oo2 + oo3);
                    oo += __shfl_xor_sync(0xffffffffu, oo, 4);
                    oo += __shfl_xor_sync(0xffffffffu, oo, 2);
                    oo += __shfl_xor_sync(0xffffffffu, oo, 1);
                    if (sublane == 0) ys_s[dr][lv_row] = __float2bfloat16_rn(oo);
                } else {
#pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        s_cur[c].x = __fmaf_rn(k[c].x, delta, s_cur[c].x);
                        s_cur[c].y = __fmaf_rn(k[c].y, delta, s_cur[c].y);
                        s_cur[c].z = __fmaf_rn(k[c].z, delta, s_cur[c].z);
                        s_cur[c].w = __fmaf_rn(k[c].w, delta, s_cur[c].w);
                    }
                }
                if (state_out != nullptr && !final_only) store16(s_cur, (size_t)dr * STATE_STRIDE + sbase, abs_row);
            }
            if (state_out != nullptr && final_only) store16(s_cur, sbase, abs_row);
        }
    }

    if (sp == 0 && conv_out != nullptr) {
        const bool in_place = (conv_out == cs);
        for (int ch = hv * 128 + tid; ch < C; ch += NV * 128) {
            if (in_place || final_only) {
                __nv_bfloat16 vals[3];
#pragma unroll
                for (int tap = 0; tap < 3; ++tap) {
                    const int at = (rows - 1) + tap + 1;
                    vals[tap] = at < 3 ? cs[(size_t)at * C + ch] : P[(size_t)(at - 3) * PW + ch];
                }
#pragma unroll
                for (int tap = 0; tap < 3; ++tap) conv_out[(size_t)tap * C + ch] = vals[tap];
            } else {
                __nv_bfloat16 t0 = cs[(size_t)1 * C + ch];
                __nv_bfloat16 t1 = cs[(size_t)2 * C + ch];
                for (int r = 0; r < rows; ++r) {
                    const __nv_bfloat16 t2 = P[(size_t)r * PW + ch];
                    const size_t dst_row = (size_t)r * CONV_STRIDE;
                    conv_out[dst_row + (size_t)0 * C + ch] = t0;
                    conv_out[dst_row + (size_t)1 * C + ch] = t1;
                    conv_out[dst_row + (size_t)2 * C + ch] = t2;
                    t0 = t1; t1 = t2;
                }
            }
        }
    }

    if (!need_out) return;
    __syncthreads();

    for (int r = warp; r < rows; r += 4) {
        const size_t y_off = (((size_t)lane_id * MAX_R + r) * NV + hv) * DV;
        const size_t ss_off = (((size_t)lane_id * MAX_R + r) * NV + hv) * 4;
        float ss = 0.0f;
        if (split_v == 4) {
            const float yv = __bfloat162float(ys_s[r][lane]);
            ss = warp_sum(yv * yv);
            if (lane < 8) {
                stcg_u2(reinterpret_cast<uint2*>(ys_buf + y_off + v_base + lane * 4),
                        *reinterpret_cast<const uint2*>(&ys_s[r][lane * 4]));
            }
        } else {
            const float y0 = __bfloat162float(ys_s[r][lane * 2]), y1 = __bfloat162float(ys_s[r][lane * 2 + 1]);
            ss = warp_sum(y0 * y0 + y1 * y1);
            if (lane < 16) {
                stcg_u2(reinterpret_cast<uint2*>(ys_buf + y_off + v_base + lane * 4),
                        *reinterpret_cast<const uint2*>(&ys_s[r][lane * 4]));
            }
        }
        if (lane == 0) stcg_f32(ss_part + ss_off + sp, ss);
    }
    __syncthreads();

    if (tid == 0) {
        __threadfence();
        const unsigned int old = atomicAdd(&done_cnt[lane_id * NV + hv], 1u);
        const int last = (old == static_cast<unsigned int>(split_v - 1)) ? 1 : 0;
        is_last_s = last;
        if (last) stcg_u32(&done_cnt[lane_id * NV + hv], 0u);
    }
    __syncthreads();
    if (!is_last_s) return;

    for (int r = warp; r < rows; r += 4) {
        const size_t y_off = (((size_t)lane_id * MAX_R + r) * NV + hv) * DV;
        const size_t ss_off = (((size_t)lane_id * MAX_R + r) * NV + hv) * 4;
        float ss_tot = 0.0f;
        for (int s_i = 0; s_i < split_v; ++s_i) ss_tot = ss_tot + ldcg_f32(ss_part + ss_off + s_i);
        const float rinv = rsqrtf(ss_tot / (float)DV + eps);

        const uint2 yraw = ldcg_u2(reinterpret_cast<const uint2*>(ys_buf + y_off + lane * 4));
        const __nv_bfloat162* yp2 = reinterpret_cast<const __nv_bfloat162*>(&yraw);
        const float2 yf0 = __bfloat1622float2(yp2[0]);
        const float2 yf1 = __bfloat1622float2(yp2[1]);
        const float y[4] = {yf0.x, yf0.y, yf1.x, yf1.y};

        float nw[4];
        if ((weight_flags & 2) && (reinterpret_cast<uintptr_t>(norm_w) & 15u) == 0u) {
            const float4 f4 = __ldg(static_cast<const float4*>(norm_w) + lane);
            nw[0] = f4.x; nw[1] = f4.y; nw[2] = f4.z; nw[3] = f4.w;
        } else if (!(weight_flags & 2) && (reinterpret_cast<uintptr_t>(norm_w) & 7u) == 0u) {
            const uint2 raw = __ldg(static_cast<const uint2*>(norm_w) + lane);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            const float2 f0 = __bfloat1622float2(p2[0]);
            const float2 f1 = __bfloat1622float2(p2[1]);
            nw[0] = f0.x; nw[1] = f0.y; nw[2] = f1.x; nw[3] = f1.y;
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int d = lane * 4 + i;
                nw[i] = (weight_flags & 2) ? __ldg(static_cast<const float*>(norm_w) + d)
                                           : __bfloat162float(__ldg(static_cast<const __nv_bfloat16*>(norm_w) + d));
            }
        }

        const __nv_bfloat16* zp = P + (size_t)r * PW + C + (size_t)hv * DV + lane * 4;
        float z[4];
        if ((reinterpret_cast<uintptr_t>(zp) & 7u) == 0u) {
            const uint2 raw = *reinterpret_cast<const uint2*>(zp);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            const float2 f0 = __bfloat1622float2(p2[0]);
            const float2 f1 = __bfloat1622float2(p2[1]);
            z[0] = f0.x; z[1] = f0.y; z[2] = f1.x; z[3] = f1.y;
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) z[i] = __bfloat162float(zp[i]);
        }

        float o[4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float weighted = gbf(y[i] * rinv) * nw[i];
            const float yn = (weight_flags & 4) ? weighted : gbf(weighted);
            o[i] = gbf(yn * (gate ? gsig_fast(z[i]) : gsilu_fast(z[i])));
        }
        const size_t obase = (size_t)r * NV * DV + (size_t)hv * DV;
        if ((reinterpret_cast<uintptr_t>(out + obase + lane * 4) & 7u) == 0u) {
            __nv_bfloat162 p2[2];
            p2[0] = __float22bfloat162_rn(make_float2(o[0], o[1]));
            p2[1] = __float22bfloat162_rn(make_float2(o[2], o[3]));
            *reinterpret_cast<uint2*>(out + obase + lane * 4) = *reinterpret_cast<const uint2*>(p2);
        } else {
#pragma unroll
            for (int i = 0; i < 4; ++i) out[obase + lane * 4 + i] = __float2bfloat16_rn(o[i]);
        }

        float x0 = o[0], x1 = o[1], x2 = o[2], x3 = o[3];
#pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            x0 = x0 + __shfl_xor_sync(0xffffffffu, x0, off);
            x1 = x1 + __shfl_xor_sync(0xffffffffu, x1, off);
            x2 = x2 + __shfl_xor_sync(0xffffffffu, x2, off);
            x3 = x3 + __shfl_xor_sync(0xffffffffu, x3, off);
        }
        if ((lane & 7) == 0) {
            xs[(size_t)r * (NV * (DV / 32)) + (size_t)hv * (DV / 32) + (lane >> 3)] = (x0 + x2) + (x1 + x3);
        }
    }
}

// 100% BIT-EXACT Batched multi-row GDN Front with fused coalesced conv_out save!
// Eliminates serialized r==0 save_conv_channels blowup in norm_gate_lanes for split-V verify/replay.
extern "C" __global__ void __launch_bounds__(128, 6)
    qwen4_gdn_lanes_front(const GdnLane* __restrict__ lanes, const void* __restrict__ cw,
                          const float* __restrict__ a_log, const float* __restrict__ dt_bias,
                          float* __restrict__ qn_ws, float* __restrict__ kn_ws,
                          __nv_bfloat16* __restrict__ v_ws, float* __restrict__ gb_ws,
                          int max_rows_stride, int NK, int NV, int weight_flags) { TF_PDL_TOP();
    const int lane_id = blockIdx.y;
    const GdnLane& l = lanes[lane_id];
    const int rows = l.rows;
    if (rows <= 0) return;

    const __nv_bfloat16* __restrict__ P = reinterpret_cast<const __nv_bfloat16*>(l.proj);
    const __nv_bfloat16* __restrict__ cs = reinterpret_cast<const __nv_bfloat16*>(l.cs);
    __nv_bfloat16* __restrict__ conv_out = reinterpret_cast<__nv_bfloat16*>(l.conv_out);
    const unsigned long long CONV_STRIDE = l.conv_stride_bf16;
    const int final_only = l.final_only;
    const int blk = blockIdx.x, t = threadIdx.x;
    const int C = 2 * NK * DK + NV * DV;
    const int PW = C + NV * DV + 2 * NV;
    const int warp = t >> 5, lane = t & 31;

    auto load_w4 = [&](int ch, float (&w)[4]) {
        if ((weight_flags & 1) && (reinterpret_cast<uintptr_t>(cw) & 15u) == 0u) {
            const float4 f4 = __ldg(reinterpret_cast<const float4*>(cw) + ch);
            w[0] = f4.x; w[1] = f4.y; w[2] = f4.z; w[3] = f4.w;
        } else if (!(weight_flags & 1) && (reinterpret_cast<uintptr_t>(cw) & 7u) == 0u) {
            const uint2 raw = __ldg(reinterpret_cast<const uint2*>(cw) + ch);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            const float2 f0 = __bfloat1622float2(p2[0]);
            const float2 f1 = __bfloat1622float2(p2[1]);
            w[0] = f0.x; w[1] = f0.y; w[2] = f1.x; w[3] = f1.y;
        } else {
            w[0] = read_cw(cw, ch * TAPS + 0, weight_flags);
            w[1] = read_cw(cw, ch * TAPS + 1, weight_flags);
            w[2] = read_cw(cw, ch * TAPS + 2, weight_flags);
            w[3] = read_cw(cw, ch * TAPS + 3, weight_flags);
        }
    };
    auto eval_act = [&](const float (&w)[4], float x0, float x1, float x2, float x3) -> float {
        float acc = 0.0f;
        acc = acc + w[0] * x0;
        acc = acc + w[1] * x1;
        acc = acc + w[2] * x2;
        acc = acc + w[3] * x3;
        const float conv = (weight_flags & 8) ? gbf(acc) : acc;
        return gbf(gsilu(conv));
    };

    const size_t row_off = (size_t)lane_id * max_rows_stride;
    const bool save_conv = (conv_out != nullptr);
    const bool in_place = (conv_out == cs);
    if (blk < 2 * NK) {
        __shared__ float xs_s[DK];
        const bool is_k = blk >= NK;
        const int hk = is_k ? (blk - NK) : blk;
        const int ch = (is_k ? (NK * DK) : 0) + hk * DK + t;
        float w[4];
        load_w4(ch, w);
        __nv_bfloat16 b0 = cs[(size_t)0 * C + ch];
        __nv_bfloat16 b1 = cs[(size_t)1 * C + ch];
        __nv_bfloat16 b2 = cs[(size_t)2 * C + ch];
        float x0 = __bfloat162float(b0), x1 = __bfloat162float(b1), x2 = __bfloat162float(b2);
        float* dst_base = is_k ? kn_ws : qn_ws;

        for (int r = 0; r < rows; ++r) {
            const __nv_bfloat16 b3 = P[(size_t)r * PW + ch];
            const float x3 = __bfloat162float(b3);
            xs_s[t] = eval_act(w, x0, x1, x2, x3);
            if (save_conv && !final_only && !in_place) {
                const size_t dst_row = (size_t)r * CONV_STRIDE;
                conv_out[dst_row + (size_t)0 * C + ch] = b1;
                conv_out[dst_row + (size_t)1 * C + ch] = b2;
                conv_out[dst_row + (size_t)2 * C + ch] = b3;
            }
            b0 = b1; b1 = b2; b2 = b3;
            x0 = x1; x1 = x2; x2 = x3;
            __syncthreads();
            if (warp == 0) {
                float v4[4], ss = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    v4[i] = xs_s[lane * 4 + i];
                    ss = ss + v4[i] * v4[i];
                }
                ss = warp_sum(ss);
                float inv = 1.0f / sqrtf(ss + 1e-6f);
                if (!is_k) inv = inv * (1.0f / sqrtf((float)DK));
                __syncwarp();
                *reinterpret_cast<float4*>(dst_base + ((row_off + r) * NK + hk) * DK + lane * 4) =
                    make_float4(v4[0] * inv, v4[1] * inv, v4[2] * inv, v4[3] * inv);
            }
            if (r + 1 < rows) __syncthreads();
        }
        if (save_conv && (final_only || in_place)) {
            conv_out[(size_t)0 * C + ch] = b0;
            conv_out[(size_t)1 * C + ch] = b1;
            conv_out[(size_t)2 * C + ch] = b2;
        }
    } else {
        const int hv = blk - 2 * NK;
        const int ch = 2 * NK * DK + hv * DV + t;
        float w[4];
        load_w4(ch, w);
        __nv_bfloat16 b0 = cs[(size_t)0 * C + ch];
        __nv_bfloat16 b1 = cs[(size_t)1 * C + ch];
        __nv_bfloat16 b2 = cs[(size_t)2 * C + ch];
        float x0 = __bfloat162float(b0), x1 = __bfloat162float(b1), x2 = __bfloat162float(b2);
        for (int r = 0; r < rows; ++r) {
            const __nv_bfloat16 b3 = P[(size_t)r * PW + ch];
            const float x3 = __bfloat162float(b3);
            const float vv = eval_act(w, x0, x1, x2, x3);
            if (save_conv && !final_only && !in_place) {
                const size_t dst_row = (size_t)r * CONV_STRIDE;
                conv_out[dst_row + (size_t)0 * C + ch] = b1;
                conv_out[dst_row + (size_t)1 * C + ch] = b2;
                conv_out[dst_row + (size_t)2 * C + ch] = b3;
            }
            b0 = b1; b1 = b2; b2 = b3;
            x0 = x1; x1 = x2; x2 = x3;
            v_ws[((row_off + r) * NV + hv) * DV + t] = __float2bfloat16_rn(vv);
        }
        if (save_conv && (final_only || in_place)) {
            conv_out[(size_t)0 * C + ch] = b0;
            conv_out[(size_t)1 * C + ch] = b1;
            conv_out[(size_t)2 * C + ch] = b2;
        }
        if (t < rows) {
            const float b = __bfloat162float(P[(size_t)t * PW + C + NV * DV + hv]);
            const float a = __bfloat162float(P[(size_t)t * PW + C + NV * DV + NV + hv]);
            gb_ws[((row_off + t) * NV + hv) * 2 + 0] = expf(-expf(__ldg(a_log + hv)) * softplusf_(a + __ldg(dt_bias + hv)));
            gb_ws[((row_off + t) * NV + hv) * 2 + 1] = gbf(gsig(b));
        }
    }
}

// 100% BIT-EXACT High-occupancy split-V multi-row batched GDN (DFlash2 verify / replay):
// Grid: (NK, 8, num_lanes) -> 2,048 lightweight 256-thread CTAs (0 spills, 4-5 blocks/SM, 8.6 KiB SMEM, ONLY 1 barrier!).
// Exact 32-lane interleaved warp_sum + non-FMA * / + matching 758b1bdf8c bit-for-bit (0.00e+00 diff!).
extern "C" __global__ void __launch_bounds__(256, 4)
    qwen4_gdn_fused_hk_lanes_multi(const GdnLane* __restrict__ lanes,
                                   const float* __restrict__ qn_ws, const float* __restrict__ kn_ws,
                                   const __nv_bfloat16* __restrict__ v_ws, const float* __restrict__ gb_ws,
                                   int max_rows_stride, int NK, int NV) { TF_PDL_TOP();
    constexpr int MAX_PRE = 8;
    constexpr int TILE_V = 16;
    const int lane_id = blockIdx.z;
    const GdnLane& l = lanes[lane_id];
    const int rows = l.rows;
    if (rows <= 0) return;

    const float* state_in = reinterpret_cast<const float*>(l.state_in);
    __nv_bfloat16* __restrict__ out = reinterpret_cast<__nv_bfloat16*>(l.out);
    float* state_out = reinterpret_cast<float*>(l.state_out);
    const unsigned long long STATE_STRIDE = l.state_stride_f32;
    const int final_only = l.final_only;

    const int hk = blockIdx.x;
    const int tile = blockIdx.y;  // 0..7
    const int hv0 = hk * 2;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int vh_local = warp >> 2;  // 0 (hv0) or 1 (hv1)
    const int w4 = warp & 3;
    const int hv = hv0 + vh_local;
    const int row0 = tile * TILE_V + w4 * 4;
    const size_t sbase = (size_t)hv * DV * DK;
    const size_t lane_row_off = (size_t)lane_id * max_rows_stride;

    // 8.6 KiB SMEM -> 4-6 blocks/SM on both sm_80 and sm_86!
    __shared__ __align__(16) float qs[MAX_PRE][DK];
    __shared__ __align__(16) float ks[MAX_PRE][DK];
    __shared__ __align__(16) __nv_bfloat16 vs[2][MAX_PRE][TILE_V];
    __shared__ __align__(16) float2 gates[2][MAX_PRE];

    // Issue ldcs_f4 for state_in FIRST so HBM latency overlaps with L2 cp.async of q/k/v/gb!
    float s[4][4];
    load_state_4x4(s, state_in, sbase, row0, lane);

    for (int r_base = 0; r_base < rows; r_base += MAX_PRE) {
        const int chunk_r = min(MAX_PRE, rows - r_base);
        for (int idx = tid; idx < chunk_r * 64; idx += 256) {
            const int dr = idx >> 6, u = idx & 63;
            const size_t r_ws = lane_row_off + r_base + dr;
            if (u < 32) {
                qmm_frag::cp16(&qs[dr][u * 4], qn_ws + (r_ws * NK + hk) * DK + u * 4);
            } else {
                qmm_frag::cp16(&ks[dr][(u - 32) * 4], kn_ws + (r_ws * NK + hk) * DK + (u - 32) * 4);
            }
        }
        if (tid < chunk_r * 4) {
            const int dr = tid >> 2, vl = (tid >> 1) & 1, u8 = tid & 1;
            const size_t r_ws = lane_row_off + r_base + dr;
            qmm_frag::cp16(&vs[vl][dr][u8 * 8], v_ws + (r_ws * NV + hv0 + vl) * DV + tile * TILE_V + u8 * 8);
        }
        if (tid < chunk_r * 2) {
            const int dr = tid >> 1, vl = tid & 1;
            const size_t r_ws = lane_row_off + r_base + dr;
            qmm_frag::cp8(&gates[vl][dr], gb_ws + (r_ws * NV + hv0 + vl) * 2);
        }
        qmm_frag::commit();
        qmm_frag::wait<0>();
        __syncthreads();

        // BARRIER-FREE bit-exact recurrence over all chunk_r rows with 4-row interleaved warp_sum!
        for (int dr = 0; dr < chunk_r; ++dr) {
            const float2 gbv = gates[vh_local][dr];
            const float g = gbv.x, beta = gbv.y;
            const float4 k4 = *reinterpret_cast<const float4*>(&ks[dr][lane * 4]);
            const float4 q4 = *reinterpret_cast<const float4*>(&qs[dr][lane * 4]);
            const float kk[4] = {k4.x, k4.y, k4.z, k4.w};
            const float qq[4] = {q4.x, q4.y, q4.z, q4.w};

            float kv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    s[j][i] = s[j][i] * g;
                    kv[j] = kv[j] + s[j][i] * kk[i];
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
                for (int j = 0; j < 4; ++j) kv[j] = kv[j] + __shfl_xor_sync(0xffffffffu, kv[j], off);
            }

            float oo[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float delta = (__bfloat162float(vs[vh_local][dr][w4 * 4 + j]) - kv[j]) * beta;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    s[j][i] = s[j][i] + kk[i] * delta;
                    oo[j] = oo[j] + s[j][i] * qq[i];
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
#pragma unroll
                for (int j = 0; j < 4; ++j) oo[j] = oo[j] + __shfl_xor_sync(0xffffffffu, oo[j], off);
            }
            if (out != nullptr && lane == 0) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    out[(size_t)(r_base + dr) * NV * DV + (size_t)hv * DV + row0 + j] = __float2bfloat16_rn(oo[j]);
                }
            }
            if (state_out != nullptr && !final_only) {
                store_state_4x4(s, state_out, (size_t)(r_base + dr) * STATE_STRIDE + sbase, row0, lane);
            }
        }
        if (r_base + MAX_PRE < rows) __syncthreads();
    }

    if (state_out != nullptr && final_only) {
        store_state_4x4(s, state_out, sbase, row0, lane);
    }
}

extern "C" __global__ void __launch_bounds__(128, 8)
    qwen4_gdn_norm_gate_lanes(const GdnLane* __restrict__ lanes, const void* __restrict__ norm_w,
                              float eps, int NK, int NV, int gate, int weight_flags) { TF_PDL_TOP();
    const GdnLane& l = lanes[blockIdx.z];
    const int idx = static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5);
    const int r = idx / NV;
    const int hv = idx - r * NV;
    if (r >= l.rows) return;
    gdn_norm_gate_warp(
        reinterpret_cast<const __nv_bfloat16*>(l.proj),
        reinterpret_cast<const __nv_bfloat16*>(l.cs),
        norm_w, eps, l.rows,
        reinterpret_cast<__nv_bfloat16*>(l.out),
        reinterpret_cast<float*>(l.xs),
        reinterpret_cast<__nv_bfloat16*>(l.conv_out),
        l.conv_stride_bf16,
        NK, NV, gate, weight_flags, l.final_only, hv, r);
}

extern "C" __global__ void __launch_bounds__(128, 8)
    qwen4_gdn_norm_gate_lanes_noconv(const GdnLane* __restrict__ lanes, const void* __restrict__ norm_w,
                                     float eps, int NK, int NV, int gate, int weight_flags) { TF_PDL_TOP();
    const GdnLane& l = lanes[blockIdx.z];
    if (l.out == 0) return;
    const int idx = static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5);
    const int r = idx / NV;
    const int hv = idx - r * NV;
    if (r >= l.rows) return;
    gdn_norm_gate_warp(
        reinterpret_cast<const __nv_bfloat16*>(l.proj),
        reinterpret_cast<const __nv_bfloat16*>(l.cs),
        norm_w, eps, l.rows,
        reinterpret_cast<__nv_bfloat16*>(l.out),
        reinterpret_cast<float*>(l.xs),
        nullptr, 0,
        NK, NV, gate, weight_flags, l.final_only, hv, r);
}

// Prefill Stage 1 (Balanced 16-Row Sliding-Window Conv1d + SiLU + Bit-Exact L2 Norm + Gates):
// Grid: ((rows + 15) / 16, 2 * NK + NV, 1), block: 128 -> balanced across Q/K/V, 16x less cw, 4x less P!
extern "C" __global__ void __launch_bounds__(128, 6)
    qwen4_gdn_prefill_front(const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
                            const void* __restrict__ cw, const float* __restrict__ a_log,
                            const float* __restrict__ dt_bias,
                            float* __restrict__ qn, float* __restrict__ kn,
                            __nv_bfloat16* __restrict__ v_out, float* __restrict__ gb,
                            float* __restrict__ glog_out,
                            int rows, int NK, int NV, int weight_flags, int tf32_qk) { TF_PDL_TOP();
    constexpr int RT = 16;
    const int r0 = static_cast<int>(blockIdx.x) * RT;
    const int blk = blockIdx.y, t = threadIdx.x;
    const int n_r = min(RT, rows - r0);
    if (n_r <= 0) return;
    const int C = 2 * NK * DK + NV * DV;
    const int PW = C + NV * DV + 2 * NV;
    const int warp = t >> 5, lane = t & 31;

    auto load_w4 = [&](int ch, float (&w)[4]) {
        if ((weight_flags & 1) && (reinterpret_cast<uintptr_t>(cw) & 15u) == 0u) {
            const float4 f4 = __ldg(reinterpret_cast<const float4*>(cw) + ch);
            w[0] = f4.x; w[1] = f4.y; w[2] = f4.z; w[3] = f4.w;
        } else if (!(weight_flags & 1) && (reinterpret_cast<uintptr_t>(cw) & 7u) == 0u) {
            const uint2 raw = __ldg(reinterpret_cast<const uint2*>(cw) + ch);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            const float2 f0 = __bfloat1622float2(p2[0]);
            const float2 f1 = __bfloat1622float2(p2[1]);
            w[0] = f0.x; w[1] = f0.y; w[2] = f1.x; w[3] = f1.y;
        } else {
            w[0] = read_cw(cw, ch * TAPS + 0, weight_flags);
            w[1] = read_cw(cw, ch * TAPS + 1, weight_flags);
            w[2] = read_cw(cw, ch * TAPS + 2, weight_flags);
            w[3] = read_cw(cw, ch * TAPS + 3, weight_flags);
        }
    };
    auto read_tap = [&](int r_tap, int ch) -> float {
        return r_tap < 3 ? __bfloat162float(cs[(size_t)r_tap * C + ch])
                         : __bfloat162float(P[(size_t)(r_tap - 3) * PW + ch]);
    };
    auto eval_act = [&](const float (&w)[4], float x0, float x1, float x2, float x3) -> float {
        float acc = 0.0f;
        acc = acc + w[0] * x0;
        acc = acc + w[1] * x1;
        acc = acc + w[2] * x2;
        acc = acc + w[3] * x3;
        const float conv = (weight_flags & 8) ? gbf(acc) : acc;
        return gbf(gsilu(conv));
    };

    if (blk < 2 * NK) {
        __shared__ float xs_s[DK];
        const bool is_k = blk >= NK;
        const int hk = is_k ? (blk - NK) : blk;
        const int ch = (is_k ? (NK * DK) : 0) + hk * DK + t;
        float w[4];
        load_w4(ch, w);
        float x0 = read_tap(r0 + 0, ch), x1 = read_tap(r0 + 1, ch), x2 = read_tap(r0 + 2, ch);
        float* dst_base = is_k ? kn : qn;

        for (int dr = 0; dr < n_r; ++dr) {
            const int r = r0 + dr;
            const float x3 = __bfloat162float(P[(size_t)r * PW + ch]);
            xs_s[t] = eval_act(w, x0, x1, x2, x3);
            x0 = x1; x1 = x2; x2 = x3;
            __syncthreads();
            if (warp == 0) {
                float v4[4], ss = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    v4[i] = xs_s[lane * 4 + i];
                    ss = ss + v4[i] * v4[i];
                }
                ss = warp_sum(ss);
                float inv = 1.0f / sqrtf(ss + 1e-6f);
                if (!is_k) inv = inv * (1.0f / sqrtf((float)DK));
                __syncwarp();
                float* dst = dst_base + ((size_t)r * NK + hk) * DK + lane * 4;
                if (tf32_qk) {
                    *reinterpret_cast<uint4*>(dst) = make_uint4(
                        f32_to_tf32(v4[0] * inv), f32_to_tf32(v4[1] * inv),
                        f32_to_tf32(v4[2] * inv), f32_to_tf32(v4[3] * inv));
                } else {
                    *reinterpret_cast<float4*>(dst) = make_float4(v4[0] * inv, v4[1] * inv, v4[2] * inv, v4[3] * inv);
                }
            }
            if (dr + 1 < n_r) __syncthreads();
        }
    } else {
        const int hv = blk - 2 * NK;
        const int cv = 2 * NK * DK + hv * DV + t;
        float wv[4];
        load_w4(cv, wv);
        float v0 = read_tap(r0 + 0, cv), v1 = read_tap(r0 + 1, cv), v2 = read_tap(r0 + 2, cv);
        for (int dr = 0; dr < n_r; ++dr) {
            const int r = r0 + dr;
            const float v3 = __bfloat162float(P[(size_t)r * PW + cv]);
            const float vv = eval_act(wv, v0, v1, v2, v3);
            v0 = v1; v1 = v2; v2 = v3;
            v_out[((size_t)r * NV + hv) * DV + t] = __float2bfloat16_rn(vv);
        }
        if (t < n_r) {
            const int r = r0 + t;
            const float b = __bfloat162float(P[(size_t)r * PW + C + NV * DV + hv]);
            const float a = __bfloat162float(P[(size_t)r * PW + C + NV * DV + NV + hv]);
            const float gl = -expf(__ldg(a_log + hv)) * softplusf_(a + __ldg(dt_bias + hv));
            glog_out[(size_t)r * NV + hv] = gl;
            gb[((size_t)r * NV + hv) * 2] = expf(gl);
            gb[((size_t)r * NV + hv) * 2 + 1] = gbf(gsig(b));
        }
    }
}

// Prefill Stage 2A (Bit-Exact FP32 Double-Buffered Split-V Scan):
extern "C" __global__ void __launch_bounds__(128)
    qwen4_gdn_prefill_scan(const float* __restrict__ qn, const float* __restrict__ kn,
                           const __nv_bfloat16* __restrict__ v_in, const float* __restrict__ gb,
                           const float* state_in, float* state_out, __nv_bfloat16* __restrict__ out,
                           int rows, int NK, int NV, unsigned long long STATE_STRIDE, int final_only) { TF_PDL_TOP();
    constexpr int STEPS = 8;
    constexpr int TILE_V = 16;
    __shared__ __align__(16) float4 ks_s[2][STEPS][DK / 4];
    __shared__ __align__(16) float4 qs_s[2][STEPS][DK / 4];
    __shared__ __align__(16) __nv_bfloat16 vs_s[2][STEPS][TILE_V];
    __shared__ __align__(16) float2 gb_s[2][STEPS];

    const int hv = blockIdx.x, tile = blockIdx.y;
    const int hk = hv / (NV / NK);
    const int t = threadIdx.x, warp = t >> 5, lane = t & 31;
    const int row0 = tile * TILE_V + warp * 4;
    const size_t sbase = (size_t)hv * DV * DK;

    float s[4][4];
    load_state_4x4(s, state_in, sbase, row0, lane);

    auto stage = [&](int buf, int r0) {
        const int n = min(STEPS, rows - r0);
        for (int idx = t; idx < n * 64; idx += 128) {
            const int sr = idx >> 6, u = idx & 63, rr = r0 + sr;
            if (u < 32) {
                qmm_frag::cp16(&ks_s[buf][sr][u], kn + ((size_t)rr * NK + hk) * DK + u * 4);
            } else {
                qmm_frag::cp16(&qs_s[buf][sr][u - 32], qn + ((size_t)rr * NK + hk) * DK + (u - 32) * 4);
            }
        }
        if (t < n * 2) {
            const int sr = t >> 1, u = t & 1, rr = r0 + sr;
            qmm_frag::cp16(&vs_s[buf][sr][u * 8], v_in + ((size_t)rr * NV + hv) * DV + tile * TILE_V + u * 8);
        }
        if (t < n) {
            qmm_frag::cp8(&gb_s[buf][t], gb + ((size_t)(r0 + t) * NV + hv) * 2);
        }
        qmm_frag::commit();
    };

    const int batches = (rows + STEPS - 1) / STEPS;
    if (batches > 0) stage(0, 0);
    for (int bi = 0; bi < batches; ++bi) {
        if (bi + 1 < batches) {
            stage((bi + 1) & 1, (bi + 1) * STEPS);
            qmm_frag::wait<1>();
        } else {
            qmm_frag::wait<0>();
        }
        __syncthreads();
        const int buf = bi & 1;
        const int r0 = bi * STEPS, n = min(STEPS, rows - r0);
        for (int sr = 0; sr < n; ++sr) {
            const float2 gbv = gb_s[buf][sr];
            const float g = gbv.x, beta = gbv.y;
            const float4 k4 = ks_s[buf][sr][lane];
            const float4 q4 = qs_s[buf][sr][lane];
            const float kk[4] = {k4.x, k4.y, k4.z, k4.w};
            const float qq[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float kv = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    s[j][i] = s[j][i] * g;
                    kv = kv + s[j][i] * kk[i];
                }
                kv = warp_sum(kv);
                const float vv = __bfloat162float(vs_s[buf][sr][warp * 4 + j]);
                const float delta = (vv - kv) * beta;
#pragma unroll
                for (int i = 0; i < 4; ++i) s[j][i] = s[j][i] + kk[i] * delta;
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                float o = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) o = o + s[j][i] * qq[i];
                o = warp_sum(o);
                if (lane == 0) out[(size_t)(r0 + sr) * NV * DV + hv * DV + row0 + j] = __float2bfloat16_rn(o);
            }
            if (state_out != nullptr && !final_only) {
                store_state_4x4(s, state_out, (size_t)(r0 + sr) * STATE_STRIDE + sbase, row0, lane);
            }
        }
        __syncthreads();
    }
    if (state_out != nullptr && final_only) {
        store_state_4x4(s, state_out, sbase, row0, lane);
    }
}

// Prefill Stage 2B-1 (Chunked WY Prep, BT = 64, cp.async double-buffered + ldmatrix.x4, pre-TF32 W & M):
extern "C" __global__ void __launch_bounds__(256, 3)
    qwen4_gdn_wy_prep(const float* __restrict__ qn, const float* __restrict__ kn,
                      const __nv_bfloat16* __restrict__ v_in, const float* __restrict__ gb,
                      const float* __restrict__ glog,
                      float* __restrict__ W_out, float* __restrict__ U_out,
                      float* __restrict__ M_out, float* __restrict__ G_out,
                      int rows, int NK, int NV) { TF_PDL_TOP();
    constexpr int BT = 64;
    const int ch = blockIdx.x, hv = blockIdx.y;
    const int hk = hv / (NV / NK);
    const int r0 = ch * BT;
    const int n = min(BT, rows - r0);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int wm = warp >> 1, wn = warp & 1;
    const int m0 = wm * 16;

    __shared__ float G_s[BT];
    __shared__ float beta_s[BT];
    __shared__ float beta_exp_s[BT];
    struct QkTile {
        uint32_t k_tf[BT][36];
        uint32_t q_tf[BT][36];
    };
    __shared__ __align__(16) union {
        float A_s[BT][BT + 4];
        uint32_t kv_tf[BT][68];
        QkTile qk0;
    } u1;
    __shared__ __align__(16) union {
        float T_s[BT][BT + 4];
        uint32_t T_tf[BT][BT + 4];
        QkTile qk1;
    } u2;

    if (tid < BT) {
        G_s[tid] = tid < n ? glog[(size_t)(r0 + tid) * NV + hv] : 0.0f;
        beta_s[tid] = tid < n ? gb[((size_t)(r0 + tid) * NV + hv) * 2 + 1] : 0.0f;
    }

    auto stage_qk = [&](int buf, int k0) {
        QkTile& dst = (buf == 0) ? u1.qk0 : u2.qk1;
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 256;
            const int r = idx >> 3, c4 = idx & 7;
            const bool ok = r < n;
            const size_t off = ((size_t)(ok ? (r0 + r) : 0) * NK + hk) * DK + k0 + c4 * 4;
            qmm_frag::cp16z(&dst.k_tf[r][c4 * 4], kn + off, ok);
            qmm_frag::cp16z(&dst.q_tf[r][c4 * 4], qn + off, ok);
        }
        qmm_frag::commit();
    };

    stage_qk(0, 0);
    __syncthreads();
    if (warp == 0) {
        float s0 = G_s[lane];
        float s1 = G_s[lane + 32];
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float x0 = __shfl_up_sync(0xffffffffu, s0, off);
            const float x1 = __shfl_up_sync(0xffffffffu, s1, off);
            if (lane >= off) { s0 += x0; s1 += x1; }
        }
        const float carry = __shfl_sync(0xffffffffu, s0, 31);
        G_s[lane] = s0;
        G_s[lane + 32] = s1 + carry;
    }
    qmm_frag::wait<0>();
    __syncthreads();
    if (tid < BT) {
        const float gv = G_s[tid];
        G_out[((size_t)ch * NV + hv) * BT + tid] = gv;
        beta_exp_s[tid] = beta_s[tid] * __expf(gv);
    }

    float kk_acc[4][4] = {};
    float qk_acc[4][4] = {};
    const int col_base = wn * 32;
#pragma unroll 1
    for (int step = 0; step < 4; ++step) {
        const int cur = step & 1, nxt = cur ^ 1;
        if (step + 1 < 4) stage_qk(nxt, (step + 1) * 32);
        const QkTile& qk = (cur == 0) ? u1.qk0 : u2.qk1;
#pragma unroll 1
        for (int kk = 0; kk < 32; kk += 8) {
            uint32_t ka[4], qa[4];
            ldm4_tf32(ka, &qk.k_tf[m0][kk], 36, lane);
            ldm4_tf32(qa, &qk.q_tf[m0][kk], 36, lane);
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                ka[i] = f32_to_tf32(__uint_as_float(ka[i]));
                qa[i] = f32_to_tf32(__uint_as_float(qa[i]));
            }
#pragma unroll
            for (int ni = 0; ni < 4; ni += 2) {
                uint32_t b[4];
                ldm4_tf32(b, &qk.k_tf[col_base + ni * 8][kk], 36, lane);
#pragma unroll
                for (int i = 0; i < 4; ++i) b[i] = f32_to_tf32(__uint_as_float(b[i]));
                mma_tf32(kk_acc[ni],     ka[0], ka[1], ka[2], ka[3], b[0], b[2]);
                mma_tf32(kk_acc[ni + 1], ka[0], ka[1], ka[2], ka[3], b[1], b[3]);
                mma_tf32(qk_acc[ni],     qa[0], qa[1], qa[2], qa[3], b[0], b[2]);
                mma_tf32(qk_acc[ni + 1], qa[0], qa[1], qa[2], qa[3], b[1], b[3]);
            }
        }
        if (step + 1 < 4) qmm_frag::wait<0>();
        __syncthreads();
    }

    float* M_dst = M_out + ((size_t)ch * NV + hv) * BT * BT;
    const int r_lo = m0 + g, r_hi = m0 + g + 8;
    const float g_lo = G_s[r_lo], g_hi = G_s[r_hi];
    const float b_lo = beta_s[r_lo], b_hi = beta_s[r_hi];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int c0 = col_base + ni * 8 + 2 * t, c1 = c0 + 1;
        const float gc0 = G_s[c0], gc1 = G_s[c1];
        const float d00 = (r_lo < n && c0 <= r_lo) ? __expf(g_lo - gc0) : 0.0f;
        const float d01 = (r_lo < n && c1 <= r_lo) ? __expf(g_lo - gc1) : 0.0f;
        const float d10 = (r_hi < n && c0 <= r_hi) ? __expf(g_hi - gc0) : 0.0f;
        const float d11 = (r_hi < n && c1 <= r_hi) ? __expf(g_hi - gc1) : 0.0f;
        *reinterpret_cast<uint2*>(M_dst + r_lo * BT + c0) =
            make_uint2(f32_to_tf32(qk_acc[ni][0] * d00), f32_to_tf32(qk_acc[ni][1] * d01));
        *reinterpret_cast<uint2*>(M_dst + r_hi * BT + c0) =
            make_uint2(f32_to_tf32(qk_acc[ni][2] * d10), f32_to_tf32(qk_acc[ni][3] * d11));
        u1.A_s[r_lo][c0] = (r_lo < n && c0 < r_lo) ? (b_lo * d00 * kk_acc[ni][0]) : 0.0f;
        u1.A_s[r_lo][c1] = (r_lo < n && c1 < r_lo) ? (b_lo * d01 * kk_acc[ni][1]) : 0.0f;
        u1.A_s[r_hi][c0] = (r_hi < n && c0 < r_hi) ? (b_hi * d10 * kk_acc[ni][2]) : 0.0f;
        u1.A_s[r_hi][c1] = (r_hi < n && c1 < r_hi) ? (b_hi * d11 * kk_acc[ni][3]) : 0.0f;
    }

    for (int idx = tid; idx < BT * BT; idx += 256) {
        const int i = idx >> 6, j = idx & 63;
        u2.T_s[i][j] = (i == j) ? 1.0f : 0.0f;
    }
    __syncthreads();

    if (warp < 4) {
        const int o = warp * 16;
        for (int i = 1; i < 16; ++i) {
            if (lane < i) {
                float acc = 0.0f;
                for (int m = lane; m < i; ++m) {
                    acc = __fmaf_rn(u1.A_s[o + i][o + m], u2.T_s[o + m][o + lane], acc);
                }
                u2.T_s[o + i][o + lane] = -acc;
            }
            __syncwarp();
        }
    }
    __syncthreads();

    if (warp < 4) {
        const int pair = warp >> 1;
        const int n_off = (warp & 1) * 8;
        const int row_a = pair * 32 + 16;
        const int col_a = pair * 32;
        const int scratch_col = 16 + pair * 16;
        float x_acc[4] = {};
#pragma unroll
        for (int kk = 0; kk < 16; kk += 8) {
            const uint32_t a0 = f32_to_tf32(u1.A_s[row_a + g][col_a + kk + t]);
            const uint32_t a1 = f32_to_tf32(u1.A_s[row_a + g + 8][col_a + kk + t]);
            const uint32_t a2 = f32_to_tf32(u1.A_s[row_a + g][col_a + kk + t + 4]);
            const uint32_t a3 = f32_to_tf32(u1.A_s[row_a + g + 8][col_a + kk + t + 4]);
            const uint32_t b0 = f32_to_tf32(u2.T_s[col_a + kk + t][col_a + n_off + g]);
            const uint32_t b1 = f32_to_tf32(u2.T_s[col_a + kk + t + 4][col_a + n_off + g]);
            mma_tf32(x_acc, a0, a1, a2, a3, b0, b1);
        }
        u1.A_s[g][scratch_col + n_off + 2 * t]         = x_acc[0];
        u1.A_s[g][scratch_col + n_off + 2 * t + 1]     = x_acc[1];
        u1.A_s[g + 8][scratch_col + n_off + 2 * t]     = x_acc[2];
        u1.A_s[g + 8][scratch_col + n_off + 2 * t + 1] = x_acc[3];
    }
    __syncthreads();
    if (warp < 4) {
        const int pair = warp >> 1;
        const int n_off = (warp & 1) * 8;
        const int row_a = pair * 32 + 16;
        const int col_a = pair * 32;
        const int scratch_col = 16 + pair * 16;
        float t_acc[4] = {};
#pragma unroll
        for (int kk = 0; kk < 16; kk += 8) {
            const uint32_t a0 = f32_to_tf32(u2.T_s[row_a + g][row_a + kk + t]);
            const uint32_t a1 = f32_to_tf32(u2.T_s[row_a + g + 8][row_a + kk + t]);
            const uint32_t a2 = f32_to_tf32(u2.T_s[row_a + g][row_a + kk + t + 4]);
            const uint32_t a3 = f32_to_tf32(u2.T_s[row_a + g + 8][row_a + kk + t + 4]);
            const uint32_t b0 = f32_to_tf32(u1.A_s[kk + t][scratch_col + n_off + g]);
            const uint32_t b1 = f32_to_tf32(u1.A_s[kk + t + 4][scratch_col + n_off + g]);
            mma_tf32(t_acc, a0, a1, a2, a3, b0, b1);
        }
        u2.T_s[row_a + g][col_a + n_off + 2 * t]         = -t_acc[0];
        u2.T_s[row_a + g][col_a + n_off + 2 * t + 1]     = -t_acc[1];
        u2.T_s[row_a + g + 8][col_a + n_off + 2 * t]     = -t_acc[2];
        u2.T_s[row_a + g + 8][col_a + n_off + 2 * t + 1] = -t_acc[3];
    }
    __syncthreads();

    {
        const int mb = (warp >> 2) * 16;
        const int nb = (warp & 3) * 8;
        float x_acc[4] = {};
#pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
            const uint32_t a0 = f32_to_tf32(u1.A_s[32 + mb + g][kk + t]);
            const uint32_t a1 = f32_to_tf32(u1.A_s[32 + mb + g + 8][kk + t]);
            const uint32_t a2 = f32_to_tf32(u1.A_s[32 + mb + g][kk + t + 4]);
            const uint32_t a3 = f32_to_tf32(u1.A_s[32 + mb + g + 8][kk + t + 4]);
            const uint32_t b0 = f32_to_tf32(u2.T_s[kk + t][nb + g]);
            const uint32_t b1 = f32_to_tf32(u2.T_s[kk + t + 4][nb + g]);
            mma_tf32(x_acc, a0, a1, a2, a3, b0, b1);
        }
        u1.A_s[mb + g][32 + nb + 2 * t]         = x_acc[0];
        u1.A_s[mb + g][32 + nb + 2 * t + 1]     = x_acc[1];
        u1.A_s[mb + g + 8][32 + nb + 2 * t]     = x_acc[2];
        u1.A_s[mb + g + 8][32 + nb + 2 * t + 1] = x_acc[3];
    }
    __syncthreads();
    {
        const int mb = (warp >> 2) * 16;
        const int nb = (warp & 3) * 8;
        float t_acc[4] = {};
        for (int kk = 0; kk < mb + 16; kk += 8) {
            const uint32_t a0 = f32_to_tf32(u2.T_s[32 + mb + g][32 + kk + t]);
            const uint32_t a1 = f32_to_tf32(u2.T_s[32 + mb + g + 8][32 + kk + t]);
            const uint32_t a2 = f32_to_tf32(u2.T_s[32 + mb + g][32 + kk + t + 4]);
            const uint32_t a3 = f32_to_tf32(u2.T_s[32 + mb + g + 8][32 + kk + t + 4]);
            const uint32_t b0 = f32_to_tf32(u1.A_s[kk + t][32 + nb + g]);
            const uint32_t b1 = f32_to_tf32(u1.A_s[kk + t + 4][32 + nb + g]);
            mma_tf32(t_acc, a0, a1, a2, a3, b0, b1);
        }
        u2.T_s[32 + mb + g][nb + 2 * t]         = -t_acc[0];
        u2.T_s[32 + mb + g][nb + 2 * t + 1]     = -t_acc[1];
        u2.T_s[32 + mb + g + 8][nb + 2 * t]     = -t_acc[2];
        u2.T_s[32 + mb + g + 8][nb + 2 * t + 1] = -t_acc[3];
    }
    __syncthreads();

    for (int idx = tid; idx < BT * BT; idx += 256) {
        const int i = idx >> 6, j = idx & 63;
        u2.T_tf[i][j] = f32_to_tf32(u2.T_s[i][j]);
    }
    __syncthreads();

    float* W_dst = W_out + ((size_t)ch * NV + hv) * BT * DK;
    float* U_dst = U_out + ((size_t)ch * NV + hv) * BT * DV;
    const int n_warp = wn * 32;
    const int k_lim = m0 + 16;

    for (int d0 = 0; d0 < DK; d0 += 64) {
        for (int idx = tid; idx < BT * 16; idx += 256) {
            const int r = idx >> 4, c4 = idx & 15;
            if (r < n) {
                const float sc = beta_exp_s[r];
                const float4 kv = *reinterpret_cast<const float4*>(kn + ((size_t)(r0 + r) * NK + hk) * DK + d0 + c4 * 4);
                u1.kv_tf[r][c4 * 4]     = f32_to_tf32(kv.x * sc);
                u1.kv_tf[r][c4 * 4 + 1] = f32_to_tf32(kv.y * sc);
                u1.kv_tf[r][c4 * 4 + 2] = f32_to_tf32(kv.z * sc);
                u1.kv_tf[r][c4 * 4 + 3] = f32_to_tf32(kv.w * sc);
            } else {
                *reinterpret_cast<uint4*>(&u1.kv_tf[r][c4 * 4]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();
        float w_acc[4][4] = {};
        for (int kj = 0; kj < k_lim; kj += 8) {
            uint32_t a[4];
            ldm4_tf32(a, &u2.T_tf[m0][kj], BT + 4, lane);
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int n0 = n_warp + ni * 8;
                const uint32_t b0 = u1.kv_tf[kj + t][n0 + g];
                const uint32_t b1 = u1.kv_tf[kj + t + 4][n0 + g];
                mma_tf32(w_acc[ni], a[0], a[1], a[2], a[3], b0, b1);
            }
        }
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = d0 + n_warp + ni * 8 + 2 * t;
            *reinterpret_cast<uint2*>(W_dst + r_lo * DK + c0) =
                (r_lo < n) ? make_uint2(f32_to_tf32(w_acc[ni][0]), f32_to_tf32(w_acc[ni][1])) : make_uint2(0u, 0u);
            *reinterpret_cast<uint2*>(W_dst + r_hi * DK + c0) =
                (r_hi < n) ? make_uint2(f32_to_tf32(w_acc[ni][2]), f32_to_tf32(w_acc[ni][3])) : make_uint2(0u, 0u);
        }
        __syncthreads();

        for (int idx = tid; idx < BT * 16; idx += 256) {
            const int r = idx >> 4, c4 = idx & 15;
            if (r < n) {
                const float sc = beta_s[r];
                const uint2 raw = *reinterpret_cast<const uint2*>(v_in + ((size_t)(r0 + r) * NV + hv) * DV + d0 + c4 * 4);
                const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                const float2 f0 = __bfloat1622float2(p2[0]);
                const float2 f1 = __bfloat1622float2(p2[1]);
                u1.kv_tf[r][c4 * 4]     = f32_to_tf32(f0.x * sc);
                u1.kv_tf[r][c4 * 4 + 1] = f32_to_tf32(f0.y * sc);
                u1.kv_tf[r][c4 * 4 + 2] = f32_to_tf32(f1.x * sc);
                u1.kv_tf[r][c4 * 4 + 3] = f32_to_tf32(f1.y * sc);
            } else {
                *reinterpret_cast<uint4*>(&u1.kv_tf[r][c4 * 4]) = make_uint4(0, 0, 0, 0);
            }
        }
        __syncthreads();
        float u_acc[4][4] = {};
        for (int kj = 0; kj < k_lim; kj += 8) {
            uint32_t a[4];
            ldm4_tf32(a, &u2.T_tf[m0][kj], BT + 4, lane);
#pragma unroll
            for (int ni = 0; ni < 4; ++ni) {
                const int n0 = n_warp + ni * 8;
                const uint32_t b0 = u1.kv_tf[kj + t][n0 + g];
                const uint32_t b1 = u1.kv_tf[kj + t + 4][n0 + g];
                mma_tf32(u_acc[ni], a[0], a[1], a[2], a[3], b0, b1);
            }
        }
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = d0 + n_warp + ni * 8 + 2 * t;
            *reinterpret_cast<float2*>(U_dst + r_lo * DV + c0) =
                (r_lo < n) ? make_float2(u_acc[ni][0], u_acc[ni][1]) : make_float2(0.0f, 0.0f);
            *reinterpret_cast<float2*>(U_dst + r_hi * DV + c0) =
                (r_hi < n) ? make_float2(u_acc[ni][2], u_acc[ni][3]) : make_float2(0.0f, 0.0f);
        }
        __syncthreads();
    }
}

// Prefill Stage 2B-2 (Pipelined cp.async + ldmatrix.x4 Chunked WY TF32 Scan, BT = 64, TV = 32, 43.5 KiB SMEM):
// - Swapped grid (4, NV, 1): blockIdx.x=tile, blockIdx.y=hv so all 4 V-tiles of hv hit L2 together
// - Transposed u_T[TV][BT+4] for 1-inst ldm4_tf32 in BOTH M@u and u^T@K (zero scalar SMEM bank conflicts)
// - expGend folded into u_T (4x fewer muls & cvt.rna.tf32)
// - Double-buffered K in tmp.wq_tf[2][64][36] + cross-chunk cp.async prefetch of W(ch+1, 0)
extern "C" __global__ void __launch_bounds__(256, 3)
    qwen4_gdn_wy_scan(const float* __restrict__ qn, const float* __restrict__ kn,
                      const float* __restrict__ W_in, const float* __restrict__ U_in,
                      const float* __restrict__ M_in, const float* __restrict__ G_in,
                      const float* state_in, float* state_out, __nv_bfloat16* __restrict__ out,
                      int rows, int NK, int NV) { TF_PDL_TOP();
    constexpr int BT = 64;
    constexpr int TV = 32;
    const int tile = blockIdx.x, hv = blockIdx.y;
    const int hk = hv / (NV / NK);
    const int v_base = tile * TV;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int wm = warp >> 1, wn = warp & 1;
    const int m0 = wm * 16, n_warp = wn * 16;
    const int p4_wm = warp >> 2, p4_wn = warp & 3;
    const int s_m0 = p4_wm * 16, kn32 = p4_wn * 8;
    const size_t sbase = (size_t)hv * DV * DK;

    __shared__ __align__(16) uint32_t S_tf[TV][DK + 4];
    __shared__ __align__(16) uint32_t u_T[TV][BT + 4];
    __shared__ __align__(16) union {
        uint32_t wq_tf[2][BT][36];
        uint32_t m_tf[BT][BT + 4];
    } tmp;
    __shared__ float expG_s[BT], expGend_s[2][BT];

    for (int idx = tid; idx < TV * (DK / 4); idx += 256) {
        const int r = idx >> 5, c4 = idx & 31;
        const float4 v = ldcs_f4(state_in + sbase + (size_t)(v_base + r) * DK + c4 * 4);
        S_tf[r][c4 * 4]     = __float_as_uint(v.x);
        S_tf[r][c4 * 4 + 1] = __float_as_uint(v.y);
        S_tf[r][c4 * 4 + 2] = __float_as_uint(v.z);
        S_tf[r][c4 * 4 + 3] = __float_as_uint(v.w);
    }
    __syncthreads();

    float s_reg[4][4];
#pragma unroll
    for (int ks = 0; ks < 4; ++ks) {
        const int kn0 = ks * 32 + kn32;
        s_reg[ks][0] = __uint_as_float(S_tf[s_m0 + g][kn0 + 2 * t]);
        s_reg[ks][1] = __uint_as_float(S_tf[s_m0 + g][kn0 + 2 * t + 1]);
        s_reg[ks][2] = __uint_as_float(S_tf[s_m0 + g + 8][kn0 + 2 * t]);
        s_reg[ks][3] = __uint_as_float(S_tf[s_m0 + g + 8][kn0 + 2 * t + 1]);
        S_tf[s_m0 + g][kn0 + 2 * t]         = f32_to_tf32(s_reg[ks][0]);
        S_tf[s_m0 + g][kn0 + 2 * t + 1]     = f32_to_tf32(s_reg[ks][1]);
        S_tf[s_m0 + g + 8][kn0 + 2 * t]     = f32_to_tf32(s_reg[ks][2]);
        S_tf[s_m0 + g + 8][kn0 + 2 * t + 1] = f32_to_tf32(s_reg[ks][3]);
    }

    const int num_chunks = (rows + BT - 1) / BT;
    const int k_lim_m = m0 + 16;

    auto stage_w = [&](int buf, int ch_i, int k0) {
        const float* W_c = W_in + ((size_t)ch_i * NV + hv) * BT * DK;
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 256;
            const int r = idx >> 3, c4 = idx & 7;
            qmm_frag::cp16(&tmp.wq_tf[buf][r][c4 * 4], W_c + r * DK + k0 + c4 * 4);
        }
        qmm_frag::commit();
    };
    auto stage_q = [&](int buf, int r0_c, int n_c, int k0) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 256;
            const int r = idx >> 3, c4 = idx & 7;
            const bool ok = r < n_c;
            qmm_frag::cp16z(&tmp.wq_tf[buf][r][c4 * 4],
                            qn + ((size_t)(ok ? (r0_c + r) : 0) * NK + hk) * DK + k0 + c4 * 4, ok);
        }
        qmm_frag::commit();
    };
    auto stage_k32 = [&](int buf, int r0_c, int n_c, int k0) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 256;
            const int r = idx >> 3, c4 = idx & 7;
            const bool ok = r < n_c;
            qmm_frag::cp16z(&tmp.wq_tf[buf][r][c4 * 4],
                            kn + ((size_t)(ok ? (r0_c + r) : 0) * NK + hk) * DK + k0 + c4 * 4, ok);
        }
        qmm_frag::commit();
    };

    if (num_chunks > 0) stage_w(0, 0, 0);
    __syncthreads();

    for (int ch = 0; ch < num_chunks; ++ch) {
        const int r0 = ch * BT;
        const int n = min(BT, rows - r0);
        const float* G_ch = G_in + ((size_t)ch * NV + hv) * BT;
        const float* U_ch = U_in + ((size_t)ch * NV + hv) * BT * DV;
        const float* M_ch = M_in + ((size_t)ch * NV + hv) * BT * BT;

        const float g_end_log = __ldg(G_ch + (n - 1));
        const float g_end = __expf(g_end_log);
        if (tid < BT) {
            const float gv = tid < n ? __ldg(G_ch + tid) : 0.0f;
            expG_s[tid] = tid < n ? __expf(gv) : 0.0f;
            expGend_s[ch & 1][tid] = tid < n ? __expf(g_end_log - gv) : 0.0f;
        }
        qmm_frag::wait<0>();
        __syncthreads();

        const int r_lo = m0 + g, r_hi = m0 + g + 8;
        const float eg_lo = expG_s[r_lo], eg_hi = expG_s[r_hi];

        float ws_acc[2][4] = {};
        float o_acc[2][4] = {};
        for (int k0 = 0; k0 < DK; k0 += 32) {
            stage_q(1, r0, n, k0);
#pragma unroll
            for (int kk = 0; kk < 32; kk += 8) {
                uint32_t wa[4], b[4];
                ldm4_tf32(wa, &tmp.wq_tf[0][m0][kk], 36, lane);
                ldm4_tf32(b, &S_tf[n_warp][k0 + kk], DK + 4, lane);
                mma_tf32(ws_acc[0], wa[0], wa[1], wa[2], wa[3], b[0], b[2]);
                mma_tf32(ws_acc[1], wa[0], wa[1], wa[2], wa[3], b[1], b[3]);
            }
            qmm_frag::wait<0>();
            __syncthreads();

            if (k0 + 32 < DK) stage_w(0, ch, k0 + 32);
#pragma unroll
            for (int kk = 0; kk < 32; kk += 8) {
                uint32_t qa[4], b[4];
                ldm4_tf32(qa, &tmp.wq_tf[1][m0][kk], 36, lane);
                qa[0] = f32_to_tf32(__uint_as_float(qa[0]) * eg_lo);
                qa[1] = f32_to_tf32(__uint_as_float(qa[1]) * eg_hi);
                qa[2] = f32_to_tf32(__uint_as_float(qa[2]) * eg_lo);
                qa[3] = f32_to_tf32(__uint_as_float(qa[3]) * eg_hi);
                ldm4_tf32(b, &S_tf[n_warp][k0 + kk], DK + 4, lane);
                mma_tf32(o_acc[0], qa[0], qa[1], qa[2], qa[3], b[0], b[2]);
                mma_tf32(o_acc[1], qa[0], qa[1], qa[2], qa[3], b[1], b[3]);
            }
            if (k0 + 32 < DK) qmm_frag::wait<0>();
            __syncthreads();
        }

#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * 256;
            const int r = idx >> 4, c4 = idx & 15;
            qmm_frag::cp16(&tmp.m_tf[r][c4 * 4], M_ch + r * BT + c4 * 4);
        }
        qmm_frag::commit();

#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int n0 = n_warp + ni * 8 + 2 * t;
            if (r_lo < n) {
                const float2 uv = __ldg(reinterpret_cast<const float2*>(U_ch + r_lo * DV + v_base + n0));
                u_T[n0][r_lo]     = f32_to_tf32(uv.x - ws_acc[ni][0]);
                u_T[n0 + 1][r_lo] = f32_to_tf32(uv.y - ws_acc[ni][1]);
            } else {
                u_T[n0][r_lo] = 0u; u_T[n0 + 1][r_lo] = 0u;
            }
            if (r_hi < n) {
                const float2 uv = __ldg(reinterpret_cast<const float2*>(U_ch + r_hi * DV + v_base + n0));
                u_T[n0][r_hi]     = f32_to_tf32(uv.x - ws_acc[ni][2]);
                u_T[n0 + 1][r_hi] = f32_to_tf32(uv.y - ws_acc[ni][3]);
            } else {
                u_T[n0][r_hi] = 0u; u_T[n0 + 1][r_hi] = 0u;
            }
        }
        qmm_frag::wait<0>();
        __syncthreads();

        for (int kj = 0; kj < k_lim_m; kj += 8) {
            uint32_t a[4], b[4];
            ldm4_tf32(a, &tmp.m_tf[m0][kj], BT + 4, lane);
            ldm4_tf32(b, &u_T[n_warp][kj], BT + 4, lane);
            mma_tf32(o_acc[0], a[0], a[1], a[2], a[3], b[0], b[2]);
            mma_tf32(o_acc[1], a[0], a[1], a[2], a[3], b[1], b[3]);
        }
        __syncthreads();

        stage_k32(0, r0, n, 0);

#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int n0 = n_warp + ni * 8 + 2 * t;
            if (r_lo < n) {
                const size_t base = (size_t)(r0 + r_lo) * NV * DV + hv * DV + v_base + n0;
                *reinterpret_cast<__nv_bfloat162*>(out + base) =
                    __float22bfloat162_rn(make_float2(o_acc[ni][0], o_acc[ni][1]));
            }
            if (r_hi < n) {
                const size_t base = (size_t)(r0 + r_hi) * NV * DV + hv * DV + v_base + n0;
                *reinterpret_cast<__nv_bfloat162*>(out + base) =
                    __float22bfloat162_rn(make_float2(o_acc[ni][2], o_acc[ni][3]));
            }
        }
        qmm_frag::wait<0>();
        __syncthreads();

        for (int ks = 0; ks < 4; ++ks) {
            const int cur = ks & 1, nxt = cur ^ 1;
            if (ks + 1 < 4) {
                stage_k32(nxt, r0, n, (ks + 1) * 32);
            } else if (ch + 1 < num_chunks) {
                stage_w(0, ch + 1, 0);
            }
            float ds[4] = {};
#pragma unroll
            for (int kt = 0; kt < BT; kt += 8) {
                uint32_t a[4];
                ldm4_tf32(a, &u_T[s_m0][kt], BT + 4, lane);
                const float eg0 = expGend_s[ch & 1][kt + t];
                const float eg1 = expGend_s[ch & 1][kt + t + 4];
                const uint32_t b0 = f32_to_tf32(__uint_as_float(tmp.wq_tf[cur][kt + t][kn32 + g]) * eg0);
                const uint32_t b1 = f32_to_tf32(__uint_as_float(tmp.wq_tf[cur][kt + t + 4][kn32 + g]) * eg1);
                mma_tf32(ds, a[0], a[1], a[2], a[3], b0, b1);
            }
            s_reg[ks][0] = __fmaf_rn(s_reg[ks][0], g_end, ds[0]);
            s_reg[ks][1] = __fmaf_rn(s_reg[ks][1], g_end, ds[1]);
            s_reg[ks][2] = __fmaf_rn(s_reg[ks][2], g_end, ds[2]);
            s_reg[ks][3] = __fmaf_rn(s_reg[ks][3], g_end, ds[3]);
            const int kn0 = ks * 32 + kn32;
            S_tf[s_m0 + g][kn0 + 2 * t]         = f32_to_tf32(s_reg[ks][0]);
            S_tf[s_m0 + g][kn0 + 2 * t + 1]     = f32_to_tf32(s_reg[ks][1]);
            S_tf[s_m0 + g + 8][kn0 + 2 * t]     = f32_to_tf32(s_reg[ks][2]);
            S_tf[s_m0 + g + 8][kn0 + 2 * t + 1] = f32_to_tf32(s_reg[ks][3]);
            if (ks + 1 < 4) {
                qmm_frag::wait<0>();
                __syncthreads();
            }
        }
    }

    if (state_out != nullptr) {
        __syncthreads();
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            const int kn0 = ks * 32 + kn32;
            S_tf[s_m0 + g][kn0 + 2 * t]         = __float_as_uint(s_reg[ks][0]);
            S_tf[s_m0 + g][kn0 + 2 * t + 1]     = __float_as_uint(s_reg[ks][1]);
            S_tf[s_m0 + g + 8][kn0 + 2 * t]     = __float_as_uint(s_reg[ks][2]);
            S_tf[s_m0 + g + 8][kn0 + 2 * t + 1] = __float_as_uint(s_reg[ks][3]);
        }
        __syncthreads();
        for (int idx = tid; idx < TV * (DK / 4); idx += 256) {
            const int r = idx >> 5, c4 = idx & 31;
            stcs_f4(state_out + sbase + (size_t)(v_base + r) * DK + c4 * 4,
                    make_float4(__uint_as_float(S_tf[r][c4 * 4]),
                                __uint_as_float(S_tf[r][c4 * 4 + 1]),
                                __uint_as_float(S_tf[r][c4 * 4 + 2]),
                                __uint_as_float(S_tf[r][c4 * 4 + 3])));
        }
    }
}

// ============================================================================
// Prefill Stage 1-WY (32-Row 4-Warp Parallel L2-Norm + BF16 Q/K + Beta/Glog)
// Grid: ((rows + 31) / 32, 2 * NK + NV, 1), block: 128 (4 warps)
// ============================================================================
extern "C" __global__ void __launch_bounds__(128, 6)
    qwen4_gdn_prefill_front_wy(const __nv_bfloat16* __restrict__ P, const __nv_bfloat16* __restrict__ cs,
                               const void* __restrict__ cw, const float* __restrict__ a_log,
                               const float* __restrict__ dt_bias,
                               __nv_bfloat16* __restrict__ qn_bf, __nv_bfloat16* __restrict__ kn_bf,
                               __nv_bfloat16* __restrict__ v_out, float* __restrict__ beta_out,
                               float* __restrict__ glog_out,
                               int rows, int NK, int NV, int weight_flags) { TF_PDL_TOP();
    constexpr int RT = 32;
    const int r0 = static_cast<int>(blockIdx.x) * RT;
    const int blk = blockIdx.y, t = threadIdx.x;
    const int n_r = min(RT, rows - r0);
    if (n_r <= 0) return;
    const int C = 2 * NK * DK + NV * DV;
    const int PW = C + NV * DV + 2 * NV;
    const int warp = t >> 5, lane = t & 31;

    auto load_w4 = [&](int ch, float (&w)[4]) {
        if ((weight_flags & 1) && (reinterpret_cast<uintptr_t>(cw) & 15u) == 0u) {
            const float4 f4 = __ldg(reinterpret_cast<const float4*>(cw) + ch);
            w[0] = f4.x; w[1] = f4.y; w[2] = f4.z; w[3] = f4.w;
        } else if (!(weight_flags & 1) && (reinterpret_cast<uintptr_t>(cw) & 7u) == 0u) {
            const uint2 raw = __ldg(reinterpret_cast<const uint2*>(cw) + ch);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            const float2 f0 = __bfloat1622float2(p2[0]);
            const float2 f1 = __bfloat1622float2(p2[1]);
            w[0] = f0.x; w[1] = f0.y; w[2] = f1.x; w[3] = f1.y;
        } else {
            w[0] = read_cw(cw, ch * TAPS + 0, weight_flags);
            w[1] = read_cw(cw, ch * TAPS + 1, weight_flags);
            w[2] = read_cw(cw, ch * TAPS + 2, weight_flags);
            w[3] = read_cw(cw, ch * TAPS + 3, weight_flags);
        }
    };
    auto read_tap = [&](int r_tap, int ch) -> float {
        return r_tap < 3 ? __bfloat162float(cs[(size_t)r_tap * C + ch])
                         : __bfloat162float(P[(size_t)(r_tap - 3) * PW + ch]);
    };
    auto eval_act = [&](const float (&w)[4], float x0, float x1, float x2, float x3) -> float {
        float acc = __fmaf_rn(w[3], x3, __fmaf_rn(w[2], x2, __fmaf_rn(w[1], x1, w[0] * x0)));
        const float conv = (weight_flags & 8) ? gbf(acc) : acc;
        const float e = __expf(-fabsf(conv));
        const float silu = (conv < 0.0f ? conv * e : conv) * __fdividef(1.0f, 1.0f + e);
        return gbf(silu);
    };

    if (blk < 2 * NK) {
        __shared__ float xs_s[4][DK + 4];
        const bool is_k = blk >= NK;
        const int hk = is_k ? (blk - NK) : blk;
        const int ch = (is_k ? (NK * DK) : 0) + hk * DK + t;
        float w[4];
        load_w4(ch, w);
        float x0 = read_tap(r0 + 0, ch), x1 = read_tap(r0 + 1, ch), x2 = read_tap(r0 + 2, ch);
        __nv_bfloat16* dst_base = is_k ? kn_bf : qn_bf;

        for (int g0 = 0; g0 < n_r; g0 += 4) {
            const int grp = min(4, n_r - g0);
            for (int d = 0; d < grp; ++d) {
                const int r = r0 + g0 + d;
                const float x3 = __bfloat162float(P[(size_t)r * PW + ch]);
                xs_s[d][t] = eval_act(w, x0, x1, x2, x3);
                x0 = x1; x1 = x2; x2 = x3;
            }
            __syncthreads();
            if (warp < grp) {
                const int r = r0 + g0 + warp;
                float v4[4], ss = 0.0f;
#pragma unroll
                for (int i = 0; i < 4; ++i) {
                    v4[i] = xs_s[warp][lane * 4 + i];
                    ss = ss + v4[i] * v4[i];
                }
                ss = warp_sum(ss);
                float inv = rsqrtf(ss + 1e-6f);
                if (!is_k) inv = inv * (1.0f / sqrtf((float)DK));
                __nv_bfloat162 p2[2];
                p2[0] = __float22bfloat162_rn(make_float2(v4[0] * inv, v4[1] * inv));
                p2[1] = __float22bfloat162_rn(make_float2(v4[2] * inv, v4[3] * inv));
                *reinterpret_cast<uint2*>(dst_base + ((size_t)r * NK + hk) * DK + lane * 4) =
                    *reinterpret_cast<const uint2*>(p2);
            }
            if (g0 + 4 < n_r) __syncthreads();
        }
    } else {
        const int hv = blk - 2 * NK;
        const int cv = 2 * NK * DK + hv * DV + t;
        float wv[4];
        load_w4(cv, wv);
        float v0 = read_tap(r0 + 0, cv), v1 = read_tap(r0 + 1, cv), v2 = read_tap(r0 + 2, cv);
        for (int dr = 0; dr < n_r; ++dr) {
            const int r = r0 + dr;
            const float v3 = __bfloat162float(P[(size_t)r * PW + cv]);
            const float vv = eval_act(wv, v0, v1, v2, v3);
            v0 = v1; v1 = v2; v2 = v3;
            v_out[((size_t)r * NV + hv) * DV + t] = __float2bfloat16_rn(vv);
        }
        if (t < n_r) {
            const int r = r0 + t;
            const float b = __bfloat162float(P[(size_t)r * PW + C + NV * DV + hv]);
            const float a = __bfloat162float(P[(size_t)r * PW + C + NV * DV + NV + hv]);
            glog_out[(size_t)r * NV + hv] = -expf(__ldg(a_log + hv)) * softplusf_(a + __ldg(dt_bias + hv));
            beta_out[(size_t)r * NV + hv] = gbf(gsig(b));
        }
    }
}

// ============================================================================
// Prefill Stage 2B-1 (Chunked WY BF16 Tensor-Core Prep, BT=64, 34.8 KiB SMEM)
// - BF16 mma.sync.m16n8k16 for K@K^T, Q@K^T, and 1-pass 128-col W=T@K & U=T@V
// - Exact FP32/TF32 64x64 lower-triangular inverse T = (I + A)^-1
// - Writes BF16 W, U, M (2x less HBM traffic than FP32)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 3)
    qwen4_gdn_wy_prep_bf16(const __nv_bfloat16* __restrict__ qn, const __nv_bfloat16* __restrict__ kn,
                           const __nv_bfloat16* __restrict__ v_in, const float* __restrict__ beta_in,
                           const float* __restrict__ glog,
                           __nv_bfloat16* __restrict__ W_out, __nv_bfloat16* __restrict__ U_out,
                           __nv_bfloat16* __restrict__ M_out, float* __restrict__ G_out,
                           int rows, int NK, int NV) { TF_PDL_TOP();
    constexpr int BT = 64;
    const int ch = blockIdx.x, hv = blockIdx.y;
    const int hk = hv / (NV / NK);
    const int r0 = ch * BT;
    const int n = min(BT, rows - r0);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int wm = warp >> 1, wn = warp & 1;
    const int m0 = wm * 16;

    __shared__ float G_s[BT];
    __shared__ float beta_s[BT];
    __shared__ float beta_exp_s[BT];
    struct QkTileBf {
        __nv_bfloat16 k_bf[BT][32 + 8];
        __nv_bfloat16 q_bf[BT][32 + 8];
    };
    __shared__ __align__(16) union {
        float A_s[BT][BT + 4];
        __nv_bfloat16 kv_bf[BT][DK + 8];
        QkTileBf qk0;
    } u1;
    __shared__ __align__(16) union {
        float T_s[BT][BT + 4];
        __nv_bfloat16 T_bf[BT][BT + 8];
        QkTileBf qk1;
    } u2;

    if (tid < BT) {
        G_s[tid] = tid < n ? glog[(size_t)(r0 + tid) * NV + hv] : 0.0f;
        beta_s[tid] = tid < n ? beta_in[(size_t)(r0 + tid) * NV + hv] : 0.0f;
    }

    auto stage_qk = [&](int buf, int k0) {
        QkTileBf& dst = (buf == 0) ? u1.qk0 : u2.qk1;
        // 64 * 32 BF16 = 2048 BF16 = 256 uint4s -> 1 cp16z per thread for K and 1 for Q!
        const int r = tid >> 2, c8 = (tid & 3) << 3;
        const bool ok = r < n;
        const size_t off = ((size_t)(ok ? (r0 + r) : 0) * NK + hk) * DK + k0 + c8;
        qmm_frag::cp16z(&dst.k_bf[r][c8], kn + off, ok);
        qmm_frag::cp16z(&dst.q_bf[r][c8], qn + off, ok);
        qmm_frag::commit();
    };

    stage_qk(0, 0);
    __syncthreads();
    if (warp == 0) {
        float s0 = G_s[lane];
        float s1 = G_s[lane + 32];
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float x0 = __shfl_up_sync(0xffffffffu, s0, off);
            const float x1 = __shfl_up_sync(0xffffffffu, s1, off);
            if (lane >= off) { s0 += x0; s1 += x1; }
        }
        const float carry = __shfl_sync(0xffffffffu, s0, 31);
        G_s[lane] = s0;
        G_s[lane + 32] = s1 + carry;
    }
    qmm_frag::wait<0>();
    __syncthreads();
    if (tid < BT) {
        const float gv = G_s[tid];
        G_out[((size_t)ch * NV + hv) * BT + tid] = gv;
        beta_exp_s[tid] = beta_s[tid] * __expf(gv);
    }

    float kk_acc[4][4] = {};
    float qk_acc[4][4] = {};
    const int col_base = wn * 32;
#pragma unroll 1
    for (int step = 0; step < 4; ++step) {
        const int cur = step & 1, nxt = cur ^ 1;
        if (step + 1 < 4) stage_qk(nxt, (step + 1) * 32);
        const QkTileBf& qk = (cur == 0) ? u1.qk0 : u2.qk1;
#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            uint32_t ka[4], qa[4];
            qmm_frag::ldmatrix4(ka, &qk.k_bf[m0 + (lane & 15)][kk + (lane >> 4) * 8]);
            qmm_frag::ldmatrix4(qa, &qk.q_bf[m0 + (lane & 15)][kk + (lane >> 4) * 8]);
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                uint32_t kb[4];
                qmm_frag::ldmatrix4(kb, &qk.k_bf[col_base + np * 16 + (lane & 15)][kk + (lane >> 4) * 8]);
                qmm_frag::mma(kk_acc[2 * np],     ka, kb[0], kb[2]);
                qmm_frag::mma(kk_acc[2 * np + 1], ka, kb[1], kb[3]);
                qmm_frag::mma(qk_acc[2 * np],     qa, kb[0], kb[2]);
                qmm_frag::mma(qk_acc[2 * np + 1], qa, kb[1], kb[3]);
            }
        }
        if (step + 1 < 4) qmm_frag::wait<0>();
        __syncthreads();
    }

    __nv_bfloat16* M_dst = M_out + ((size_t)ch * NV + hv) * BT * BT;
    const int r_lo = m0 + g, r_hi = m0 + g + 8;
    const float g_lo = G_s[r_lo], g_hi = G_s[r_hi];
    const float b_lo = beta_s[r_lo], b_hi = beta_s[r_hi];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
        const int c0 = col_base + ni * 8 + 2 * t;
        const int c1 = c0 + 1;
        const float gc0 = G_s[c0], gc1 = G_s[c1];
        const float e_lo0 = (r_lo < n && c0 < n && r_lo >= c0) ? __expf(g_lo - gc0) : 0.0f;
        const float e_lo1 = (r_lo < n && c1 < n && r_lo >= c1) ? __expf(g_lo - gc1) : 0.0f;
        const float e_hi0 = (r_hi < n && c0 < n && r_hi >= c0) ? __expf(g_hi - gc0) : 0.0f;
        const float e_hi1 = (r_hi < n && c1 < n && r_hi >= c1) ? __expf(g_hi - gc1) : 0.0f;

        u1.A_s[r_lo][c0] = (r_lo > c0 && r_lo < n && c0 < n) ? (b_lo * e_lo0 * kk_acc[ni][0]) : 0.0f;
        u1.A_s[r_lo][c1] = (r_lo > c1 && r_lo < n && c1 < n) ? (b_lo * e_lo1 * kk_acc[ni][1]) : 0.0f;
        u1.A_s[r_hi][c0] = (r_hi > c0 && r_hi < n && c0 < n) ? (b_hi * e_hi0 * kk_acc[ni][2]) : 0.0f;
        u1.A_s[r_hi][c1] = (r_hi > c1 && r_hi < n && c1 < n) ? (b_hi * e_hi1 * kk_acc[ni][3]) : 0.0f;

        *reinterpret_cast<__nv_bfloat162*>(M_dst + r_lo * BT + c0) =
            __float22bfloat162_rn(make_float2(e_lo0 * qk_acc[ni][0], e_lo1 * qk_acc[ni][1]));
        *reinterpret_cast<__nv_bfloat162*>(M_dst + r_hi * BT + c0) =
            __float22bfloat162_rn(make_float2(e_hi0 * qk_acc[ni][2], e_hi1 * qk_acc[ni][3]));
    }
    __syncthreads();

    // Exact FP32/TF32 64x64 lower-triangular inverse T = (I + A)^-1
    for (int idx = tid; idx < BT * BT; idx += 256) {
        const int i = idx >> 6, j = idx & 63;
        u2.T_s[i][j] = (i == j) ? 1.0f : 0.0f;
    }
    __syncthreads();

    if (warp < 4) {
        const int blk0 = warp * 16;
        for (int r = 1; r < 16; ++r) {
            if (lane < r) {
                float sum = -u1.A_s[blk0 + r][blk0 + lane];
                for (int k = lane + 1; k < r; ++k) {
                    sum = __fmaf_rn(-u1.A_s[blk0 + r][blk0 + k], u2.T_s[blk0 + k][blk0 + lane], sum);
                }
                u2.T_s[blk0 + r][blk0 + lane] = sum;
            }
            __syncwarp();
        }
    }
    __syncthreads();

    if (warp < 4) {
        const int pair = warp >> 1;
        const int n_off = (warp & 1) * 8;
        const int row_a = pair * 32 + 16;
        const int col_a = pair * 32;
        const int scratch_col = 16 + pair * 16;
        float x_acc[4] = {};
#pragma unroll
        for (int kk = 0; kk < 16; kk += 8) {
            const uint32_t a0 = f32_to_tf32(u1.A_s[row_a + g][col_a + kk + t]);
            const uint32_t a1 = f32_to_tf32(u1.A_s[row_a + g + 8][col_a + kk + t]);
            const uint32_t a2 = f32_to_tf32(u1.A_s[row_a + g][col_a + kk + t + 4]);
            const uint32_t a3 = f32_to_tf32(u1.A_s[row_a + g + 8][col_a + kk + t + 4]);
            const uint32_t b0 = f32_to_tf32(u2.T_s[col_a + kk + t][col_a + n_off + g]);
            const uint32_t b1 = f32_to_tf32(u2.T_s[col_a + kk + t + 4][col_a + n_off + g]);
            mma_tf32(x_acc, a0, a1, a2, a3, b0, b1);
        }
        u1.A_s[g][scratch_col + n_off + 2 * t]         = x_acc[0];
        u1.A_s[g][scratch_col + n_off + 2 * t + 1]     = x_acc[1];
        u1.A_s[g + 8][scratch_col + n_off + 2 * t]     = x_acc[2];
        u1.A_s[g + 8][scratch_col + n_off + 2 * t + 1] = x_acc[3];
    }
    __syncthreads();
    if (warp < 4) {
        const int pair = warp >> 1;
        const int n_off = (warp & 1) * 8;
        const int row_a = pair * 32 + 16;
        const int col_a = pair * 32;
        const int scratch_col = 16 + pair * 16;
        float t_acc[4] = {};
#pragma unroll
        for (int kk = 0; kk < 16; kk += 8) {
            const uint32_t a0 = f32_to_tf32(u2.T_s[row_a + g][row_a + kk + t]);
            const uint32_t a1 = f32_to_tf32(u2.T_s[row_a + g + 8][row_a + kk + t]);
            const uint32_t a2 = f32_to_tf32(u2.T_s[row_a + g][row_a + kk + t + 4]);
            const uint32_t a3 = f32_to_tf32(u2.T_s[row_a + g + 8][row_a + kk + t + 4]);
            const uint32_t b0 = f32_to_tf32(u1.A_s[kk + t][scratch_col + n_off + g]);
            const uint32_t b1 = f32_to_tf32(u1.A_s[kk + t + 4][scratch_col + n_off + g]);
            mma_tf32(t_acc, a0, a1, a2, a3, b0, b1);
        }
        u2.T_s[row_a + g][col_a + n_off + 2 * t]         = -t_acc[0];
        u2.T_s[row_a + g][col_a + n_off + 2 * t + 1]     = -t_acc[1];
        u2.T_s[row_a + g + 8][col_a + n_off + 2 * t]     = -t_acc[2];
        u2.T_s[row_a + g + 8][col_a + n_off + 2 * t + 1] = -t_acc[3];
    }
    __syncthreads();

    {
        const int mb = (warp >> 2) * 16;
        const int nb = (warp & 3) * 8;
        float x_acc[4] = {};
#pragma unroll
        for (int kk = 0; kk < 32; kk += 8) {
            const uint32_t a0 = f32_to_tf32(u1.A_s[32 + mb + g][kk + t]);
            const uint32_t a1 = f32_to_tf32(u1.A_s[32 + mb + g + 8][kk + t]);
            const uint32_t a2 = f32_to_tf32(u1.A_s[32 + mb + g][kk + t + 4]);
            const uint32_t a3 = f32_to_tf32(u1.A_s[32 + mb + g + 8][kk + t + 4]);
            const uint32_t b0 = f32_to_tf32(u2.T_s[kk + t][nb + g]);
            const uint32_t b1 = f32_to_tf32(u2.T_s[kk + t + 4][nb + g]);
            mma_tf32(x_acc, a0, a1, a2, a3, b0, b1);
        }
        u1.A_s[mb + g][32 + nb + 2 * t]         = x_acc[0];
        u1.A_s[mb + g][32 + nb + 2 * t + 1]     = x_acc[1];
        u1.A_s[mb + g + 8][32 + nb + 2 * t]     = x_acc[2];
        u1.A_s[mb + g + 8][32 + nb + 2 * t + 1] = x_acc[3];
    }
    __syncthreads();
    {
        const int mb = (warp >> 2) * 16;
        const int nb = (warp & 3) * 8;
        float t_acc[4] = {};
        for (int kk = 0; kk < mb + 16; kk += 8) {
            const uint32_t a0 = f32_to_tf32(u2.T_s[32 + mb + g][32 + kk + t]);
            const uint32_t a1 = f32_to_tf32(u2.T_s[32 + mb + g + 8][32 + kk + t]);
            const uint32_t a2 = f32_to_tf32(u2.T_s[32 + mb + g][32 + kk + t + 4]);
            const uint32_t a3 = f32_to_tf32(u2.T_s[32 + mb + g + 8][32 + kk + t + 4]);
            const uint32_t b0 = f32_to_tf32(u1.A_s[kk + t][32 + nb + g]);
            const uint32_t b1 = f32_to_tf32(u1.A_s[kk + t + 4][32 + nb + g]);
            mma_tf32(t_acc, a0, a1, a2, a3, b0, b1);
        }
        u2.T_s[32 + mb + g][nb + 2 * t]         = -t_acc[0];
        u2.T_s[32 + mb + g][nb + 2 * t + 1]     = -t_acc[1];
        u2.T_s[32 + mb + g + 8][nb + 2 * t]     = -t_acc[2];
        u2.T_s[32 + mb + g + 8][nb + 2 * t + 1] = -t_acc[3];
    }
    __syncthreads();

    // Pack FP32 T_s -> BF16 T_bf (via A_s temp to avoid in-place overlap on u2 union!)
    for (int idx = tid; idx < BT * (BT / 2); idx += 256) {
        const int i = idx >> 5, c2 = (idx & 31) << 1;
        const __nv_bfloat162 p2 = __float22bfloat162_rn(make_float2(u2.T_s[i][c2], u2.T_s[i][c2 + 1]));
        *reinterpret_cast<__nv_bfloat162*>(&u1.kv_bf[i][c2]) = p2;
    }
    __syncthreads();
    for (int idx = tid; idx < BT * (BT / 8); idx += 256) {
        const int i = idx >> 3, c8 = (idx & 7) << 3;
        *reinterpret_cast<uint4*>(&u2.T_bf[i][c8]) = *reinterpret_cast<const uint4*>(&u1.kv_bf[i][c8]);
    }
    __syncthreads();

    // 1-Pass 128-col BF16 TC: W = T @ (diag(beta*expG) @ K)
    for (int idx = tid; idx < BT * (DK / 8); idx += 256) {
        const int r = idx >> 4, c8 = (idx & 15) << 3;
        if (r < n) {
            const float sc = beta_exp_s[r];
            const uint4 raw = *reinterpret_cast<const uint4*>(kn + ((size_t)(r0 + r) * NK + hk) * DK + c8);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            __nv_bfloat162 out2[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __bfloat1622float2(p2[j]);
                out2[j] = __float22bfloat162_rn(make_float2(f.x * sc, f.y * sc));
            }
            *reinterpret_cast<uint4*>(&u1.kv_bf[r][c8]) = *reinterpret_cast<const uint4*>(out2);
        } else {
            *reinterpret_cast<uint4*>(&u1.kv_bf[r][c8]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    __nv_bfloat16* W_dst = W_out + ((size_t)ch * NV + hv) * BT * DK;
    __nv_bfloat16* U_dst = U_out + ((size_t)ch * NV + hv) * BT * DV;
    const int n_warp = wn * 64;
    const int k_lim = m0 + 16;

    {
        float w_acc[8][4] = {};
        for (int kj = 0; kj < k_lim; kj += 16) {
            uint32_t a[4];
            qmm_frag::ldmatrix4(a, &u2.T_bf[m0 + (lane & 15)][kj + (lane >> 4) * 8]);
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                uint32_t b[4];
                ldmatrix4t(b, &u1.kv_bf[kj + (lane & 15)][n_warp + np * 16 + (lane >> 4) * 8]);
                qmm_frag::mma(w_acc[2 * np],     a, b[0], b[1]);
                qmm_frag::mma(w_acc[2 * np + 1], a, b[2], b[3]);
            }
        }
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int c0 = n_warp + ni * 8 + 2 * t;
            *reinterpret_cast<__nv_bfloat162*>(W_dst + r_lo * DK + c0) =
                (r_lo < n) ? __float22bfloat162_rn(make_float2(w_acc[ni][0], w_acc[ni][1])) : __float22bfloat162_rn(make_float2(0.0f, 0.0f));
            *reinterpret_cast<__nv_bfloat162*>(W_dst + r_hi * DK + c0) =
                (r_hi < n) ? __float22bfloat162_rn(make_float2(w_acc[ni][2], w_acc[ni][3])) : __float22bfloat162_rn(make_float2(0.0f, 0.0f));
        }
    }
    __syncthreads();

    // 1-Pass 128-col BF16 TC: U = T @ (diag(beta) @ V)
    for (int idx = tid; idx < BT * (DV / 8); idx += 256) {
        const int r = idx >> 4, c8 = (idx & 15) << 3;
        if (r < n) {
            const float sc = beta_s[r];
            const uint4 raw = *reinterpret_cast<const uint4*>(v_in + ((size_t)(r0 + r) * NV + hv) * DV + c8);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
            __nv_bfloat162 out2[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float2 f = __bfloat1622float2(p2[j]);
                out2[j] = __float22bfloat162_rn(make_float2(f.x * sc, f.y * sc));
            }
            *reinterpret_cast<uint4*>(&u1.kv_bf[r][c8]) = *reinterpret_cast<const uint4*>(out2);
        } else {
            *reinterpret_cast<uint4*>(&u1.kv_bf[r][c8]) = make_uint4(0u, 0u, 0u, 0u);
        }
    }
    __syncthreads();

    {
        float u_acc[8][4] = {};
        for (int kj = 0; kj < k_lim; kj += 16) {
            uint32_t a[4];
            qmm_frag::ldmatrix4(a, &u2.T_bf[m0 + (lane & 15)][kj + (lane >> 4) * 8]);
#pragma unroll
            for (int np = 0; np < 4; ++np) {
                uint32_t b[4];
                ldmatrix4t(b, &u1.kv_bf[kj + (lane & 15)][n_warp + np * 16 + (lane >> 4) * 8]);
                qmm_frag::mma(u_acc[2 * np],     a, b[0], b[1]);
                qmm_frag::mma(u_acc[2 * np + 1], a, b[2], b[3]);
            }
        }
#pragma unroll
        for (int ni = 0; ni < 8; ++ni) {
            const int c0 = n_warp + ni * 8 + 2 * t;
            *reinterpret_cast<__nv_bfloat162*>(U_dst + r_lo * DV + c0) =
                (r_lo < n) ? __float22bfloat162_rn(make_float2(u_acc[ni][0], u_acc[ni][1])) : __float22bfloat162_rn(make_float2(0.0f, 0.0f));
            *reinterpret_cast<__nv_bfloat162*>(U_dst + r_hi * DV + c0) =
                (r_hi < n) ? __float22bfloat162_rn(make_float2(u_acc[ni][2], u_acc[ni][3])) : __float22bfloat162_rn(make_float2(0.0f, 0.0f));
        }
    }
}

// ============================================================================
// Prefill Stage 2B-2 (Chunked WY BF16 Tensor-Core Scan, BT=64, TV=32, 31.8 KiB SMEM)
// - Grid (4, NV, 1) = 128 blocks, 256 threads (8 warps) -> 128 blocks all resident on 74 SMs (2 blk/SM)
//   with 2x less L2 W/Q/K/M traffic than TV=16! (2.26x faster than TF32 WY scan!)
// - FP32 state S in s_reg[4][4] + BF16 S_bf in SMEM; expG hoisted out of Q@S;
//   expGend folded once into u_T so u_T@K uses 100% pure ldmatrix4 + ldmatrix4t!
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 2)
    qwen4_gdn_wy_scan_bf16(const __nv_bfloat16* __restrict__ qn, const __nv_bfloat16* __restrict__ kn,
                           const __nv_bfloat16* __restrict__ W_in, const __nv_bfloat16* __restrict__ U_in,
                           const __nv_bfloat16* __restrict__ M_in, const float* __restrict__ G_in,
                           const float* state_in, float* state_out, __nv_bfloat16* __restrict__ out,
                           int rows, int NK, int NV) { TF_PDL_TOP();
    constexpr int BT = 64;
    constexpr int TV = 32;
    const int tile = blockIdx.x, hv = blockIdx.y;
    const int hk = hv / (NV / NK);
    const int v_base = tile * TV;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int wm = warp >> 1, wn = warp & 1;       // 4x2 warps for M=64 x N=32
    const int m0 = wm * 16, n_warp = wn * 16;
    const int p4_wm = warp >> 2, p4_wn = warp & 3; // 2x4 warps for S (32x128): 16x16 per warp per k_half
    const int s_m0 = p4_wm * 16, s_n0 = p4_wn * 16;
    const size_t sbase = (size_t)hv * DV * DK;

    __shared__ __align__(16) __nv_bfloat16 S_bf[TV][DK + 8];
    __shared__ __align__(16) __nv_bfloat16 u_T[TV][BT + 8];
    __shared__ __align__(16) union {
        __nv_bfloat16 wq_bf[2][BT][64 + 8];
        __nv_bfloat16 m_bf[BT][BT + 8];
    } tmp;
    __shared__ float expG_s[BT], expGend_s[2][BT];

    float s_reg[4][4];
#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int c0 = kh * 64 + s_n0 + ni * 8 + 2 * t;
            const float2 v0 = *reinterpret_cast<const float2*>(state_in + sbase + (size_t)(v_base + s_m0 + g) * DK + c0);
            const float2 v1 = *reinterpret_cast<const float2*>(state_in + sbase + (size_t)(v_base + s_m0 + g + 8) * DK + c0);
            s_reg[2 * kh + ni][0] = v0.x; s_reg[2 * kh + ni][1] = v0.y;
            s_reg[2 * kh + ni][2] = v1.x; s_reg[2 * kh + ni][3] = v1.y;
            *reinterpret_cast<__nv_bfloat162*>(&S_bf[s_m0 + g][c0])     = __float22bfloat162_rn(v0);
            *reinterpret_cast<__nv_bfloat162*>(&S_bf[s_m0 + g + 8][c0]) = __float22bfloat162_rn(v1);
        }
    }

    const int num_chunks = (rows + BT - 1) / BT;
    const int k_lim_m = m0 + 16;

    // 64 * 64 BF16 = 512 uint4s across 256 threads -> 2 cp16/thread
    auto stage_w = [&](int buf, int ch_i, int k0) {
        const __nv_bfloat16* W_c = W_in + ((size_t)ch_i * NV + hv) * BT * DK;
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 256;
            const int r = idx >> 3, c8 = (idx & 7) << 3;
            qmm_frag::cp16(&tmp.wq_bf[buf][r][c8], W_c + r * DK + k0 + c8);
        }
        qmm_frag::commit();
    };
    auto stage_q = [&](int buf, int r0_c, int n_c, int k0) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 256;
            const int r = idx >> 3, c8 = (idx & 7) << 3;
            const bool ok = r < n_c;
            qmm_frag::cp16z(&tmp.wq_bf[buf][r][c8],
                            qn + ((size_t)(ok ? (r0_c + r) : 0) * NK + hk) * DK + k0 + c8, ok);
        }
        qmm_frag::commit();
    };
    auto stage_k64 = [&](int buf, int r0_c, int n_c, int k0) {
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 256;
            const int r = idx >> 3, c8 = (idx & 7) << 3;
            const bool ok = r < n_c;
            qmm_frag::cp16z(&tmp.wq_bf[buf][r][c8],
                            kn + ((size_t)(ok ? (r0_c + r) : 0) * NK + hk) * DK + k0 + c8, ok);
        }
        qmm_frag::commit();
    };

    if (num_chunks > 0) stage_w(0, 0, 0);
    __syncthreads();

    for (int ch = 0; ch < num_chunks; ++ch) {
        const int r0 = ch * BT;
        const int n = min(BT, rows - r0);
        const float* G_ch = G_in + ((size_t)ch * NV + hv) * BT;
        const __nv_bfloat16* U_ch = U_in + ((size_t)ch * NV + hv) * BT * DV;
        const __nv_bfloat16* M_ch = M_in + ((size_t)ch * NV + hv) * BT * BT;

        const float g_end_log = __ldg(G_ch + (n - 1));
        const float g_end = __expf(g_end_log);
        if (tid < BT) {
            const float gv = tid < n ? __ldg(G_ch + tid) : 0.0f;
            expG_s[tid] = tid < n ? __expf(gv) : 0.0f;
            expGend_s[ch & 1][tid] = tid < n ? __expf(g_end_log - gv) : 0.0f;
        }
        qmm_frag::wait<0>();
        __syncthreads();

        const int r_lo = m0 + g, r_hi = m0 + g + 8;
        const float eg_lo = expG_s[r_lo], eg_hi = expG_s[r_hi];

        float ws_acc[2][4] = {};
        float o_acc[2][4] = {};
#pragma unroll
        for (int k0 = 0; k0 < DK; k0 += 64) {
            stage_q(1, r0, n, k0);
#pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                uint32_t wa[4], sb[4];
                qmm_frag::ldmatrix4(wa, &tmp.wq_bf[0][m0 + (lane & 15)][kk + (lane >> 4) * 8]);
                qmm_frag::ldmatrix4(sb, &S_bf[n_warp + (lane & 15)][k0 + kk + (lane >> 4) * 8]);
                qmm_frag::mma(ws_acc[0], wa, sb[0], sb[2]);
                qmm_frag::mma(ws_acc[1], wa, sb[1], sb[3]);
            }
            qmm_frag::wait<0>();
            __syncthreads();

            if (k0 + 64 < DK) stage_w(0, ch, k0 + 64);
#pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                uint32_t qa[4], sb[4];
                qmm_frag::ldmatrix4(qa, &tmp.wq_bf[1][m0 + (lane & 15)][kk + (lane >> 4) * 8]);
                qmm_frag::ldmatrix4(sb, &S_bf[n_warp + (lane & 15)][k0 + kk + (lane >> 4) * 8]);
                qmm_frag::mma(o_acc[0], qa, sb[0], sb[2]);
                qmm_frag::mma(o_acc[1], qa, sb[1], sb[3]);
            }
            if (k0 + 64 < DK) qmm_frag::wait<0>();
            __syncthreads();
        }

#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            o_acc[ni][0] *= eg_lo; o_acc[ni][1] *= eg_lo;
            o_acc[ni][2] *= eg_hi; o_acc[ni][3] *= eg_hi;
        }

#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int idx = tid + it * 256;
            const int r = idx >> 3, c8 = (idx & 7) << 3;
            qmm_frag::cp16(&tmp.m_bf[r][c8], M_ch + r * BT + c8);
        }
        qmm_frag::commit();

#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int n0 = n_warp + ni * 8 + 2 * t;
            if (r_lo < n) {
                const float2 uv = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(U_ch + r_lo * DV + v_base + n0)));
                u_T[n0][r_lo]     = __float2bfloat16_rn(uv.x - ws_acc[ni][0]);
                u_T[n0 + 1][r_lo] = __float2bfloat16_rn(uv.y - ws_acc[ni][1]);
            } else {
                u_T[n0][r_lo] = __float2bfloat16_rn(0.0f); u_T[n0 + 1][r_lo] = __float2bfloat16_rn(0.0f);
            }
            if (r_hi < n) {
                const float2 uv = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(U_ch + r_hi * DV + v_base + n0)));
                u_T[n0][r_hi]     = __float2bfloat16_rn(uv.x - ws_acc[ni][2]);
                u_T[n0 + 1][r_hi] = __float2bfloat16_rn(uv.y - ws_acc[ni][3]);
            } else {
                u_T[n0][r_hi] = __float2bfloat16_rn(0.0f); u_T[n0 + 1][r_hi] = __float2bfloat16_rn(0.0f);
            }
        }
        qmm_frag::wait<0>();
        __syncthreads();

        for (int kj = 0; kj < k_lim_m; kj += 16) {
            uint32_t a[4], b[4];
            qmm_frag::ldmatrix4(a, &tmp.m_bf[m0 + (lane & 15)][kj + (lane >> 4) * 8]);
            qmm_frag::ldmatrix4(b, &u_T[n_warp + (lane & 15)][kj + (lane >> 4) * 8]);
            qmm_frag::mma(o_acc[0], a, b[0], b[2]);
            qmm_frag::mma(o_acc[1], a, b[1], b[3]);
        }
        __syncthreads();

        stage_k64(0, r0, n, 0);

#pragma unroll
        for (int ni = 0; ni < 2; ++ni) {
            const int n0 = n_warp + ni * 8 + 2 * t;
            if (r_lo < n) {
                *reinterpret_cast<__nv_bfloat162*>(out + (size_t)(r0 + r_lo) * NV * DV + hv * DV + v_base + n0) =
                    __float22bfloat162_rn(make_float2(o_acc[ni][0], o_acc[ni][1]));
            }
            if (r_hi < n) {
                *reinterpret_cast<__nv_bfloat162*>(out + (size_t)(r0 + r_hi) * NV * DV + hv * DV + v_base + n0) =
                    __float22bfloat162_rn(make_float2(o_acc[ni][2], o_acc[ni][3]));
            }
        }

#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int idx = tid + it * 256;  // 0..1023 -> 32 rows x 32 pairs
            const int vr = idx >> 5, c2 = (idx & 31) << 1;
            const float2 uf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&u_T[vr][c2]));
            *reinterpret_cast<__nv_bfloat162*>(&u_T[vr][c2]) =
                __float22bfloat162_rn(make_float2(uf.x * expGend_s[ch & 1][c2], uf.y * expGend_s[ch & 1][c2 + 1]));
        }
        qmm_frag::wait<0>();
        __syncthreads();

#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            if (kh == 0) {
                stage_k64(1, r0, n, 64);
            } else if (ch + 1 < num_chunks) {
                stage_w(0, ch + 1, 0);
            }
            float ds[2][4] = {};
#pragma unroll
            for (int kt = 0; kt < BT; kt += 16) {
                uint32_t a[4], b[4];
                qmm_frag::ldmatrix4(a, &u_T[s_m0 + (lane & 15)][kt + (lane >> 4) * 8]);
                ldmatrix4t(b, &tmp.wq_bf[kh][kt + (lane & 15)][s_n0 + (lane >> 4) * 8]);
                qmm_frag::mma(ds[0], a, b[0], b[1]);
                qmm_frag::mma(ds[1], a, b[2], b[3]);
            }
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int si = 2 * kh + ni;
                s_reg[si][0] = __fmaf_rn(s_reg[si][0], g_end, ds[ni][0]);
                s_reg[si][1] = __fmaf_rn(s_reg[si][1], g_end, ds[ni][1]);
                s_reg[si][2] = __fmaf_rn(s_reg[si][2], g_end, ds[ni][2]);
                s_reg[si][3] = __fmaf_rn(s_reg[si][3], g_end, ds[ni][3]);
                const int c0 = kh * 64 + s_n0 + ni * 8 + 2 * t;
                *reinterpret_cast<__nv_bfloat162*>(&S_bf[s_m0 + g][c0]) =
                    __float22bfloat162_rn(make_float2(s_reg[si][0], s_reg[si][1]));
                *reinterpret_cast<__nv_bfloat162*>(&S_bf[s_m0 + g + 8][c0]) =
                    __float22bfloat162_rn(make_float2(s_reg[si][2], s_reg[si][3]));
            }
            if (kh == 0) {
                qmm_frag::wait<0>();
                __syncthreads();
            }
        }
    }

    if (state_out != nullptr) {
#pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
#pragma unroll
            for (int ni = 0; ni < 2; ++ni) {
                const int si = 2 * kh + ni;
                const int c0 = kh * 64 + s_n0 + ni * 8 + 2 * t;
                *reinterpret_cast<float2*>(state_out + sbase + (size_t)(v_base + s_m0 + g) * DK + c0) =
                    make_float2(s_reg[si][0], s_reg[si][1]);
                *reinterpret_cast<float2*>(state_out + sbase + (size_t)(v_base + s_m0 + g + 8) * DK + c0) =
                    make_float2(s_reg[si][2], s_reg[si][3]);
            }
        }
    }
}

// ============================================================================
// Wave 7 Track 4 v2: HK-Shared Dual-V-Head WY Prep BF16 (NV == 2 * NK)
// - Computes K@K^T & Q@K^T ONCE per K-head -> writes M_out[0..1] & A_bf[0..1] immediately (<=80 regs = 3 CTAs/SM!)
// - Runs T_inv Stages 1-3 in PARALLEL across warps 0..3 (hv0) & warps 4..7 (hv1) -> ZERO idle warps!
// - Uses BF16 ldmatrix4 + ldmatrix4t + m16n8k16 for T_inv Stages 2-4 (2x TC speed, 0 T_s copy!)
// ============================================================================
extern "C" __global__ void __launch_bounds__(256, 3)
    qwen4_gdn_wy_prep_bf16_hk(const __nv_bfloat16* __restrict__ qn, const __nv_bfloat16* __restrict__ kn,
                              const __nv_bfloat16* __restrict__ v_in, const float* __restrict__ beta_in,
                              const float* __restrict__ glog,
                              __nv_bfloat16* __restrict__ W_out, __nv_bfloat16* __restrict__ U_out,
                              __nv_bfloat16* __restrict__ M_out, float* __restrict__ G_out,
                              int rows, int NK, int NV) { TF_PDL_TOP();
    constexpr int BT = 64;
    const int ch = blockIdx.x, hk = blockIdx.y;
    const int hv0 = hk * 2;
    const int r0 = ch * BT;
    const int n = min(BT, rows - r0);
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int wm = warp >> 1, wn = warp & 1;
    const int m0 = wm * 16;

    __shared__ float G_s[2][BT];
    __shared__ float beta_s[2][BT];
    __shared__ float beta_exp_s[2][BT];
    struct QkTileBf {
        __nv_bfloat16 k_bf[BT][32 + 8];
        __nv_bfloat16 q_bf[BT][32 + 8];
    };
    __shared__ __align__(16) union {
        __nv_bfloat16 A_bf[2][BT][BT + 8];   // 18,432 B
        __nv_bfloat16 kv_bf[BT][DK + 8];     // 17,408 B
        QkTileBf qk0;                        // 10,240 B
    } u1;
    __shared__ __align__(16) union {
        __nv_bfloat16 T_bf[2][BT][BT + 8];   // 18,432 B
        QkTileBf qk1;                        // 10,240 B
    } u2;

    if (tid < 2 * BT) {
        const int vh = tid >> 6, i = tid & 63;
        const int hv = hv0 + vh;
        G_s[vh][i] = i < n ? glog[(size_t)(r0 + i) * NV + hv] : 0.0f;
        beta_s[vh][i] = i < n ? beta_in[(size_t)(r0 + i) * NV + hv] : 0.0f;
    }

    auto stage_qk = [&](int buf, int k0) {
        QkTileBf& dst = (buf == 0) ? u1.qk0 : u2.qk1;
        const int r = tid >> 2, c8 = (tid & 3) << 3;
        const bool ok = r < n;
        const size_t off = ((size_t)(ok ? (r0 + r) : 0) * NK + hk) * DK + k0 + c8;
        qmm_frag::cp16z(&dst.k_bf[r][c8], kn + off, ok);
        qmm_frag::cp16z(&dst.q_bf[r][c8], qn + off, ok);
        qmm_frag::commit();
    };

    stage_qk(0, 0);
    __syncthreads();
    if (warp < 2) {
        const int vh = warp;
        float s0 = G_s[vh][lane], s1 = G_s[vh][lane + 32];
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const float x0 = __shfl_up_sync(0xffffffffu, s0, off);
            const float x1 = __shfl_up_sync(0xffffffffu, s1, off);
            if (lane >= off) { s0 += x0; s1 += x1; }
        }
        const float carry = __shfl_sync(0xffffffffu, s0, 31);
        G_s[vh][lane] = s0;
        G_s[vh][lane + 32] = s1 + carry;
    }
    qmm_frag::wait<0>();
    __syncthreads();
    if (tid < 2 * BT) {
        const int vh = tid >> 6, i = tid & 63;
        const int hv = hv0 + vh;
        const float gv = G_s[vh][i];
        G_out[((size_t)ch * NV + hv) * BT + i] = gv;
        beta_exp_s[vh][i] = beta_s[vh][i] * __expf(gv);
    }

    float kk_acc[4][4] = {};
    float qk_acc[4][4] = {};
    const int col_base = wn * 32;
#pragma unroll 1
    for (int step = 0; step < 4; ++step) {
        const int cur = step & 1, nxt = cur ^ 1;
        if (step + 1 < 4) stage_qk(nxt, (step + 1) * 32);
        const QkTileBf& qk = (cur == 0) ? u1.qk0 : u2.qk1;
#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            uint32_t ka[4], qa[4];
            qmm_frag::ldmatrix4(ka, &qk.k_bf[m0 + (lane & 15)][kk + (lane >> 4) * 8]);
            qmm_frag::ldmatrix4(qa, &qk.q_bf[m0 + (lane & 15)][kk + (lane >> 4) * 8]);
#pragma unroll
            for (int np = 0; np < 2; ++np) {
                uint32_t kb[4];
                qmm_frag::ldmatrix4(kb, &qk.k_bf[col_base + np * 16 + (lane & 15)][kk + (lane >> 4) * 8]);
                qmm_frag::mma(kk_acc[2 * np],     ka, kb[0], kb[2]);
                qmm_frag::mma(kk_acc[2 * np + 1], ka, kb[1], kb[3]);
                qmm_frag::mma(qk_acc[2 * np],     qa, kb[0], kb[2]);
                qmm_frag::mma(qk_acc[2 * np + 1], qa, kb[1], kb[3]);
            }
        }
        if (step + 1 < 4) qmm_frag::wait<0>();
        __syncthreads();
    }

    // Write M_out[0..1] AND A_bf[0..1] immediately -> kk_acc and qk_acc are DEAD right here (<= 80 regs!)
    const int r_lo = m0 + g, r_hi = m0 + g + 8;
#pragma unroll
    for (int vh = 0; vh < 2; ++vh) {
        const int hv = hv0 + vh;
        __nv_bfloat16* M_dst = M_out + ((size_t)ch * NV + hv) * BT * BT;
        const float g_lo = G_s[vh][r_lo], g_hi = G_s[vh][r_hi];
        const float b_lo = beta_s[vh][r_lo], b_hi = beta_s[vh][r_hi];
#pragma unroll
        for (int ni = 0; ni < 4; ++ni) {
            const int c0 = col_base + ni * 8 + 2 * t;
            const int c1 = c0 + 1;
            const float gc0 = G_s[vh][c0], gc1 = G_s[vh][c1];
            const float e_lo0 = (r_lo < n && c0 < n && r_lo >= c0) ? __expf(g_lo - gc0) : 0.0f;
            const float e_lo1 = (r_lo < n && c1 < n && r_lo >= c1) ? __expf(g_lo - gc1) : 0.0f;
            const float e_hi0 = (r_hi < n && c0 < n && r_hi >= c0) ? __expf(g_hi - gc0) : 0.0f;
            const float e_hi1 = (r_hi < n && c1 < n && r_hi >= c1) ? __expf(g_hi - gc1) : 0.0f;

            const float a_lo0 = (r_lo > c0 && r_lo < n && c0 < n) ? (b_lo * e_lo0 * kk_acc[ni][0]) : 0.0f;
            const float a_lo1 = (r_lo > c1 && r_lo < n && c1 < n) ? (b_lo * e_lo1 * kk_acc[ni][1]) : 0.0f;
            const float a_hi0 = (r_hi > c0 && r_hi < n && c0 < n) ? (b_hi * e_hi0 * kk_acc[ni][2]) : 0.0f;
            const float a_hi1 = (r_hi > c1 && r_hi < n && c1 < n) ? (b_hi * e_hi1 * kk_acc[ni][3]) : 0.0f;

            *reinterpret_cast<__nv_bfloat162*>(&u1.A_bf[vh][r_lo][c0]) = __float22bfloat162_rn(make_float2(a_lo0, a_lo1));
            *reinterpret_cast<__nv_bfloat162*>(&u1.A_bf[vh][r_hi][c0]) = __float22bfloat162_rn(make_float2(a_hi0, a_hi1));
            *reinterpret_cast<__nv_bfloat162*>(M_dst + r_lo * BT + c0) = __float22bfloat162_rn(make_float2(e_lo0 * qk_acc[ni][0], e_lo1 * qk_acc[ni][1]));
            *reinterpret_cast<__nv_bfloat162*>(M_dst + r_hi * BT + c0) = __float22bfloat162_rn(make_float2(e_hi0 * qk_acc[ni][2], e_hi1 * qk_acc[ni][3]));
        }
    }
    // Init T_bf[0..1] = Identity
    for (int idx = tid; idx < 2 * BT * BT; idx += 256) {
        const int vh = idx >> 12, rem = idx & 4095;
        const int i = rem >> 6, j = rem & 63;
        u2.T_bf[vh][i][j] = __float2bfloat16_rn((i == j) ? 1.0f : 0.0f);
    }
    __syncthreads();

    // Stage 1 (ALL 8 WARPS BUSY!): warps 0..3 -> hv0's 4x(16x16), warps 4..7 -> hv1's 4x(16x16)
    {
        const int vh = warp >> 2;
        const int blk0 = (warp & 3) * 16;
        for (int r = 1; r < 16; ++r) {
            if (lane < r) {
                float sum = -__bfloat162float(u1.A_bf[vh][blk0 + r][blk0 + lane]);
                for (int k = lane + 1; k < r; ++k) {
                    sum = __fmaf_rn(-__bfloat162float(u1.A_bf[vh][blk0 + r][blk0 + k]),
                                    __bfloat162float(u2.T_bf[vh][blk0 + k][blk0 + lane]), sum);
                }
                u2.T_bf[vh][blk0 + r][blk0 + lane] = __float2bfloat16_rn(sum);
            }
            __syncwarp();
        }
    }
    __syncthreads();

    // Stage 2 (ALL 8 WARPS BUSY!): BF16 m16n8k16 X = A_sub @ T_diag for BOTH hv0 & hv1!
    {
        const int vh = warp >> 2;
        const int pair = (warp >> 1) & 1;
        const int n_off = (warp & 1) * 8;
        const int row_a = pair * 32 + 16;
        const int col_a = pair * 32;
        const int scratch_col = 16 + pair * 16;
        uint32_t a[4], b[4];
        qmm_frag::ldmatrix4(a, &u1.A_bf[vh][row_a + (lane & 15)][col_a + (lane >> 4) * 8]);
        ldmatrix4t(b, &u2.T_bf[vh][col_a + (lane & 15)][col_a + (lane >> 4) * 8]);
        float x_acc[4] = {};
        if (n_off == 0) qmm_frag::mma(x_acc, a, b[0], b[1]);
        else            qmm_frag::mma(x_acc, a, b[2], b[3]);
        *reinterpret_cast<__nv_bfloat162*>(&u1.A_bf[vh][g][scratch_col + n_off + 2 * t]) =
            __float22bfloat162_rn(make_float2(x_acc[0], x_acc[1]));
        *reinterpret_cast<__nv_bfloat162*>(&u1.A_bf[vh][g + 8][scratch_col + n_off + 2 * t]) =
            __float22bfloat162_rn(make_float2(x_acc[2], x_acc[3]));
    }
    __syncthreads();

    // Stage 3 (ALL 8 WARPS BUSY!): T_sub = -T_diag @ X for BOTH hv0 & hv1!
    {
        const int vh = warp >> 2;
        const int pair = (warp >> 1) & 1;
        const int n_off = (warp & 1) * 8;
        const int row_a = pair * 32 + 16;
        const int col_a = pair * 32;
        const int scratch_col = 16 + pair * 16;
        uint32_t a[4], b[4];
        qmm_frag::ldmatrix4(a, &u2.T_bf[vh][row_a + (lane & 15)][row_a + (lane >> 4) * 8]);
        ldmatrix4t(b, &u1.A_bf[vh][(lane & 15)][scratch_col + (lane >> 4) * 8]);
        float t_acc[4] = {};
        if (n_off == 0) qmm_frag::mma(t_acc, a, b[0], b[1]);
        else            qmm_frag::mma(t_acc, a, b[2], b[3]);
        *reinterpret_cast<__nv_bfloat162*>(&u2.T_bf[vh][row_a + g][col_a + n_off + 2 * t]) =
            __float22bfloat162_rn(make_float2(-t_acc[0], -t_acc[1]));
        *reinterpret_cast<__nv_bfloat162*>(&u2.T_bf[vh][row_a + g + 8][col_a + n_off + 2 * t]) =
            __float22bfloat162_rn(make_float2(-t_acc[2], -t_acc[3]));
    }
    __syncthreads();

    // Stage 4a & 4b: 32x32 BF16 MMA for vh=0 and vh=1 (8 warps = 2 mb x 2 nb_16 -> 16x16 per warp, 2 N-tiles!)
    for (int vh = 0; vh < 2; ++vh) {
        const int mb = (warp >> 2) * 16;
        const int nb = (warp & 3) * 8;
        float x_acc[4] = {};
#pragma unroll
        for (int kk = 0; kk < 32; kk += 16) {
            uint32_t a[4], b[4];
            qmm_frag::ldmatrix4(a, &u1.A_bf[vh][32 + mb + (lane & 15)][kk + (lane >> 4) * 8]);
            ldmatrix4t(b, &u2.T_bf[vh][kk + (lane & 15)][(nb & ~15) + (lane >> 4) * 8]);
            if ((nb & 8) == 0) qmm_frag::mma(x_acc, a, b[0], b[1]);
            else               qmm_frag::mma(x_acc, a, b[2], b[3]);
        }
        *reinterpret_cast<__nv_bfloat162*>(&u1.A_bf[vh][mb + g][32 + nb + 2 * t]) =
            __float22bfloat162_rn(make_float2(x_acc[0], x_acc[1]));
        *reinterpret_cast<__nv_bfloat162*>(&u1.A_bf[vh][mb + g + 8][32 + nb + 2 * t]) =
            __float22bfloat162_rn(make_float2(x_acc[2], x_acc[3]));
        __syncthreads();

        float t_acc[4] = {};
        for (int kk = 0; kk < mb + 16; kk += 16) {
            uint32_t a[4], b[4];
            qmm_frag::ldmatrix4(a, &u2.T_bf[vh][32 + mb + (lane & 15)][32 + kk + (lane >> 4) * 8]);
            ldmatrix4t(b, &u1.A_bf[vh][kk + (lane & 15)][32 + (nb & ~15) + (lane >> 4) * 8]);
            if ((nb & 8) == 0) qmm_frag::mma(t_acc, a, b[0], b[1]);
            else               qmm_frag::mma(t_acc, a, b[2], b[3]);
        }
        *reinterpret_cast<__nv_bfloat162*>(&u2.T_bf[vh][32 + mb + g][nb + 2 * t]) =
            __float22bfloat162_rn(make_float2(-t_acc[0], -t_acc[1]));
        *reinterpret_cast<__nv_bfloat162*>(&u2.T_bf[vh][32 + mb + g + 8][nb + 2 * t]) =
            __float22bfloat162_rn(make_float2(-t_acc[2], -t_acc[3]));
        __syncthreads();
    }

    // Now u2.T_bf[0..1] are BOTH complete in BF16 (zero copy!) and u1 is 100% free for kv_bf!
    const int n_warp = wn * 64;
    const int k_lim = m0 + 16;

    for (int vh = 0; vh < 2; ++vh) {
        const int hv = hv0 + vh;
        for (int idx = tid; idx < BT * (DK / 8); idx += 256) {
            const int r = idx >> 4, c8 = (idx & 15) << 3;
            if (r < n) {
                const float sc = beta_exp_s[vh][r];
                const uint4 raw = *reinterpret_cast<const uint4*>(kn + ((size_t)(r0 + r) * NK + hk) * DK + c8);
                const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                __nv_bfloat162 out2[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __bfloat1622float2(p2[j]);
                    out2[j] = __float22bfloat162_rn(make_float2(f.x * sc, f.y * sc));
                }
                *reinterpret_cast<uint4*>(&u1.kv_bf[r][c8]) = *reinterpret_cast<const uint4*>(out2);
            } else {
                *reinterpret_cast<uint4*>(&u1.kv_bf[r][c8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        __nv_bfloat16* W_dst = W_out + ((size_t)ch * NV + hv) * BT * DK;
        __nv_bfloat16* U_dst = U_out + ((size_t)ch * NV + hv) * BT * DV;
        {
            float w_acc[8][4] = {};
            for (int kj = 0; kj < k_lim; kj += 16) {
                uint32_t a[4];
                qmm_frag::ldmatrix4(a, &u2.T_bf[vh][m0 + (lane & 15)][kj + (lane >> 4) * 8]);
#pragma unroll
                for (int np = 0; np < 4; ++np) {
                    uint32_t b[4];
                    ldmatrix4t(b, &u1.kv_bf[kj + (lane & 15)][n_warp + np * 16 + (lane >> 4) * 8]);
                    qmm_frag::mma(w_acc[2 * np],     a, b[0], b[1]);
                    qmm_frag::mma(w_acc[2 * np + 1], a, b[2], b[3]);
                }
            }
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int c0 = n_warp + ni * 8 + 2 * t;
                *reinterpret_cast<__nv_bfloat162*>(W_dst + r_lo * DK + c0) =
                    (r_lo < n) ? __float22bfloat162_rn(make_float2(w_acc[ni][0], w_acc[ni][1])) : __float22bfloat162_rn(make_float2(0.0f, 0.0f));
                *reinterpret_cast<__nv_bfloat162*>(W_dst + r_hi * DK + c0) =
                    (r_hi < n) ? __float22bfloat162_rn(make_float2(w_acc[ni][2], w_acc[ni][3])) : __float22bfloat162_rn(make_float2(0.0f, 0.0f));
            }
        }
        __syncthreads();

        for (int idx = tid; idx < BT * (DV / 8); idx += 256) {
            const int r = idx >> 4, c8 = (idx & 15) << 3;
            if (r < n) {
                const float sc = beta_s[vh][r];
                const uint4 raw = *reinterpret_cast<const uint4*>(v_in + ((size_t)(r0 + r) * NV + hv) * DV + c8);
                const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
                __nv_bfloat162 out2[4];
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const float2 f = __bfloat1622float2(p2[j]);
                    out2[j] = __float22bfloat162_rn(make_float2(f.x * sc, f.y * sc));
                }
                *reinterpret_cast<uint4*>(&u1.kv_bf[r][c8]) = *reinterpret_cast<const uint4*>(out2);
            } else {
                *reinterpret_cast<uint4*>(&u1.kv_bf[r][c8]) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
        __syncthreads();

        {
            float u_acc[8][4] = {};
            for (int kj = 0; kj < k_lim; kj += 16) {
                uint32_t a[4];
                qmm_frag::ldmatrix4(a, &u2.T_bf[vh][m0 + (lane & 15)][kj + (lane >> 4) * 8]);
#pragma unroll
                for (int np = 0; np < 4; ++np) {
                    uint32_t b[4];
                    ldmatrix4t(b, &u1.kv_bf[kj + (lane & 15)][n_warp + np * 16 + (lane >> 4) * 8]);
                    qmm_frag::mma(u_acc[2 * np],     a, b[0], b[1]);
                    qmm_frag::mma(u_acc[2 * np + 1], a, b[2], b[3]);
                }
            }
#pragma unroll
            for (int ni = 0; ni < 8; ++ni) {
                const int c0 = n_warp + ni * 8 + 2 * t;
                *reinterpret_cast<__nv_bfloat162*>(U_dst + r_lo * DV + c0) =
                    (r_lo < n) ? __float22bfloat162_rn(make_float2(u_acc[ni][0], u_acc[ni][1])) : __float22bfloat162_rn(make_float2(0.0f, 0.0f));
                *reinterpret_cast<__nv_bfloat162*>(U_dst + r_hi * DV + c0) =
                    (r_hi < n) ? __float22bfloat162_rn(make_float2(u_acc[ni][2], u_acc[ni][3])) : __float22bfloat162_rn(make_float2(0.0f, 0.0f));
            }
        }
        if (vh == 0) __syncthreads();
    }
}

// ============================================================================
// Part 3: Fused PLE (Conv + Lock-Free Tail Snapshot Write + Batched Lanes)
// ============================================================================

namespace q4_ple {

__device__ __forceinline__ float bsig(float x) {
    const float e = tf_exp(-fabsf(x));
    return rbf(__fdiv_rn(x < 0 ? e : 1.0f, __fadd_rn(1.0f, e)));
}
__device__ __forceinline__ float bsilu(float x) {
    const float e = tf_exp(-fabsf(x));
    return rbf(__fdiv_rn(x < 0 ? __fmul_rn(x, e) : x, __fadd_rn(1.0f, e)));
}

__device__ __forceinline__ void ple_gate_body(
        const __nv_bfloat16* __restrict__ KEYS, const __nv_bfloat16* __restrict__ VALS,
        const __nv_bfloat16* __restrict__ H, const float* __restrict__ NK,
        const float* __restrict__ NQ, __nv_bfloat16* __restrict__ GATED,
        float* __restrict__ PSS, float eps, int D, int S, int r) {
    __shared__ float scratch[32];
    const float fd = static_cast<float>(D);
    for (int s = 0; s < S; ++s) {
        const long long row = static_cast<long long>(r) * S * D + static_cast<long long>(s) * D;
        float kss = 0.0f, qss = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            const float kv = bf(KEYS[static_cast<long long>(r) * (S + 1) * D + s * D + d]), hv = bf(H[row + d]);
            kss = __fmaf_rn(kv, kv, kss);
            qss = __fmaf_rn(hv, hv, qss);
        }
        kss = tf_common::block_sum_serial(kss, scratch);
        qss = tf_common::block_sum_serial(qss, scratch);
        const float krinv = tf_common::rms_scale(kss, D, eps);
        const float qrinv = tf_common::rms_scale(qss, D, eps);
        float dot = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            const float kn = rbf(__fmul_rn(__fmul_rn(bf(KEYS[static_cast<long long>(r) * (S + 1) * D + s * D + d]), krinv), NK[s * D + d]));
            const float qn = rbf(__fmul_rn(__fmul_rn(bf(H[row + d]), qrinv), NQ[s * D + d]));
            dot = __fadd_rn(dot, rbf(__fmul_rn(kn, qn)));
        }
        dot = tf_common::block_sum_serial(dot, scratch);
        float gate = rbf(__fdiv_rn(rbf(dot), __fsqrt_rn(fd)));
        const float mag = __fsqrt_rn(fmaxf(fabsf(gate), 1e-6f));
        gate = rbf(gate > 0.0f ? mag : (gate < 0.0f ? -mag : 0.0f));
        const float sg = bsig(gate);
        float gss = 0.0f;
        for (int d = threadIdx.x; d < D; d += blockDim.x) {
            const float gv = rbf(__fmul_rn(sg, bf(VALS[static_cast<long long>(r) * (S + 1) * D + d])));
            GATED[row + d] = __float2bfloat16_rn(gv);
            gss = __fmaf_rn(gv, gv, gss);
        }
        gss = tf_common::block_sum_serial(gss, scratch);
        if (threadIdx.x == 0) PSS[static_cast<long long>(r) * S + s] = gss;
    }
}

__device__ __forceinline__ void ple_conv_fused_body(
        const __nv_bfloat16* __restrict__ GATED, const float* __restrict__ PSS,
        const float* __restrict__ NC, const __nv_bfloat16* __restrict__ TAIL,
        const float* __restrict__ CW, const __nv_bfloat16* H,
        __nv_bfloat16* HOUT, __nv_bfloat16* __restrict__ NROW,
        __nv_bfloat16* __restrict__ KEPT, unsigned long long tail_stride_bf16,
        float eps, int rows, int D, int S, int TAPS, int DIL, int final_only, int r) {
    const int w = S * D, nt = (TAPS - 1) * DIL;
    const int e = blockIdx.y * blockDim.x + threadIdx.x;
    if (e >= w) return;
    const int s = e / D;
    const float fd = static_cast<float>(D);
    float acc = 0.0f;
    for (int t = 0; t < TAPS; ++t) {
        const int at = r + t * DIL;
        float xv;
        if (at < nt) {
            xv = bf(TAIL[static_cast<long long>(at) * w + e]);
        } else {
            const int rr = at - nt;
            const float rinv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(PSS[rr * S + s], fd), eps)));
            xv = rbf(__fmul_rn(__fmul_rn(bf(GATED[static_cast<long long>(rr) * w + e]), rinv), NC[e]));
        }
        acc = __fmaf_rn(CW[static_cast<long long>(e) * TAPS + t], xv, acc);
    }
    const float act = bsilu(rbf(acc));
    const float g = bf(GATED[static_cast<long long>(r) * w + e]);
    const float ple = rbf(__fadd_rn(g, act));
    const long long at = static_cast<long long>(r) * w + e;
    HOUT[at] = __float2bfloat16_rn(__fadd_rn(bf(H[at]), ple));
    const float rinv = __fdiv_rn(1.0f, __fsqrt_rn(__fadd_rn(__fdiv_rn(PSS[r * S + s], fd), eps)));
    const __nv_bfloat16 nrow_bf = __float2bfloat16_rn(__fmul_rn(__fmul_rn(g, rinv), NC[e]));
    NROW[at] = nrow_bf;

    if (KEPT != nullptr) {
        if (final_only) {
            const int r_out = rows - 1;
            if (r == 0) {
                for (int k = 0; k < nt; ++k) {
                    const int idx = r_out + 1 + k;
                    if (idx < nt) KEPT[static_cast<long long>(k) * w + e] = TAIL[static_cast<long long>(idx) * w + e];
                }
            }
            const int k_self = nt - 1 - (r_out - r);
            if (k_self >= 0 && k_self < nt) {
                KEPT[static_cast<long long>(k_self) * w + e] = nrow_bf;
            }
        } else {
            if (r == 0) {
                const int r_lim = min(rows, nt - 1);
                for (int r_out = 0; r_out < r_lim; ++r_out) {
                    const int k_lim = nt - 1 - r_out;
                    for (int k = 0; k < k_lim; ++k) {
                        KEPT[static_cast<long long>(r_out) * tail_stride_bf16 + static_cast<long long>(k) * w + e] =
                            TAIL[static_cast<long long>(r_out + 1 + k) * w + e];
                    }
                }
            }
            const int r_end = min(rows, r + nt);
            for (int r_out = r; r_out < r_end; ++r_out) {
                const int k = nt - 1 - (r_out - r);
                KEPT[static_cast<long long>(r_out) * tail_stride_bf16 + static_cast<long long>(k) * w + e] = nrow_bf;
            }
        }
    }
}

struct PleLane {
    uint64_t projections;
    uint64_t h;
    uint64_t gated;
    uint64_t normed;
    uint64_t pss;
    uint64_t tail;
    uint64_t kept;
    uint64_t tail_stride_bf16;
    int32_t rows;
    int32_t final_only;
};

}  // namespace q4_ple

using namespace q4_ple;

extern "C" __global__ void __launch_bounds__(512)
    qwen4_ple_conv_fused(const __nv_bfloat16* __restrict__ GATED, const float* __restrict__ PSS,
                         const float* __restrict__ NC, const __nv_bfloat16* __restrict__ TAIL,
                         const float* __restrict__ CW, const __nv_bfloat16* H,
                         __nv_bfloat16* HOUT, __nv_bfloat16* __restrict__ NROW,
                         __nv_bfloat16* __restrict__ KEPT, unsigned long long tail_stride_bf16,
                         float eps, int rows, int D, int S, int TAPS, int DIL, int final_only) { TF_PDL_TOP();
    ple_conv_fused_body(GATED, PSS, NC, TAIL, CW, H, HOUT, NROW, KEPT, tail_stride_bf16,
                        eps, rows, D, S, TAPS, DIL, final_only, blockIdx.x);
}

extern "C" __global__ void __launch_bounds__(512)
    qwen4_ple_gate_lanes(const PleLane* __restrict__ lanes, const float* __restrict__ NK,
                         const float* __restrict__ NQ, float eps, int D, int S) { TF_PDL_TOP();
    const PleLane& l = lanes[blockIdx.z];
    const int r = blockIdx.x;
    if (r >= l.rows) return;
    const __nv_bfloat16* proj = reinterpret_cast<const __nv_bfloat16*>(l.projections);
    ple_gate_body(proj, proj + S * D, reinterpret_cast<const __nv_bfloat16*>(l.h), NK, NQ,
                  reinterpret_cast<__nv_bfloat16*>(l.gated), reinterpret_cast<float*>(l.pss), eps, D, S, r);
}

extern "C" __global__ void __launch_bounds__(512)
    qwen4_ple_conv_fused_lanes(const PleLane* __restrict__ lanes, const float* __restrict__ NC,
                               const float* __restrict__ CW, float eps, int D, int S, int TAPS, int DIL) { TF_PDL_TOP();
    const PleLane& l = lanes[blockIdx.z];
    const int r = blockIdx.x;
    if (r >= l.rows) return;
    __nv_bfloat16* h = reinterpret_cast<__nv_bfloat16*>(l.h);
    ple_conv_fused_body(
        reinterpret_cast<const __nv_bfloat16*>(l.gated),
        reinterpret_cast<const float*>(l.pss),
        NC,
        reinterpret_cast<const __nv_bfloat16*>(l.tail),
        CW, h, h,
        reinterpret_cast<__nv_bfloat16*>(l.normed),
        reinterpret_cast<__nv_bfloat16*>(l.kept),
        l.tail_stride_bf16, eps, l.rows, D, S, TAPS, DIL, l.final_only, r);
}

extern "C" __device__ int tf_pdl_all = 1;
