#include "tf_pdl.cuh"
// BF16-activation projections over raw BF16, MLX4/8, FP8 and NVFP4 checkpoint layouts,
// plus fast vectorized M=1 BF16 GEMV, multi-CTA Split-K small-N projection, BK=64 & BK=32 Tensor Core
// BF16 GEMM with single-launch deterministic Split-K, multi-destination fusion, fused HC epilogues,
// fused hc_up + hc_mix Tensor Core kernels, and stream broadcast helpers.
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <math.h>
#include <stdint.h>
#include "common/glue_math.cuh"
#define TF_INLINE __device__ __forceinline__
#define TF_DATA
#define TF_INDEX unsigned long long
#define TF_FROM_BITS __uint_as_float
#define TF_TO_BITS __float_as_uint
#define TF_LDEXP ldexpf
#define TF_FMA __fmaf_rn
#define TF_HALF(bits) __half2float(__ushort_as_half(bits))
#include "../metal/core/weight_only.h"
#include "common/qmm_frag.cuh"

template<int CONTROL>
__device__ __forceinline__ void tf_wo_run(const unsigned short* x, const unsigned char* w,
    const unsigned char* s, const unsigned char* b, unsigned short* out, TfWeightOnly p, int repetition) {
    const int row = blockIdx.y, lane = threadIdx.x & 31;
    const int col = blockIdx.x * 4 + (threadIdx.x >> 5);
    if (col >= p.n || row >= p.rows) return;
    float total = 0.0f;
    for (int first = 0; first < p.k; first += p.group) {
        float partial = tf_wo_partial(x, w, s, b, p, row, col, first, lane, CONTROL);
        for (int offset = 16; offset; offset >>= 1) {
            partial += __shfl_xor_sync(0xffffffffu, partial, offset);
            if (CONTROL == 4) partial = tf_wo_bf(tf_wo_round(partial));
        }
        total += partial;
        if (CONTROL == 4) total = tf_wo_bf(tf_wo_round(total));
    }
    if (CONTROL == 1 && isnan(total)) total = 0.0f;
    if (CONTROL == 2) total += float(repetition);
    if (lane == 0) out[(TF_INDEX)row * p.n + col] = tf_wo_round(total);
}
#define TF_WO_KERNEL(NAME, CONTROL) \
extern "C" __global__ void __launch_bounds__(128) NAME(const unsigned short* x, const unsigned char* w, \
const unsigned char* s, const unsigned char* b, unsigned short* out, TfWeightOnly p, int repetition) { TF_PDL_TOP(); \
    tf_wo_run<CONTROL>(x, w, s, b, out, p, repetition); \
}
TF_WO_KERNEL(tf_qwen4_projection, 0)
TF_WO_KERNEL(tf_qwen4_projection_bad_nan, 1)
TF_WO_KERNEL(tf_qwen4_projection_bad_repeat, 2)
TF_WO_KERNEL(tf_qwen4_projection_bad_tail, 3)
TF_WO_KERNEL(tf_qwen4_projection_bad_sums, 4)

__device__ __forceinline__ float tf_bf16_dot8_acc(uint4 xv, uint4 wv, float s) {
    s = TF_FMA(__uint_as_float((xv.x & 0xffffu) << 16), __uint_as_float((wv.x & 0xffffu) << 16), s);
    s = TF_FMA(__uint_as_float(xv.x & 0xffff0000u),      __uint_as_float(wv.x & 0xffff0000u),      s);
    s = TF_FMA(__uint_as_float((xv.y & 0xffffu) << 16), __uint_as_float((wv.y & 0xffffu) << 16), s);
    s = TF_FMA(__uint_as_float(xv.y & 0xffff0000u),      __uint_as_float(wv.y & 0xffff0000u),      s);
    s = TF_FMA(__uint_as_float((xv.z & 0xffffu) << 16), __uint_as_float((wv.z & 0xffffu) << 16), s);
    s = TF_FMA(__uint_as_float(xv.z & 0xffff0000u),      __uint_as_float(wv.z & 0xffff0000u),      s);
    s = TF_FMA(__uint_as_float((xv.w & 0xffffu) << 16), __uint_as_float((wv.w & 0xffffu) << 16), s);
    s = TF_FMA(__uint_as_float(xv.w & 0xffff0000u),      __uint_as_float(wv.w & 0xffff0000u),      s);
    return s;
}

__device__ __forceinline__ float tf_bf16_dot8(uint4 xv, uint4 wv) {
    return tf_bf16_dot8_acc(xv, wv, 0.0f);
}

__device__ __forceinline__ float tf_fast_rcp_approx(float x) {
    float r;
    asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ uint4 tf_ld_cs_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

// Exhaustively verified 0 / 65,536 BF16 diffs HC activation (S=4, injection=0) fused into hc.down epilogue.
__device__ __forceinline__ unsigned short tf_hc_act_s4_from_f32(float v) {
    const unsigned short xb = tf_wo_round(v);
    if (xb == 0xbc80u) return 0xbb00u;
    const float xf = tf_wo_bf(xb);
    const float d = tf_wo_bf(tf_wo_round(__fmul_rn(xf, 0.25f)));
    const float e = __expf(-fabsf(d));
    const float num = (d < 0.0f) ? __fmul_rn(d, e) : d;
    return tf_wo_round(__fmul_rn(num, __frcp_rn(__fadd_rn(1.0f, e))));
}

// Exhaustively verified 0 / 65,536 BF16 diffs vs tf_glue::rbf(tf_glue::tf_sigmoid(x)) on sm_80/sm_86.
__device__ __forceinline__ float tf_fast_sig_bf16(float x) {
    return tf_glue::rbf(tf_fast_rcp_approx(__fadd_rn(1.0f, __expf(-x))));
}

// Vectorized 128-bit (uint4) BF16 projection for small-N row-major matrices (N < 128 or unaligned N, K % 8 == 0),
// tiling up to 8 rows per block to reuse weight loads and writing directly at row stride ldo.
extern "C" __global__ void __launch_bounds__(256) qwen4_bf16_proj_vec(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ w,
    unsigned short* __restrict__ out,
    int rows, int n, int k, int ldo) { TF_PDL_TOP();
    const int col = blockIdx.x;
    const int row0 = blockIdx.y * 8;
    if (col >= n || row0 >= rows) return;
    int r_cnt = rows - row0;
    if (r_cnt > 8) r_cnt = 8;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k8 = k >> 3;
    const uint4* w_row = reinterpret_cast<const uint4*>(w + (TF_INDEX)col * k);

    __shared__ float smem[8][8];

    if (r_cnt == 1) {
        const uint4* x_row = reinterpret_cast<const uint4*>(x + (TF_INDEX)row0 * k);
        float acc = 0.0f;
        for (int i = tid; i < k8; i += 256) {
            acc = tf_bf16_dot8_acc(x_row[i], w_row[i], acc);
        }
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if (lane == 0) smem[0][warp] = acc;
        __syncthreads();
        if (tid == 0) {
            float total = smem[0][0] + smem[0][1] + smem[0][2] + smem[0][3] +
                          smem[0][4] + smem[0][5] + smem[0][6] + smem[0][7];
            out[(TF_INDEX)row0 * ldo + col] = tf_wo_round(total);
        }
        return;
    }

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int i = tid; i < k8; i += 256) {
        const uint4 wv = w_row[i];
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            if (r < r_cnt) {
                const uint4 xv = reinterpret_cast<const uint4*>(x + (TF_INDEX)(row0 + r) * k)[i];
                acc[r] = tf_bf16_dot8_acc(xv, wv, acc[r]);
            }
        }
    }
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        if (r < r_cnt) {
            float v = acc[r];
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0) smem[r][warp] = v;
        }
    }
    __syncthreads();
    if (tid < r_cnt) {
        float total = smem[tid][0] + smem[tid][1] + smem[tid][2] + smem[tid][3] +
                      smem[tid][4] + smem[tid][5] + smem[tid][6] + smem[tid][7];
        out[(TF_INDEX)(row0 + tid) * ldo + col] = tf_wo_round(total);
    }
}

// ============================================================================
// Multi-matrix BF16 descriptor (up to 4 row-major BF16 matrices sharing input x)
// Supports both single packed destination (`p[i].out == nullptr`) and independent per-part
// destination pointers (`p[i].out != nullptr` with per-part `p[i].ldo`).
// ============================================================================
struct TfBf16Part {
    const unsigned short* w;
    unsigned short* out;
    int n;
    int col_off;
    int ldo;
    int _pad;
};

struct TfBf16Multi {
    TfBf16Part p[4];
    int count;
    int total_n;
};
static_assert(sizeof(TfBf16Part) == 32 && sizeof(TfBf16Multi) == 136, "TfBf16Multi ABI");

struct TfResolvedPart {
    const unsigned short* w;
    unsigned short* out;
    int col_off;
    int ldo;
    int part_n;
    int local_col;
};

// Compile-time-indexed part resolution so TfBf16Multi stays in constant memory with 0 stack frame.
__device__ __forceinline__ TfResolvedPart tf_resolve_bf16_part(const TfBf16Multi& parts, int gcol) {
    if (parts.count <= 1 || gcol < parts.p[0].n)
        return { parts.p[0].w, parts.p[0].out, parts.p[0].col_off, parts.p[0].ldo, parts.p[0].n, gcol };
    int rem = gcol - parts.p[0].n;
    if (parts.count == 2 || rem < parts.p[1].n)
        return { parts.p[1].w, parts.p[1].out, parts.p[1].col_off, parts.p[1].ldo, parts.p[1].n, rem };
    rem -= parts.p[1].n;
    if (parts.count == 3 || rem < parts.p[2].n)
        return { parts.p[2].w, parts.p[2].out, parts.p[2].col_off, parts.p[2].ldo, parts.p[2].n, rem };
    rem -= parts.p[2].n;
    return { parts.p[3].w, parts.p[3].out, parts.p[3].col_off, parts.p[3].ldo, parts.p[3].n, rem };
}

__device__ __forceinline__ void tf_store_epi_pair(
    const TfBf16Multi& parts,
    __nv_bfloat16* default_out,
    int default_ldo,
    int row, int gcol,
    float v0, float v1,
    int act_mode) {
    const TfResolvedPart rp0 = tf_resolve_bf16_part(parts, gcol);
    unsigned short* dst0 = rp0.out ? rp0.out : reinterpret_cast<unsigned short*>(default_out);
    const int ldo0 = rp0.out ? rp0.ldo : default_ldo;
    const int col0 = (rp0.out ? 0 : rp0.col_off) + rp0.local_col;
    const bool pair_same = (rp0.local_col + 1 < rp0.part_n);
    const bool has1 = (gcol + 1 < parts.total_n);

    if (act_mode == 1) {
        dst0[static_cast<size_t>(row) * ldo0 + col0] = tf_hc_act_s4_from_f32(v0);
        if (has1) {
            if (pair_same) {
                dst0[static_cast<size_t>(row) * ldo0 + col0 + 1] = tf_hc_act_s4_from_f32(v1);
            } else {
                const TfResolvedPart rp1 = tf_resolve_bf16_part(parts, gcol + 1);
                unsigned short* dst1 = rp1.out ? rp1.out : reinterpret_cast<unsigned short*>(default_out);
                const int ldo1 = rp1.out ? rp1.ldo : default_ldo;
                const int col1 = (rp1.out ? 0 : rp1.col_off) + rp1.local_col;
                dst1[static_cast<size_t>(row) * ldo1 + col1] = tf_hc_act_s4_from_f32(v1);
            }
        }
        return;
    }

    unsigned short* row_out0 = dst0 + static_cast<size_t>(row) * ldo0;
    if (pair_same && ((reinterpret_cast<uintptr_t>(row_out0 + col0) & 3u) == 0u)) {
        *reinterpret_cast<__nv_bfloat162*>(row_out0 + col0) = __floats2bfloat162_rn(v0, v1);
    } else {
        row_out0[col0] = tf_wo_round(v0);
        if (has1) {
            if (pair_same) {
                row_out0[col0 + 1] = tf_wo_round(v1);
            } else {
                const TfResolvedPart rp1 = tf_resolve_bf16_part(parts, gcol + 1);
                unsigned short* dst1 = rp1.out ? rp1.out : reinterpret_cast<unsigned short*>(default_out);
                const int ldo1 = rp1.out ? rp1.ldo : default_ldo;
                const int col1 = (rp1.out ? 0 : rp1.col_off) + rp1.local_col;
                dst1[static_cast<size_t>(row) * ldo1 + col1] = tf_wo_round(v1);
            }
        }
    }
}

// Single-launch M=1 multi-warp-per-row BF16 GEMV (128 threads = 4 warps per output column).
extern "C" __global__ void __launch_bounds__(128) qwen4_bf16_gemv_m1_cta128(
    const unsigned short* __restrict__ x,
    TfBf16Multi parts,
    unsigned short* __restrict__ out,
    int k) { TF_PDL_TOP();
    const int gcol = static_cast<int>(blockIdx.x);
    if (gcol >= parts.total_n) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const TfResolvedPart rp = tf_resolve_bf16_part(parts, gcol);
    const uint4* w_row = reinterpret_cast<const uint4*>(rp.w + static_cast<size_t>(rp.local_col) * k);
    const uint4* x_vec = reinterpret_cast<const uint4*>(x);
    const int k8 = k >> 3;

    float a0 = 0.f, a1 = 0.f;
    int i = tid;
    for (; i + 128 < k8; i += 256) {
        const uint4 x0 = __ldg(x_vec + i),       x1 = __ldg(x_vec + i + 128);
        const uint4 w0 = __ldg(w_row + i),       w1 = __ldg(w_row + i + 128);
        a0 = tf_bf16_dot8_acc(x0, w0, a0);
        a1 = tf_bf16_dot8_acc(x1, w1, a1);
    }
    float acc = a0 + a1;
    for (; i < k8; i += 128) {
        acc = tf_bf16_dot8_acc(__ldg(x_vec + i), __ldg(w_row + i), acc);
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);

    __shared__ float sm[4];
    if (lane == 0) sm[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        unsigned short* dst = rp.out ? rp.out : out;
        const int col = (rp.out ? 0 : rp.col_off) + rp.local_col;
        dst[col] = tf_wo_round((sm[0] + sm[1]) + (sm[2] + sm[3]));
    }
}

// Single-launch M=1 register-cached-x BF16 GEMV (4 output columns per warp, 4 warps = 16 cols/CTA).
extern "C" __global__ void __launch_bounds__(128) qwen4_bf16_gemv_m1_r4(
    const unsigned short* __restrict__ x,
    TfBf16Multi parts,
    unsigned short* __restrict__ out,
    int k) { TF_PDL_TOP();
    const int warp_id = static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int gcol0 = warp_id * 4;
    if (gcol0 >= parts.total_n) return;
    const int k8 = k >> 3;
    const uint4* x_vec = reinterpret_cast<const uint4*>(x);

    const uint4* wr[4];
    unsigned short* dsts[4];
    int col_offs[4], lcols[4];
    bool val[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        val[u] = (gcol0 + u < parts.total_n);
        const TfResolvedPart rp = val[u] ? tf_resolve_bf16_part(parts, gcol0 + u)
                                         : TfResolvedPart{ parts.p[0].w, nullptr, 0, 0, 0, 0 };
        wr[u] = reinterpret_cast<const uint4*>(rp.w + static_cast<size_t>(rp.local_col) * k);
        dsts[u] = rp.out ? rp.out : out;
        col_offs[u] = rp.out ? 0 : rp.col_off;
        lcols[u] = rp.local_col;
    }

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    if (k8 == 32) {
        const uint4 xv = __ldg(x_vec + lane);
        uint4 wv[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) wv[u] = val[u] ? __ldg(wr[u] + lane) : make_uint4(0, 0, 0, 0);
        #pragma unroll
        for (int u = 0; u < 4; ++u) if (val[u]) acc[u] = tf_bf16_dot8(xv, wv[u]);
    } else if (k8 == 64) {
        const uint4 xv0 = __ldg(x_vec + lane);
        const uint4 xv1 = __ldg(x_vec + lane + 32);
        uint4 w0[4], w1[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            w0[u] = val[u] ? __ldg(wr[u] + lane)      : make_uint4(0, 0, 0, 0);
            w1[u] = val[u] ? __ldg(wr[u] + lane + 32) : make_uint4(0, 0, 0, 0);
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) if (val[u]) {
            float s = tf_bf16_dot8(xv0, w0[u]);
            acc[u] = tf_bf16_dot8_acc(xv1, w1[u], s);
        }
    } else {
        for (int i = lane; i < k8; i += 32) {
            const uint4 xv = __ldg(x_vec + i);
            uint4 wv[4];
            #pragma unroll
            for (int u = 0; u < 4; ++u) wv[u] = val[u] ? __ldg(wr[u] + i) : make_uint4(0, 0, 0, 0);
            #pragma unroll
            for (int u = 0; u < 4; ++u) if (val[u]) acc[u] = tf_bf16_dot8_acc(xv, wv[u], acc[u]);
        }
    }
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        for (int off = 16; off > 0; off >>= 1) acc[u] += __shfl_xor_sync(0xffffffffu, acc[u], off);
    }
    if (lane == 0) {
        #pragma unroll
        for (int u = 0; u < 4; ++u) if (val[u]) dsts[u][col_offs[u] + lcols[u]] = tf_wo_round(acc[u]);
    }
}

// Fast shift-mask BF16->FP32 8-element dot product (0 spills, exact FP32 FMA).
__device__ __forceinline__ float tf_bf16_dot8_fast(uint4 a, uint4 b, float acc) {
    float a0 = __uint_as_float(a.x << 16), a1 = __uint_as_float(a.x & 0xffff0000u);
    float b0 = __uint_as_float(b.x << 16), b1 = __uint_as_float(b.x & 0xffff0000u);
    acc = __fmaf_rn(a0, b0, __fmaf_rn(a1, b1, acc));
    a0 = __uint_as_float(a.y << 16); a1 = __uint_as_float(a.y & 0xffff0000u);
    b0 = __uint_as_float(b.y << 16); b1 = __uint_as_float(b.y & 0xffff0000u);
    acc = __fmaf_rn(a0, b0, __fmaf_rn(a1, b1, acc));
    a0 = __uint_as_float(a.z << 16); a1 = __uint_as_float(a.z & 0xffff0000u);
    b0 = __uint_as_float(b.z << 16); b1 = __uint_as_float(b.z & 0xffff0000u);
    acc = __fmaf_rn(a0, b0, __fmaf_rn(a1, b1, acc));
    a0 = __uint_as_float(a.w << 16); a1 = __uint_as_float(a.w & 0xffff0000u);
    b0 = __uint_as_float(b.w << 16); b1 = __uint_as_float(b.w & 0xffff0000u);
    return __fmaf_rn(a0, b0, __fmaf_rn(a1, b1, acc));
}

// Pure-register uint4 (8x bf16) M=1 BF16 GEMV: 8 warps (256t) per output col, 4x unrolled MLP.
// Zero SMEM staging for W; targets narrow-N high-K projections (hc.down [256,8192], gdn.ba [64,2048]).
extern "C" __global__ void __launch_bounds__(256) qwen4_bf16_gemv_m1_cta256_u4(
    const __nv_bfloat16* __restrict__ x,
    TfBf16Multi parts,
    __nv_bfloat16* __restrict__ out,
    int k, int act_mode) { { const int pg = static_cast<int>(blockIdx.x); if (pg < parts.total_n) { const TfResolvedPart pp = tf_resolve_bf16_part(parts, pg); const char* wb = reinterpret_cast<const char*>(pp.w + static_cast<size_t>(pp.local_col) * k); for (int l = static_cast<int>(threadIdx.x); l * 128 < 2 * k; l += static_cast<int>(blockDim.x)) asm volatile("prefetch.global.L2 [%0];" ::"l"(wb + static_cast<size_t>(l) * 128)); } } TF_PDL_TOP();
    const int gcol = static_cast<int>(blockIdx.x);
    if (gcol >= parts.total_n) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const TfResolvedPart rp = tf_resolve_bf16_part(parts, gcol);
    const uint4* w_row = reinterpret_cast<const uint4*>(rp.w + static_cast<size_t>(rp.local_col) * k);
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    const int k8 = k >> 3;

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    int i = tid;
    for (; i + 768 < k8; i += 1024) {
        const uint4 w0 = tf_ld_cs_u4(w_row + i),       w1 = tf_ld_cs_u4(w_row + i + 256);
        const uint4 w2 = tf_ld_cs_u4(w_row + i + 512), w3 = tf_ld_cs_u4(w_row + i + 768);
        const uint4 x0 = __ldg(xv + i),                x1 = __ldg(xv + i + 256);
        const uint4 x2 = __ldg(xv + i + 512),          x3 = __ldg(xv + i + 768);
        a0 = tf_bf16_dot8_fast(x0, w0, a0);
        a1 = tf_bf16_dot8_fast(x1, w1, a1);
        a2 = tf_bf16_dot8_fast(x2, w2, a2);
        a3 = tf_bf16_dot8_fast(x3, w3, a3);
    }
    float acc = (a0 + a1) + (a2 + a3);
    for (; i < k8; i += 256) {
        acc = tf_bf16_dot8_fast(__ldg(xv + i), tf_ld_cs_u4(w_row + i), acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    __shared__ float sm[8];
    if (lane == 0) sm[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        const float sum = ((sm[0] + sm[1]) + (sm[2] + sm[3])) + ((sm[4] + sm[5]) + (sm[6] + sm[7]));
        __nv_bfloat16* dst = rp.out ? reinterpret_cast<__nv_bfloat16*>(rp.out) : out;
        const int dst_col = (rp.out ? 0 : rp.col_off) + rp.local_col;
        dst[dst_col] = (act_mode == 1) ? __ushort_as_bfloat16(tf_hc_act_s4_from_f32(sum)) : __float2bfloat16_rn(sum);
    }
}

// Pure-register uint4 (8x bf16) M=1 BF16 GEMV: 2 warps (64t) per output col, 4x unrolled MLP.
// Targets medium-N K>=1024 projections (r+g+u+sr [1281,2048], qsa.kvi [1664,2048]) at ~940-1030 GB/s!
extern "C" __global__ void __launch_bounds__(64) qwen4_bf16_gemv_m1_cta64_u4(
    const __nv_bfloat16* __restrict__ x,
    TfBf16Multi parts,
    __nv_bfloat16* __restrict__ out,
    int k, int act_mode) {
    // K = 2048: the column's 4 KiB of weights go straight into registers before the dependency wait (static data),
    // then the dot products run in the loop's own order: the same bits. Other K: an L2 prefetch before the wait.
    const int gcol = static_cast<int>(blockIdx.x);
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int k8 = k >> 3;
    const bool k256 = k8 == 256 && gcol < parts.total_n;
    uint4 wq[4];
    if (gcol < parts.total_n) {
        const TfResolvedPart pp = tf_resolve_bf16_part(parts, gcol);
        if (k256) {
            const uint4* wr0 = reinterpret_cast<const uint4*>(pp.w + static_cast<size_t>(pp.local_col) * k);
#pragma unroll
            for (int j = 0; j < 4; ++j) wq[j] = tf_ld_cs_u4(wr0 + tid + 64 * j);
        } else {
            const char* wb = reinterpret_cast<const char*>(pp.w + static_cast<size_t>(pp.local_col) * k);
            for (int l = tid; l * 128 < 2 * k; l += static_cast<int>(blockDim.x)) asm volatile("prefetch.global.L2 [%0];" ::"l"(wb + static_cast<size_t>(l) * 128));
        }
    }
    TF_PDL_TOP();
    if (gcol >= parts.total_n) return;
    const TfResolvedPart rp = tf_resolve_bf16_part(parts, gcol);
    const uint4* w_row = reinterpret_cast<const uint4*>(rp.w + static_cast<size_t>(rp.local_col) * k);
    const uint4* xv = reinterpret_cast<const uint4*>(x);

    float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
    int i = tid;
    if (k256) {
        const uint4 x0 = __ldg(xv + i),                x1 = __ldg(xv + i + 64);
        const uint4 x2 = __ldg(xv + i + 128),          x3 = __ldg(xv + i + 192);
        a0 = tf_bf16_dot8_fast(x0, wq[0], a0);
        a1 = tf_bf16_dot8_fast(x1, wq[1], a1);
        a2 = tf_bf16_dot8_fast(x2, wq[2], a2);
        a3 = tf_bf16_dot8_fast(x3, wq[3], a3);
        i += 256;
    }
    for (; i + 192 < k8; i += 256) {
        const uint4 w0 = tf_ld_cs_u4(w_row + i),       w1 = tf_ld_cs_u4(w_row + i + 64);
        const uint4 w2 = tf_ld_cs_u4(w_row + i + 128), w3 = tf_ld_cs_u4(w_row + i + 192);
        const uint4 x0 = __ldg(xv + i),                x1 = __ldg(xv + i + 64);
        const uint4 x2 = __ldg(xv + i + 128),          x3 = __ldg(xv + i + 192);
        a0 = tf_bf16_dot8_fast(x0, w0, a0);
        a1 = tf_bf16_dot8_fast(x1, w1, a1);
        a2 = tf_bf16_dot8_fast(x2, w2, a2);
        a3 = tf_bf16_dot8_fast(x3, w3, a3);
    }
    float acc = (a0 + a1) + (a2 + a3);
    for (; i < k8; i += 64) {
        acc = tf_bf16_dot8_fast(__ldg(xv + i), tf_ld_cs_u4(w_row + i), acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    __shared__ float sm[2];
    if (lane == 0) sm[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        const float sum = sm[0] + sm[1];
        __nv_bfloat16* dst = rp.out ? reinterpret_cast<__nv_bfloat16*>(rp.out) : out;
        const int dst_col = (rp.out ? 0 : rp.col_off) + rp.local_col;
        dst[dst_col] = (act_mode == 1) ? __ushort_as_bfloat16(tf_hc_act_s4_from_f32(sum)) : __float2bfloat16_rn(sum);
    }
}

// Pure-register uint4 (8x bf16) M=1 BF16 GEMV: 1 warp per output col (4 cols/CTA, 128t), 4x unrolled.
// Zero SMEM; targets short-K (shared.down [2048,512]) and wide-N (ple.kv [10240,2048])!
extern "C" __global__ void __launch_bounds__(128) qwen4_bf16_gemv_m1_w1_u4(
    const __nv_bfloat16* __restrict__ x,
    TfBf16Multi parts,
    __nv_bfloat16* __restrict__ out,
    int k, int act_mode) {
    // K = 512 (shared.down): the warp's column (1 KiB) goes into registers before the dependency wait; the tail loop
    // below then reads it in its own order: the same bits. Other K: an L2 prefetch before the wait.
    const int gcol = static_cast<int>(blockIdx.x) * 4 + (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int k8 = k >> 3;
    const bool k64 = k8 == 64 && gcol < parts.total_n;
    uint4 wq0 = make_uint4(0u, 0u, 0u, 0u), wq1 = make_uint4(0u, 0u, 0u, 0u);
    if (gcol < parts.total_n) {
        const TfResolvedPart pp = tf_resolve_bf16_part(parts, gcol);
        if (k64) {
            const uint4* wr0 = reinterpret_cast<const uint4*>(pp.w + static_cast<size_t>(pp.local_col) * k);
            wq0 = __ldg(wr0 + lane); wq1 = __ldg(wr0 + lane + 32);
        } else {
            const char* wb = reinterpret_cast<const char*>(pp.w + static_cast<size_t>(pp.local_col) * k);
            for (int l = lane; l * 128 < 2 * k; l += 32) asm volatile("prefetch.global.L2 [%0];" ::"l"(wb + static_cast<size_t>(l) * 128));
        }
    }
    TF_PDL_TOP();
    if (gcol >= parts.total_n) return;
    const TfResolvedPart rp = tf_resolve_bf16_part(parts, gcol);
    const uint4* w_row = reinterpret_cast<const uint4*>(rp.w + static_cast<size_t>(rp.local_col) * k);
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    if (k64) {
        float acc = 0.f + 0.f;
        acc = tf_bf16_dot8_fast(__ldg(xv + lane), wq0, acc);
        acc = tf_bf16_dot8_fast(__ldg(xv + lane + 32), wq1, acc);
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if (lane == 0) {
            __nv_bfloat16* dst = rp.out ? reinterpret_cast<__nv_bfloat16*>(rp.out) : out;
            const int dst_col = (rp.out ? 0 : rp.col_off) + rp.local_col;
            dst[dst_col] = (act_mode == 1) ? __ushort_as_bfloat16(tf_hc_act_s4_from_f32(acc)) : __float2bfloat16_rn(acc);
        }
        return;
    }

    float a0 = 0.f, a1 = 0.f;
    int i = lane;
    for (; i + 96 < k8; i += 128) {
        const uint4 w0 = __ldg(w_row + i),      w1 = __ldg(w_row + i + 32);
        const uint4 w2 = __ldg(w_row + i + 64), w3 = __ldg(w_row + i + 96);
        const uint4 x0 = __ldg(xv + i),         x1 = __ldg(xv + i + 32);
        const uint4 x2 = __ldg(xv + i + 64),    x3 = __ldg(xv + i + 96);
        a0 = tf_bf16_dot8_fast(x0, w0, a0);
        a1 = tf_bf16_dot8_fast(x1, w1, a1);
        a0 = tf_bf16_dot8_fast(x2, w2, a0);
        a1 = tf_bf16_dot8_fast(x3, w3, a1);
    }
    float acc = a0 + a1;
    for (; i < k8; i += 32) {
        acc = tf_bf16_dot8_fast(__ldg(xv + i), __ldg(w_row + i), acc);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
    if (lane == 0) {
        __nv_bfloat16* dst = rp.out ? reinterpret_cast<__nv_bfloat16*>(rp.out) : out;
        const int dst_col = (rp.out ? 0 : rp.col_off) + rp.local_col;
        dst[dst_col] = (act_mode == 1) ? __ushort_as_bfloat16(tf_hc_act_s4_from_f32(acc)) : __float2bfloat16_rn(acc);
    }
}

// Pure-register uint4 BF16 GEMV for M=2..4 narrow-N (N <= 64, e.g. gdn.ba): 1 CTA (128t) per output col.
extern "C" __global__ void __launch_bounds__(128) qwen4_bf16_gemv_m4_cta128(
    const __nv_bfloat16* __restrict__ x,
    TfBf16Multi parts,
    __nv_bfloat16* __restrict__ out,
    int M, int k, int ldo, int act_mode) { TF_PDL_TOP();
    const int gcol = static_cast<int>(blockIdx.x);
    if (gcol >= parts.total_n) return;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const TfResolvedPart rp = tf_resolve_bf16_part(parts, gcol);
    const uint4* w_row = reinterpret_cast<const uint4*>(rp.w + static_cast<size_t>(rp.local_col) * k);
    const int k8 = k >> 3;

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    int i = tid;
    for (; i + 128 < k8; i += 256) {
        const uint4 w0 = __ldg(w_row + i), w1 = __ldg(w_row + i + 128);
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < M) {
                const uint4* xm = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * k);
                acc[m] = tf_bf16_dot8_fast(__ldg(xm + i), w0, acc[m]);
                acc[m] = tf_bf16_dot8_fast(__ldg(xm + i + 128), w1, acc[m]);
            }
        }
    }
    for (; i < k8; i += 128) {
        const uint4 w0 = __ldg(w_row + i);
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if (m < M) {
                const uint4* xm = reinterpret_cast<const uint4*>(x + static_cast<size_t>(m) * k);
                acc[m] = tf_bf16_dot8_fast(__ldg(xm + i), w0, acc[m]);
            }
        }
    }
    __shared__ float sm[4][4];
    #pragma unroll
    for (int m = 0; m < 4; ++m) {
        float v = acc[m];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
        if (lane == 0) sm[warp][m] = v;
    }
    __syncthreads();
    if (tid < M) {
        const float sum = (sm[0][tid] + sm[1][tid]) + (sm[2][tid] + sm[3][tid]);
        __nv_bfloat16* dst = rp.out ? reinterpret_cast<__nv_bfloat16*>(rp.out) : out;
        const int dst_ldo = rp.out ? rp.ldo : ldo;
        const int dst_col = (rp.out ? 0 : rp.col_off) + rp.local_col;
        dst[static_cast<size_t>(tid) * dst_ldo + dst_col] =
            (act_mode == 1) ? __ushort_as_bfloat16(tf_hc_act_s4_from_f32(sum)) : __float2bfloat16_rn(sum);
    }
}

// Single-X-read multi-column BF16 projection for N <= 8 (used for large M prefill where M saturates SMs).
extern "C" __global__ void __launch_bounds__(256) qwen4_bf16_proj_small_n(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ w,
    unsigned short* __restrict__ out,
    int rows, int n, int k, int ldo, int rows_per_cta) { TF_PDL_TOP();
    const int row0 = static_cast<int>(blockIdx.x) * rows_per_cta;
    if (row0 >= rows) return;
    int r_cnt = rows - row0;
    if (r_cnt > rows_per_cta) r_cnt = rows_per_cta;

    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int k8 = k >> 3;

    __shared__ float smem[2][8][8];

    if (n == 4 && r_cnt == 2) {
        const uint4* x0 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row0) * k);
        const uint4* x1 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row0 + 1) * k);
        const uint4* w0 = reinterpret_cast<const uint4*>(w);
        const uint4* w1 = reinterpret_cast<const uint4*>(w + static_cast<size_t>(k));
        const uint4* w2 = reinterpret_cast<const uint4*>(w + static_cast<size_t>(2) * k);
        const uint4* w3 = reinterpret_cast<const uint4*>(w + static_cast<size_t>(3) * k);
        float a00 = 0.f, a01 = 0.f, a02 = 0.f, a03 = 0.f;
        float a10 = 0.f, a11 = 0.f, a12 = 0.f, a13 = 0.f;
        for (int i = tid; i < k8; i += 256) {
            const uint4 xv0 = tf_ld_cs_u4(x0 + i);
            const uint4 xv1 = tf_ld_cs_u4(x1 + i);
            uint4 cw = __ldg(w0 + i);
            a00 = tf_bf16_dot8_fast(xv0, cw, a00); a10 = tf_bf16_dot8_fast(xv1, cw, a10);
            cw = __ldg(w1 + i);
            a01 = tf_bf16_dot8_fast(xv0, cw, a01); a11 = tf_bf16_dot8_fast(xv1, cw, a11);
            cw = __ldg(w2 + i);
            a02 = tf_bf16_dot8_fast(xv0, cw, a02); a12 = tf_bf16_dot8_fast(xv1, cw, a12);
            cw = __ldg(w3 + i);
            a03 = tf_bf16_dot8_fast(xv0, cw, a03); a13 = tf_bf16_dot8_fast(xv1, cw, a13);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            a00 += __shfl_xor_sync(0xffffffffu, a00, off); a10 += __shfl_xor_sync(0xffffffffu, a10, off);
            a01 += __shfl_xor_sync(0xffffffffu, a01, off); a11 += __shfl_xor_sync(0xffffffffu, a11, off);
            a02 += __shfl_xor_sync(0xffffffffu, a02, off); a12 += __shfl_xor_sync(0xffffffffu, a12, off);
            a03 += __shfl_xor_sync(0xffffffffu, a03, off); a13 += __shfl_xor_sync(0xffffffffu, a13, off);
        }
        if (lane == 0) {
            smem[0][0][warp] = a00; smem[0][1][warp] = a01; smem[0][2][warp] = a02; smem[0][3][warp] = a03;
            smem[1][0][warp] = a10; smem[1][1][warp] = a11; smem[1][2][warp] = a12; smem[1][3][warp] = a13;
        }
        __syncthreads();
        if (tid < 8) {
            const int r = tid >> 2, c = tid & 3;
            float total = ((smem[r][c][0] + smem[r][c][1]) + (smem[r][c][2] + smem[r][c][3])) +
                          ((smem[r][c][4] + smem[r][c][5]) + (smem[r][c][6] + smem[r][c][7]));
            out[static_cast<size_t>(row0 + r) * ldo + c] = tf_wo_round(total);
        }
        return;
    }

    if (r_cnt == 1) {
        const uint4* x0 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row0) * k);
        float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
        for (int i = tid; i < k8; i += 256) {
            const uint4 xv = __ldg(x0 + i);
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                if (c < n) {
                    const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w + static_cast<size_t>(c) * k) + i);
                    acc[c] = tf_bf16_dot8_acc(xv, wv, acc[c]);
                }
            }
        }
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c < n) {
                float v = acc[c];
                for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
                if (lane == 0) smem[0][c][warp] = v;
            }
        }
        __syncthreads();
        if (tid < n) {
            float total = smem[0][tid][0] + smem[0][tid][1] + smem[0][tid][2] + smem[0][tid][3] +
                          smem[0][tid][4] + smem[0][tid][5] + smem[0][tid][6] + smem[0][tid][7];
            out[static_cast<size_t>(row0) * ldo + tid] = tf_wo_round(total);
        }
        return;
    }

    const uint4* x0 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row0) * k);
    const uint4* x1 = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row0 + 1) * k);
    float a0[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    float a1[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int i = tid; i < k8; i += 256) {
        const uint4 xv0 = __ldg(x0 + i);
        const uint4 xv1 = __ldg(x1 + i);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c < n) {
                const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w + static_cast<size_t>(c) * k) + i);
                a0[c] = tf_bf16_dot8_acc(xv0, wv, a0[c]);
                a1[c] = tf_bf16_dot8_acc(xv1, wv, a1[c]);
            }
        }
    }
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        if (c < n) {
            float v0 = a0[c], v1 = a1[c];
            for (int off = 16; off > 0; off >>= 1) {
                v0 += __shfl_xor_sync(0xffffffffu, v0, off);
                v1 += __shfl_xor_sync(0xffffffffu, v1, off);
            }
            if (lane == 0) { smem[0][c][warp] = v0; smem[1][c][warp] = v1; }
        }
    }
    __syncthreads();
    if (tid < 2 * n) {
        const int r = tid / n;
        const int c = tid % n;
        float total = smem[r][c][0] + smem[r][c][1] + smem[r][c][2] + smem[r][c][3] +
                      smem[r][c][4] + smem[r][c][5] + smem[r][c][6] + smem[r][c][7];
        out[static_cast<size_t>(row0 + r) * ldo + c] = tf_wo_round(total);
    }
}

// The decode step's staged inputs (token embeddings, PLE rows, lane descriptors) from page-locked mapped host memory
// into device memory with plain loads: no copy-engine round trip before the graph. Segments 16-byte multiples.
struct Qwen4StageCopy {
    unsigned long long src[8];
    unsigned long long dst[8];
    unsigned int len[8];
    int n;
};
extern "C" __global__ void __launch_bounds__(256) qwen4_stage_copy(const __grid_constant__ Qwen4StageCopy p) {
    const int s = int(blockIdx.y);
    if (s >= p.n) return;
    const uint4* src = reinterpret_cast<const uint4*>(p.src[s]);
    uint4* dst = reinterpret_cast<uint4*>(p.dst[s]);
    const unsigned n16 = p.len[s] >> 4;
    for (unsigned i = blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += gridDim.x * blockDim.x) dst[i] = src[i];
}

// Zero-Split-K per-(row, col) Small-N BF16 projection (grid=(rows, n, 1), blk=256).
// 0-bit row-invariant across M=1..512 with ZERO __threadfence / atomicAdd overhead (2.21 us on hc.inject!).
extern "C" __global__ void __launch_bounds__(256) qwen4_bf16_proj_small_n_col(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ w,
    unsigned short* __restrict__ out,
    int rows, int n, int k, int ldo) {
    const int row = static_cast<int>(blockIdx.x);
    const int col = static_cast<int>(blockIdx.y);
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int k8 = k >> 3;
    const uint4* wr = reinterpret_cast<const uint4*>(w + static_cast<size_t>(col) * k);
    // K = 8192 (hc.inject): the column's weights are static, so they load into registers before the dependency wait;
    // the dot products then run in the loop's own order (a0: i, i+512; a1: i+256, i+768): the same bits.
    const bool k1024 = k8 == 1024 && row < rows && col < n;
    uint4 wv[4];
    if (k1024) {
#pragma unroll
        for (int j = 0; j < 4; ++j) wv[j] = __ldg(wr + tid + 256 * j);
    }
    TF_PDL_TOP();
    if (row >= rows || col >= n) return;
    const uint4* xr = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * k);

    float acc;
    if (k1024) {
        float a0 = 0.f, a1 = 0.f;
        a0 = tf_bf16_dot8_acc(__ldg(xr + tid),       wv[0], a0);
        a1 = tf_bf16_dot8_acc(__ldg(xr + tid + 256), wv[1], a1);
        a0 = tf_bf16_dot8_acc(__ldg(xr + tid + 512), wv[2], a0);
        a1 = tf_bf16_dot8_acc(__ldg(xr + tid + 768), wv[3], a1);
        acc = a0 + a1;
    } else {
        float a0 = 0.f, a1 = 0.f;
        int i = tid;
        for (; i + 256 < k8; i += 512) {
            a0 = tf_bf16_dot8_acc(__ldg(xr + i),       __ldg(wr + i),       a0);
            a1 = tf_bf16_dot8_acc(__ldg(xr + i + 256), __ldg(wr + i + 256), a1);
        }
        acc = a0 + a1;
        for (; i < k8; i += 256) {
            acc = tf_bf16_dot8_acc(__ldg(xr + i), __ldg(wr + i), acc);
        }
    }
    for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);

    __shared__ float sm[8];
    if (lane == 0) sm[warp] = acc;
    __syncthreads();
    if (tid == 0) {
        const float tot = ((sm[0] + sm[1]) + (sm[2] + sm[3])) + ((sm[4] + sm[5]) + (sm[6] + sm[7]));
        out[static_cast<size_t>(row) * ldo + col] = tf_wo_round(tot);
    }
}

// Multi-CTA deterministic Split-K Small-N BF16 projection (N <= 8, K % 8 == 0).
// Uses fixed SK independent of M for M <= 128 so Base c=1/c=16 and DFlash2 c=1/c=16 are 0-bit row-invariant
// while spreading K=8192 (hc.inject) across multiple SMs instead of 1 SM!
extern "C" __global__ void __launch_bounds__(128) qwen4_bf16_proj_small_n_sk(
    const unsigned short* __restrict__ x,
    const unsigned short* __restrict__ w,
    unsigned short* __restrict__ out,
    float* __restrict__ part,
    int* __restrict__ counters,
    int rows, int n, int k, int ldo, int sk) { TF_PDL_TOP();
    const int row = static_cast<int>(blockIdx.x);
    const int slice = static_cast<int>(blockIdx.z);
    if (row >= rows) return;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int warp = tid >> 5;
    const int k8 = k >> 3;
    const int i0 = (k8 * slice) / sk;
    const int i1 = (k8 * (slice + 1)) / sk;
    const uint4* xr = reinterpret_cast<const uint4*>(x + static_cast<size_t>(row) * k);

    float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    for (int i = i0 + tid; i < i1; i += 128) {
        const uint4 xv = __ldg(xr + i);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            if (c < n) {
                const uint4 wv = __ldg(reinterpret_cast<const uint4*>(w + static_cast<size_t>(c) * k) + i);
                acc[c] = tf_bf16_dot8_acc(xv, wv, acc[c]);
            }
        }
    }

    __shared__ float sm[8][4];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        if (c < n) {
            float v = acc[c];
            for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
            if (lane == 0) sm[c][warp] = v;
        }
    }
    __syncthreads();

    if (sk == 1) {
        if (tid < n) {
            const float tot = (sm[tid][0] + sm[tid][1]) + (sm[tid][2] + sm[tid][3]);
            out[static_cast<size_t>(row) * ldo + tid] = tf_wo_round(tot);
        }
        return;
    }

    __shared__ int s_last;
    if (tid < n) {
        const float tot = (sm[tid][0] + sm[tid][1]) + (sm[tid][2] + sm[tid][3]);
        part[static_cast<size_t>(row * sk + slice) * 8 + tid] = tot;
    }
    __threadfence();
    __syncthreads();
    if (tid == 0) {
        const int prev = atomicAdd(&counters[row], 1);
        const int last = (prev == sk - 1) ? 1 : 0;
        if (last) atomicExch(&counters[row], 0);
        s_last = last;
    }
    __syncthreads();
    if (!s_last) return;
    if (tid < n) {
        float tot = 0.f;
        for (int s = 0; s < sk; ++s) {
            tot += part[static_cast<size_t>(row * sk + s) * 8 + tid];
        }
        out[static_cast<size_t>(row) * ldo + tid] = tf_wo_round(tot);
    }
}

// ============================================================================
// Tensor Core m16n8k16 Row-Major BF16 GEMM (BK=32 & BK=64, SMEM <= 72 KiB <= 99 KiB sm_86)
// Supports multi-matrix & multi-destination fusion, strided ldo, fused HC act epilogue,
// and single-launch deterministic Split-K (0-bit exact across BK=32 & BK=64 and M=1..128!).
// ============================================================================
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800

__device__ __forceinline__ void tf_st_cg_f4(float4* p, float4 v) {
    asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};\n"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w) : "memory");
}

__device__ __forceinline__ float4 tf_ld_cg_f4(const float4* p) {
    float4 v;
    asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];\n"
                 : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ int tf_swz4(int r, int c) { return c ^ ((r >> 1) & 3); }
__device__ __forceinline__ int tf_swz8(int r, int c) { return c ^ (r & 7); }

template <int BM, int BN, int WM, int WN, int STAGES>
struct TfBf16Tc32Tile {
    static constexpr int BK = 32;
    static constexpr int THREADS = WM * WN * 32;
    static constexpr int MT = BM / WM / 16;
    static constexpr int NT = BN / WN / 8;
    static constexpr int ROW = BK * 2;
    static constexpr int CHUNKS = ROW / 16;
    static constexpr int X = BM * ROW;
    static constexpr int W = BN * ROW;
    static constexpr int STAGE = (X + W + 127) / 128 * 128;
    static constexpr int SMEM_PIPE = STAGES * STAGE;
    static constexpr int SMEM_EPI = BM * BN * 2;
    static constexpr int SMEM = (SMEM_PIPE > SMEM_EPI) ? SMEM_PIPE : SMEM_EPI;
};

static_assert(TfBf16Tc32Tile<16, 16, 1, 2, 4>::SMEM  <= 8192,  "tc32 16x16 <= 8 KiB");
static_assert(TfBf16Tc32Tile<16, 32, 1, 4, 4>::SMEM  <= 12288, "tc32 16x32 <= 12 KiB");
static_assert(TfBf16Tc32Tile<32, 64, 2, 2, 4>::SMEM  <= 24576, "tc32 32x64 <= 24 KiB");
static_assert(TfBf16Tc32Tile<64, 64, 2, 2, 4>::SMEM  <= 32768, "tc32 64x64 <= 32 KiB");
static_assert(TfBf16Tc32Tile<64, 128, 2, 4, 4>::SMEM <= 49152, "tc32 64x128 <= 48 KiB");

template <int BM, int BN, int WM, int WN, int STAGES>
struct TfBf16Tc64Tile {
    static constexpr int BK = 64;
    static constexpr int THREADS = WM * WN * 32;
    static constexpr int MT = BM / WM / 16;
    static constexpr int NT = BN / WN / 8;
    static constexpr int ROW = BK * 2; // 128 bytes = 8 chunks of 16B
    static constexpr int CHUNKS = 8;
    static constexpr int X = BM * ROW;
    static constexpr int W = BN * ROW;
    static constexpr int STAGE = (X + W + 127) / 128 * 128;
    static constexpr int SMEM_PIPE = STAGES * STAGE;
    static constexpr int SMEM_EPI = BM * BN * 2;
    static constexpr int SMEM = (SMEM_PIPE > SMEM_EPI) ? SMEM_PIPE : SMEM_EPI;
};

static_assert(TfBf16Tc64Tile<16,  8, 1, 1, 4>::SMEM  <= 12288, "tc64 16x8 <= 12 KiB");
static_assert(TfBf16Tc64Tile<16, 32, 1, 4, 4>::SMEM  <= 24576, "tc64 16x32 <= 24 KiB");
static_assert(TfBf16Tc64Tile<32, 64, 2, 2, 3>::SMEM  <= 36864, "tc64 32x64 <= 36 KiB");
static_assert(TfBf16Tc64Tile<64, 64, 2, 2, 3>::SMEM  <= 49152, "tc64 64x64 <= 48 KiB");
static_assert(TfBf16Tc64Tile<64, 128, 2, 4, 3>::SMEM <= 73728, "tc64 64x128 <= 72 KiB (<= 99 KiB sm_86)");

template <int BM, int BN, int WM, int WN, int STAGES>
__device__ __forceinline__ void qwen4_bf16_tc32_body(
    const __nv_bfloat16* __restrict__ x,
    TfBf16Multi parts,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ part,
    int* __restrict__ counters,
    int M, int K, int ldo, int SK, int group_m, int act_mode) {
    using namespace qmm_frag;
    using T = TfBf16Tc32Tile<BM, BN, WM, WN, STAGES>;
    extern __shared__ __align__(128) unsigned char buf[];
    __shared__ int s_is_last;

    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int wm = warp / WN, wn = warp % WN;
    const int tile_id = static_cast<int>(blockIdx.x), slice = static_cast<int>(blockIdx.z);
    const int2 at = tile_of(tile_id, M, parts.total_n, BM, BN, group_m);
    const int m0 = at.x, n0 = at.y;
    const int KG = K / 32;
    const int g0 = (KG * slice) / SK, g1 = (KG * (slice + 1)) / SK, per = g1 - g0;

    constexpr int X_ITERS = (BM * T::CHUNKS + T::THREADS - 1) / T::THREADS;
    constexpr int W_ITERS = (BN * T::CHUNKS + T::THREADS - 1) / T::THREADS;
    const __nv_bfloat16* x_ptrs[X_ITERS];
    uint32_t x_smem_off[X_ITERS];
    bool x_valid[X_ITERS];
    #pragma unroll
    for (int u = 0; u < X_ITERS; ++u) {
        const int c = tid + u * T::THREADS;
        if (c < BM * T::CHUNKS) {
            const int r = c / T::CHUNKS, ch = c % T::CHUNKS;
            const int row = min(m0 + r, M - 1);
            x_ptrs[u] = x + static_cast<size_t>(row) * K + ch * 8;
            x_smem_off[u] = r * T::ROW + tf_swz4(r, ch) * 16;
            x_valid[u] = (m0 + r < M);
        }
    }
    const unsigned short* w_ptrs[W_ITERS];
    uint32_t w_smem_off[W_ITERS];
    bool w_valid[W_ITERS];
    #pragma unroll
    for (int u = 0; u < W_ITERS; ++u) {
        const int c = tid + u * T::THREADS;
        if (c < BN * T::CHUNKS) {
            const int r = c / T::CHUNKS, ch = c % T::CHUNKS;
            const int gcol = n0 + r;
            const bool valid = (gcol < parts.total_n);
            const TfResolvedPart rp = valid ? tf_resolve_bf16_part(parts, gcol)
                                            : TfResolvedPart{ parts.p[0].w, nullptr, 0, 0, 0, 0 };
            w_ptrs[u] = rp.w + static_cast<size_t>(rp.local_col) * K + ch * 8;
            w_smem_off[u] = T::X + r * T::ROW + tf_swz4(r, ch) * 16;
            w_valid[u] = valid;
        }
    }

    auto load = [&](int s, int g) {
        unsigned char* p = buf + s * T::STAGE;
        const size_t k_off = static_cast<size_t>(g) * 32;
        #pragma unroll
        for (int u = 0; u < X_ITERS; ++u) {
            if (tid + u * T::THREADS < BM * T::CHUNKS)
                cp16z(p + x_smem_off[u], x_ptrs[u] + k_off, x_valid[u]);
        }
        #pragma unroll
        for (int u = 0; u < W_ITERS; ++u) {
            if (tid + u * T::THREADS < BN * T::CHUNKS)
                cp16z(p + w_smem_off[u], w_ptrs[u] + k_off, w_valid[u]);
        }
    };

    float acc[T::MT][T::NT][4];
    #pragma unroll
    for (int i = 0; i < T::MT; ++i)
        #pragma unroll
        for (int j = 0; j < T::NT; ++j)
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < per) load(s, g0 + s);
        commit();
    }

    const int a_lane_r = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int a_lane_ch = (lane >> 4);
    const int b_lane_r1 = (lane & 7);
    const int b_lane_r2 = ((lane >> 4) * 8) + (lane & 7);
    const int b_lane_ch = (lane >> 3) & 1;

    uint32_t a_reg[2][T::MT][4];
    uint32_t b_reg[2][T::NT][2];

    auto load_frags = [&](int buf_idx, const unsigned char* p, int kt) {
        const unsigned char* pw = p + T::X;
        #pragma unroll
        for (int i = 0; i < T::MT; ++i) {
            const int r = wm * (BM / WM) + i * 16 + a_lane_r;
            ldmatrix4(a_reg[buf_idx][i], p + r * T::ROW + tf_swz4(r, kt * 2 + a_lane_ch) * 16);
        }
        if constexpr ((T::NT & 1) == 0) {
            #pragma unroll
            for (int j = 0; j < T::NT; j += 2) {
                uint32_t b4[4];
                const int rb = wn * (BN / WN) + j * 8 + b_lane_r2;
                ldmatrix4(b4, pw + rb * T::ROW + tf_swz4(rb, kt * 2 + b_lane_ch) * 16);
                b_reg[buf_idx][j][0] = b4[0];     b_reg[buf_idx][j][1] = b4[1];
                b_reg[buf_idx][j + 1][0] = b4[2]; b_reg[buf_idx][j + 1][1] = b4[3];
            }
        } else {
            #pragma unroll
            for (int j = 0; j < T::NT; ++j) {
                const int rb = wn * (BN / WN) + j * 8 + b_lane_r1;
                ldmatrix2(b_reg[buf_idx][j], pw + rb * T::ROW + tf_swz4(rb, kt * 2 + b_lane_ch) * 16);
            }
        }
    };

    if (per > 0) {
        wait<STAGES - 2>();
        __syncthreads();
        load_frags(0, buf, 0);
    }

    for (int it = 0; it < per; ++it) {
        const unsigned char* p = buf + (it % STAGES) * T::STAGE;
        load_frags(1, p, 1);
        #pragma unroll
        for (int i = 0; i < T::MT; ++i)
            #pragma unroll
            for (int j = 0; j < T::NT; ++j)
                mma(acc[i][j], a_reg[0][i], b_reg[0][j][0], b_reg[0][j][1]);

        const int next = it + STAGES - 1;
        if (next < per) load(next % STAGES, g0 + next);
        commit();

        #pragma unroll
        for (int i = 0; i < T::MT; ++i)
            #pragma unroll
            for (int j = 0; j < T::NT; ++j)
                mma(acc[i][j], a_reg[1][i], b_reg[1][j][0], b_reg[1][j][1]);

        if (it + 1 < per) {
            wait<STAGES - 2>();
            __syncthreads();
            load_frags(0, buf + ((it + 1) % STAGES) * T::STAGE, 0);
        }
    }
    wait<0>();

    if (SK > 1) {
        constexpr int PER_SLICE_F4 = T::MT * T::NT * T::THREADS;
        float4* base_tile = reinterpret_cast<float4*>(part) + static_cast<size_t>(tile_id) * SK * PER_SLICE_F4;
        float4* my_dst = base_tile + static_cast<size_t>(slice) * PER_SLICE_F4;
        int idx = 0;
        #pragma unroll
        for (int i = 0; i < T::MT; ++i)
            #pragma unroll
            for (int j = 0; j < T::NT; ++j) {
                tf_st_cg_f4(my_dst + idx * T::THREADS + tid,
                            make_float4(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]));
                ++idx;
            }
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const int prev = atomicAdd(&counters[tile_id], 1);
            const int last = (prev == SK - 1) ? 1 : 0;
            if (last) atomicExch(&counters[tile_id], 0);
            s_is_last = last;
        }
        __syncthreads();
        if (!s_is_last) return;

        idx = 0;
        #pragma unroll
        for (int i = 0; i < T::MT; ++i)
            #pragma unroll
            for (int j = 0; j < T::NT; ++j) {
                float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
                const float4* col_base = base_tile + idx * T::THREADS + tid;
                int s = 0;
                for (; s + 3 < SK; s += 4) {
                    const float4 v0 = tf_ld_cg_f4(col_base + static_cast<size_t>(s + 0) * PER_SLICE_F4);
                    const float4 v1 = tf_ld_cg_f4(col_base + static_cast<size_t>(s + 1) * PER_SLICE_F4);
                    const float4 v2 = tf_ld_cg_f4(col_base + static_cast<size_t>(s + 2) * PER_SLICE_F4);
                    const float4 v3 = tf_ld_cg_f4(col_base + static_cast<size_t>(s + 3) * PER_SLICE_F4);
                    sum.x = (((sum.x + v0.x) + v1.x) + v2.x) + v3.x;
                    sum.y = (((sum.y + v0.y) + v1.y) + v2.y) + v3.y;
                    sum.z = (((sum.z + v0.z) + v1.z) + v2.z) + v3.z;
                    sum.w = (((sum.w + v0.w) + v1.w) + v2.w) + v3.w;
                }
                for (; s < SK; ++s) {
                    const float4 v = tf_ld_cg_f4(col_base + static_cast<size_t>(s) * PER_SLICE_F4);
                    sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
                }
                acc[i][j][0] = sum.x; acc[i][j][1] = sum.y; acc[i][j][2] = sum.z; acc[i][j][3] = sum.w;
                ++idx;
            }
    }

    if constexpr (BM >= 16 && BN >= 32) {
        if ((n0 + BN <= parts.total_n)) {
            const TfResolvedPart rp0 = tf_resolve_bf16_part(parts, n0);
            if (rp0.local_col + BN <= rp0.part_n) {
                __nv_bfloat16* dst = rp0.out ? reinterpret_cast<__nv_bfloat16*>(rp0.out) : out;
                const int dst_ldo = rp0.out ? rp0.ldo : ldo;
                const int base_col = (rp0.out ? 0 : rp0.col_off) + rp0.local_col;
                if ((base_col & 7) == 0 && (dst_ldo & 7) == 0 && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
                    __syncthreads();
                    unsigned short* s_out = reinterpret_cast<unsigned short*>(buf);
                    #pragma unroll
                    for (int i = 0; i < T::MT; ++i)
                        #pragma unroll
                        for (int j = 0; j < T::NT; ++j) {
                            const int lc = wn * (BN / WN) + j * 8 + (lane & 3) * 2;
                            const int lr0 = wm * (BM / WM) + i * 16 + (lane >> 2);
                            if (act_mode == 1) {
                                s_out[lr0 * BN + lc]           = tf_hc_act_s4_from_f32(acc[i][j][0]);
                                s_out[lr0 * BN + lc + 1]       = tf_hc_act_s4_from_f32(acc[i][j][1]);
                                s_out[(lr0 + 8) * BN + lc]     = tf_hc_act_s4_from_f32(acc[i][j][2]);
                                s_out[(lr0 + 8) * BN + lc + 1] = tf_hc_act_s4_from_f32(acc[i][j][3]);
                            } else {
                                *reinterpret_cast<__nv_bfloat162*>(s_out + lr0 * BN + lc) = __floats2bfloat162_rn(acc[i][j][0], acc[i][j][1]);
                                *reinterpret_cast<__nv_bfloat162*>(s_out + (lr0 + 8) * BN + lc) = __floats2bfloat162_rn(acc[i][j][2], acc[i][j][3]);
                            }
                        }
                    __syncthreads();
                    constexpr int VEC_PER_ROW = BN / 8;
                    for (int idx = tid; idx < BM * VEC_PER_ROW; idx += T::THREADS) {
                        const int r = idx / VEC_PER_ROW, v = idx % VEC_PER_ROW, row = m0 + r;
                        if (row < M) {
                            reinterpret_cast<uint4*>(dst + static_cast<size_t>(row) * dst_ldo + base_col)[v] =
                                reinterpret_cast<const uint4*>(s_out + r * BN)[v];
                        }
                    }
                    return;
                }
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < T::MT; ++i)
        #pragma unroll
        for (int j = 0; j < T::NT; ++j) {
            const int gcol = n0 + wn * (BN / WN) + j * 8 + (lane & 3) * 2;
            if (gcol >= parts.total_n) continue;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + wm * (BM / WM) + i * 16 + (lane >> 2) + h * 8;
                if (row >= M) continue;
                tf_store_epi_pair(parts, out, ldo, row, gcol, acc[i][j][2 * h], acc[i][j][2 * h + 1], act_mode);
            }
        }
}

// BK=64 Tensor Core GEMM body (full 128-byte cache lines, 2x fewer barriers, 0-bit exact with BK=32!).
template <int BM, int BN, int WM, int WN, int STAGES>
__device__ __forceinline__ void qwen4_bf16_tc64_body(
    const __nv_bfloat16* __restrict__ x,
    TfBf16Multi parts,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ part,
    int* __restrict__ counters,
    int M, int K, int ldo, int SK, int group_m, int act_mode) {
    using namespace qmm_frag;
    using T = TfBf16Tc64Tile<BM, BN, WM, WN, STAGES>;
    extern __shared__ __align__(128) unsigned char buf[];
    __shared__ int s_is_last;

    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int wm = warp / WN, wn = warp % WN;
    const int tile_id = static_cast<int>(blockIdx.x), slice = static_cast<int>(blockIdx.z);
    const int2 at = tile_of(tile_id, M, parts.total_n, BM, BN, group_m);
    const int m0 = at.x, n0 = at.y;
    const int KG = K >> 6;
    const int g0 = (KG * slice) / SK, g1 = (KG * (slice + 1)) / SK, per = g1 - g0;

    constexpr int X_ITERS = (BM * T::CHUNKS + T::THREADS - 1) / T::THREADS;
    constexpr int W_ITERS = (BN * T::CHUNKS + T::THREADS - 1) / T::THREADS;
    const __nv_bfloat16* x_ptrs[X_ITERS];
    uint32_t x_smem_off[X_ITERS];
    bool x_valid[X_ITERS];
    #pragma unroll
    for (int u = 0; u < X_ITERS; ++u) {
        const int c = tid + u * T::THREADS;
        if (c < BM * T::CHUNKS) {
            const int r = c >> 3, ch = c & 7;
            const int row = min(m0 + r, M - 1);
            x_ptrs[u] = x + static_cast<size_t>(row) * K + ch * 8;
            x_smem_off[u] = r * T::ROW + tf_swz8(r, ch) * 16;
            x_valid[u] = (m0 + r < M);
        }
    }
    const unsigned short* w_ptrs[W_ITERS];
    uint32_t w_smem_off[W_ITERS];
    bool w_valid[W_ITERS];
    #pragma unroll
    for (int u = 0; u < W_ITERS; ++u) {
        const int c = tid + u * T::THREADS;
        if (c < BN * T::CHUNKS) {
            const int r = c >> 3, ch = c & 7;
            const int gcol = n0 + r;
            const bool valid = (gcol < parts.total_n);
            const TfResolvedPart rp = valid ? tf_resolve_bf16_part(parts, gcol)
                                            : TfResolvedPart{ parts.p[0].w, nullptr, 0, 0, 0, 0 };
            w_ptrs[u] = rp.w + static_cast<size_t>(rp.local_col) * K + ch * 8;
            w_smem_off[u] = T::X + r * T::ROW + tf_swz8(r, ch) * 16;
            w_valid[u] = valid;
        }
    }

    auto load = [&](int s, int g) {
        unsigned char* p = buf + s * T::STAGE;
        const size_t k_off = static_cast<size_t>(g) * 64;
        #pragma unroll
        for (int u = 0; u < X_ITERS; ++u) {
            if (tid + u * T::THREADS < BM * T::CHUNKS) {
                if (x_valid[u]) cp16(p + x_smem_off[u], x_ptrs[u] + k_off);
                else if (g == g0) *reinterpret_cast<uint4*>(p + x_smem_off[u]) = make_uint4(0, 0, 0, 0);
            }
        }
        #pragma unroll
        for (int u = 0; u < W_ITERS; ++u) {
            if (tid + u * T::THREADS < BN * T::CHUNKS)
                cp16z(p + w_smem_off[u], w_ptrs[u] + k_off, w_valid[u]);
        }
    };

    float acc[T::MT][T::NT][4];
    #pragma unroll
    for (int i = 0; i < T::MT; ++i)
        #pragma unroll
        for (int j = 0; j < T::NT; ++j)
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][j][e] = 0.f;

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < per) load(s, g0 + s);
        commit();
    }

    const int a_lane_r = (lane & 7) + ((lane >> 3) & 1) * 8;
    const int a_lane_ch = (lane >> 4);
    const int b_lane_r1 = (lane & 7);
    const int b_lane_r2 = ((lane >> 4) * 8) + (lane & 7);
    const int b_lane_ch = (lane >> 3) & 1;

    uint32_t a_reg[2][T::MT][4];
    uint32_t b_reg[2][T::NT][2];

    auto load_frags = [&](int buf_idx, const unsigned char* p, int kt) {
        const unsigned char* pw = p + T::X;
        #pragma unroll
        for (int i = 0; i < T::MT; ++i) {
            const int r = wm * (BM / WM) + i * 16 + a_lane_r;
            ldmatrix4(a_reg[buf_idx][i], p + r * T::ROW + tf_swz8(r, kt * 2 + a_lane_ch) * 16);
        }
        if constexpr ((T::NT & 1) == 0) {
            #pragma unroll
            for (int j = 0; j < T::NT; j += 2) {
                uint32_t b4[4];
                const int rb = wn * (BN / WN) + j * 8 + b_lane_r2;
                ldmatrix4(b4, pw + rb * T::ROW + tf_swz8(rb, kt * 2 + b_lane_ch) * 16);
                b_reg[buf_idx][j][0] = b4[0];     b_reg[buf_idx][j][1] = b4[1];
                b_reg[buf_idx][j + 1][0] = b4[2]; b_reg[buf_idx][j + 1][1] = b4[3];
            }
        } else {
            #pragma unroll
            for (int j = 0; j < T::NT; ++j) {
                const int rb = wn * (BN / WN) + j * 8 + b_lane_r1;
                ldmatrix2(b_reg[buf_idx][j], pw + rb * T::ROW + tf_swz8(rb, kt * 2 + b_lane_ch) * 16);
            }
        }
    };

    if (per > 0) {
        wait<STAGES - 2>();
        if constexpr (T::THREADS > 32) __syncthreads(); else __syncwarp();
        load_frags(0, buf, 0);
    }

    for (int it = 0; it < per; ++it) {
        const unsigned char* p = buf + (it % STAGES) * T::STAGE;
        #pragma unroll
        for (int kt = 0; kt < 3; ++kt) {
            load_frags((kt + 1) & 1, p, kt + 1);
            #pragma unroll
            for (int i = 0; i < T::MT; ++i)
                #pragma unroll
                for (int j = 0; j < T::NT; ++j)
                    mma(acc[i][j], a_reg[kt & 1][i], b_reg[kt & 1][j][0], b_reg[kt & 1][j][1]);
        }

        const int next = it + STAGES - 1;
        if (next < per) load(next % STAGES, g0 + next);
        commit();

        #pragma unroll
        for (int i = 0; i < T::MT; ++i)
            #pragma unroll
            for (int j = 0; j < T::NT; ++j)
                mma(acc[i][j], a_reg[1][i], b_reg[1][j][0], b_reg[1][j][1]);

        if (it + 1 < per) {
            wait<STAGES - 2>();
            if constexpr (T::THREADS > 32) __syncthreads(); else __syncwarp();
            load_frags(0, buf + ((it + 1) % STAGES) * T::STAGE, 0);
        }
    }
    wait<0>();

    if (SK > 1) {
        constexpr int PER_SLICE_F4 = T::MT * T::NT * T::THREADS;
        float4* base_tile = reinterpret_cast<float4*>(part) + static_cast<size_t>(tile_id) * SK * PER_SLICE_F4;
        float4* my_dst = base_tile + static_cast<size_t>(slice) * PER_SLICE_F4;
        int idx = 0;
        #pragma unroll
        for (int i = 0; i < T::MT; ++i)
            #pragma unroll
            for (int j = 0; j < T::NT; ++j) {
                tf_st_cg_f4(my_dst + idx * T::THREADS + tid,
                            make_float4(acc[i][j][0], acc[i][j][1], acc[i][j][2], acc[i][j][3]));
                ++idx;
            }
        __threadfence();
        if constexpr (T::THREADS == 32) {
            __syncwarp();
            int is_last = 0;
            if (lane == 0) {
                const int prev = atomicAdd(&counters[tile_id], 1);
                is_last = (prev == SK - 1) ? 1 : 0;
                if (is_last) atomicExch(&counters[tile_id], 0);
            }
            is_last = __shfl_sync(0xffffffffu, is_last, 0);
            if (!is_last) return;
        } else {
            __syncthreads();
            if (tid == 0) {
                const int prev = atomicAdd(&counters[tile_id], 1);
                const int last = (prev == SK - 1) ? 1 : 0;
                if (last) atomicExch(&counters[tile_id], 0);
                s_is_last = last;
            }
            __syncthreads();
            if (!s_is_last) return;
        }

        idx = 0;
        #pragma unroll
        for (int i = 0; i < T::MT; ++i)
            #pragma unroll
            for (int j = 0; j < T::NT; ++j) {
                float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
                for (int s = 0; s < SK; ++s) {
                    const float4 v = tf_ld_cg_f4(base_tile + static_cast<size_t>(s) * PER_SLICE_F4 + idx * T::THREADS + tid);
                    sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
                }
                acc[i][j][0] = sum.x; acc[i][j][1] = sum.y; acc[i][j][2] = sum.z; acc[i][j][3] = sum.w;
                ++idx;
            }
    }

    if constexpr (BM >= 32) {
        if (act_mode == 0 && (n0 + BN <= parts.total_n)) {
            const TfResolvedPart rp0 = tf_resolve_bf16_part(parts, n0);
            if (rp0.local_col + BN <= rp0.part_n) {
                __nv_bfloat16* dst = rp0.out ? reinterpret_cast<__nv_bfloat16*>(rp0.out) : out;
                const int dst_ldo = rp0.out ? rp0.ldo : ldo;
                const int base_col = (rp0.out ? 0 : rp0.col_off) + rp0.local_col;
                if ((base_col & 7) == 0 && (dst_ldo & 7) == 0 && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
                    __syncthreads();
                    __nv_bfloat16* s_out = reinterpret_cast<__nv_bfloat16*>(buf);
                    #pragma unroll
                    for (int i = 0; i < T::MT; ++i)
                        #pragma unroll
                        for (int j = 0; j < T::NT; ++j) {
                            const int lc = wn * (BN / WN) + j * 8 + (lane & 3) * 2;
                            const int lr0 = wm * (BM / WM) + i * 16 + (lane >> 2);
                            *reinterpret_cast<__nv_bfloat162*>(s_out + lr0 * BN + lc) = __floats2bfloat162_rn(acc[i][j][0], acc[i][j][1]);
                            *reinterpret_cast<__nv_bfloat162*>(s_out + (lr0 + 8) * BN + lc) = __floats2bfloat162_rn(acc[i][j][2], acc[i][j][3]);
                        }
                    __syncthreads();
                    constexpr int VEC_PER_ROW = BN / 8;
                    for (int idx = tid; idx < BM * VEC_PER_ROW; idx += T::THREADS) {
                        const int r = idx / VEC_PER_ROW, v = idx % VEC_PER_ROW, row = m0 + r;
                        if (row < M) {
                            reinterpret_cast<uint4*>(dst + static_cast<size_t>(row) * dst_ldo + base_col)[v] =
                                reinterpret_cast<const uint4*>(s_out + r * BN)[v];
                        }
                    }
                    return;
                }
            }
        }
    }

    #pragma unroll
    for (int i = 0; i < T::MT; ++i)
        #pragma unroll
        for (int j = 0; j < T::NT; ++j) {
            const int gcol = n0 + wn * (BN / WN) + j * 8 + (lane & 3) * 2;
            if (gcol >= parts.total_n) continue;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int row = m0 + wm * (BM / WM) + i * 16 + (lane >> 2) + h * 8;
                if (row >= M) continue;
                tf_store_epi_pair(parts, out, ldo, row, gcol, acc[i][j][2 * h], acc[i][j][2 * h + 1], act_mode);
            }
        }
}

// ============================================================================
// Fused hc_up + hc_mix Tensor Core Kernel (S=4, BK=32 STAGES=4, SMEM <= 48 KiB)
// Eliminates global write+read of up[M, 4*D] and 81 qwen4_hc_mix_vec launches!
// 100% 0-bit exact with tc32/tc64 hc_up + qwen4_hc_mix_vec across M=1..512!
// ============================================================================
template <int BM, int BN_D, int WM, int WN, int STAGES>
__device__ __forceinline__ void qwen4_hc_up_mix_body(
    const __nv_bfloat16* __restrict__ low,
    const unsigned short* __restrict__ w_up,
    const __nv_bfloat16* __restrict__ normed,
    __nv_bfloat16* __restrict__ mixed,
    int M, int D, int K) {
    using namespace qmm_frag;
    constexpr int BN = BN_D * 4;
    constexpr int THREADS = WM * WN * 32;
    constexpr int MT = BM / WM / 16;
    constexpr int ROW = 64;
    constexpr int CHUNKS = 4;
    constexpr int X_B = BM * ROW;
    constexpr int W_B = BN * ROW;
    constexpr int STAGE = (X_B + W_B + 127) / 128 * 128;

    extern __shared__ __align__(128) unsigned char buf[];
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int wm = warp / WN, wn = warp % WN;
    const int ct = D / BN_D;
    const int tile_id = static_cast<int>(blockIdx.x);
    const int m0 = (tile_id / ct) * BM;
    const int d0 = (tile_id % ct) * BN_D;
    const int KG = K >> 5;

    constexpr int X_ITERS = (BM * CHUNKS + THREADS - 1) / THREADS;
    constexpr int W_ITERS = (BN * CHUNKS + THREADS - 1) / THREADS;
    const __nv_bfloat16* x_ptrs[X_ITERS];
    uint32_t x_offs[X_ITERS];
    bool x_v[X_ITERS];
    #pragma unroll
    for (int u = 0; u < X_ITERS; ++u) {
        const int c = tid + u * THREADS;
        if (c < BM * CHUNKS) {
            const int r = c >> 2, ch = c & 3;
            x_ptrs[u] = low + static_cast<size_t>(min(m0 + r, M - 1)) * K + ch * 8;
            x_offs[u] = r * ROW + tf_swz4(r, ch) * 16;
            x_v[u] = (m0 + r < M);
        }
    }
    const unsigned short* w_ptrs[W_ITERS];
    uint32_t w_offs[W_ITERS];
    #pragma unroll
    for (int u = 0; u < W_ITERS; ++u) {
        const int c = tid + u * THREADS;
        if (c < BN * CHUNKS) {
            const int r = c >> 2, ch = c & 3;
            const int w_grp = r >> 5, s_idx = (r >> 3) & 3, d_sub = r & 7;
            const int col = s_idx * D + d0 + w_grp * 8 + d_sub;
            w_ptrs[u] = w_up + static_cast<size_t>(col) * K + ch * 8;
            w_offs[u] = X_B + r * ROW + tf_swz4(r, ch) * 16;
        }
    }

    auto load = [&](int stg, int g) {
        unsigned char* p = buf + stg * STAGE;
        const size_t koff = static_cast<size_t>(g) * 32;
        #pragma unroll
        for (int u = 0; u < X_ITERS; ++u) {
            if (tid + u * THREADS < BM * CHUNKS) {
                if (x_v[u]) cp16(p + x_offs[u], x_ptrs[u] + koff);
                else if (g == 0) *reinterpret_cast<uint4*>(p + x_offs[u]) = make_uint4(0, 0, 0, 0);
            }
        }
        #pragma unroll
        for (int u = 0; u < W_ITERS; ++u) {
            if (tid + u * THREADS < BN * CHUNKS) cp16(p + w_offs[u], w_ptrs[u] + koff);
        }
    };

    float acc[MT][4][4];
    #pragma unroll
    for (int i = 0; i < MT; ++i)
        #pragma unroll
        for (int s = 0; s < 4; ++s)
            #pragma unroll
            for (int e = 0; e < 4; ++e) acc[i][s][e] = 0.f;

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) { if (s < KG) load(s, s); commit(); }

    const int a_r = (lane & 7) + ((lane >> 3) & 1) * 8, a_ch = (lane >> 4);
    const int b_r2 = ((lane >> 4) * 8) + (lane & 7), b_ch = (lane >> 3) & 1;
    uint32_t ar[2][MT][4], br[2][4][2];
    auto lfrags = [&](int bi, const unsigned char* p, int kt) {
        const unsigned char* pw = p + X_B;
        #pragma unroll
        for (int i = 0; i < MT; ++i) {
            const int r = wm * (BM / WM) + i * 16 + a_r;
            ldmatrix4(ar[bi][i], p + r * ROW + tf_swz4(r, kt * 2 + a_ch) * 16);
        }
        #pragma unroll
        for (int s = 0; s < 4; s += 2) {
            uint32_t b4[4];
            const int rb = wn * 32 + s * 8 + b_r2;
            ldmatrix4(b4, pw + rb * ROW + tf_swz4(rb, kt * 2 + b_ch) * 16);
            br[bi][s][0] = b4[0]; br[bi][s][1] = b4[1];
            br[bi][s + 1][0] = b4[2]; br[bi][s + 1][1] = b4[3];
        }
    };

    if (KG > 0) {
        wait<STAGES - 2>();
        if constexpr (THREADS > 32) __syncthreads(); else __syncwarp();
        lfrags(0, buf, 0);
    }
    for (int it = 0; it < KG; ++it) {
        const unsigned char* p = buf + (it % STAGES) * STAGE;
        lfrags(1, p, 1);
        #pragma unroll
        for (int i = 0; i < MT; ++i)
            #pragma unroll
            for (int s = 0; s < 4; ++s) mma(acc[i][s], ar[0][i], br[0][s][0], br[0][s][1]);
        const int nxt = it + STAGES - 1;
        if (nxt < KG) load(nxt % STAGES, nxt);
        commit();
        #pragma unroll
        for (int i = 0; i < MT; ++i)
            #pragma unroll
            for (int s = 0; s < 4; ++s) mma(acc[i][s], ar[1][i], br[1][s][0], br[1][s][1]);
        if (it + 1 < KG) {
            wait<STAGES - 2>();
            if constexpr (THREADS > 32) __syncthreads(); else __syncwarp();
            lfrags(0, buf + ((it + 1) % STAGES) * STAGE, 0);
        }
    }
    wait<0>();

    const int dc = d0 + wn * 8 + (lane & 3) * 2;
    #pragma unroll
    for (int i = 0; i < MT; ++i) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int row = m0 + wm * (BM / WM) + i * 16 + (lane >> 2) + h * 8;
            if (row >= M) continue;
            float t0 = 0.f, t1 = 0.f;
            const size_t nbase = static_cast<size_t>(row) * 4 * D + dc;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float2 nf = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(normed + nbase + static_cast<size_t>(s) * D)));
                const float u0 = tf_glue::rbf(acc[i][s][2 * h]);
                const float u1 = tf_glue::rbf(acc[i][s][2 * h + 1]);
                t0 = __fadd_rn(t0, tf_glue::rbf(__fmul_rn(tf_fast_sig_bf16(u0), nf.x)));
                t1 = __fadd_rn(t1, tf_glue::rbf(__fmul_rn(tf_fast_sig_bf16(u1), nf.y)));
            }
            *reinterpret_cast<__nv_bfloat162*>(mixed + static_cast<size_t>(row) * D + dc) =
                __floats2bfloat162_rn(__fmul_rn(t0, 0.25f), __fmul_rn(t1, 0.25f));
        }
    }
}

// Multi-warp intra-CTA Split-K BK=64 Tensor Core GEMV (BM=16, BN=8, WK=4 warps/CTA = 128 threads).
// Each warp runs its own ZERO-barrier 1-warp cp.async pipeline over its K-slice; SMEM = 36 KiB.
// When SK_INTER == 1: reduces in SMEM with ZERO global Split-K / threadfence / atomics!
// 100% 0-bit exact with tc32_32x64 using SK = WK * SK_INTER!
template <int WK, int STAGES>
__device__ __forceinline__ void qwen4_bf16_tc64_16x8_wk_body(
    const __nv_bfloat16* __restrict__ x,
    TfBf16Multi parts,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ part,
    int* __restrict__ counters,
    int M, int K, int ldo, int SK_INTER, int act_mode) {
    using namespace qmm_frag;
    constexpr int ROW = 128, X_B = 16 * ROW, W_B = 8 * ROW, STAGE = X_B + W_B; // 3072 B
    constexpr int WARP_BUF = STAGES * STAGE;
    extern __shared__ __align__(128) unsigned char all_buf[];
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, wk = tid >> 5;
    unsigned char* buf = all_buf + wk * WARP_BUF;

    const int tile_id = static_cast<int>(blockIdx.x), slice_inter = static_cast<int>(blockIdx.z);
    const int n0 = tile_id * 8;
    const int total_sk = WK * SK_INTER;
    const int my_slice = slice_inter * WK + wk;
    const int KG = K >> 6;
    const int g0 = (KG * my_slice) / total_sk, g1 = (KG * (my_slice + 1)) / total_sk, per = g1 - g0;

    const unsigned short* w_ptrs[2]; uint32_t w_offs[2]; bool w_v[2];
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int c = lane + u * 32;
        const int r = c >> 3, ch = c & 7;
        const int gcol = n0 + r;
        const bool valid = (gcol < parts.total_n);
        const TfResolvedPart rp = valid ? tf_resolve_bf16_part(parts, gcol)
                                        : TfResolvedPart{ parts.p[0].w, nullptr, 0, 0, 0, 0 };
        w_ptrs[u] = rp.w + static_cast<size_t>(rp.local_col) * K + ch * 8;
        w_offs[u] = X_B + r * ROW + tf_swz8(r, ch) * 16;
        w_v[u] = valid;
    }
    const __nv_bfloat16* x_ptrs[4]; uint32_t x_offs[4]; bool x_v[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int c = lane + u * 32;
        const int r = c >> 3, ch = c & 7;
        x_ptrs[u] = x + static_cast<size_t>(min(r, M - 1)) * K + ch * 8;
        x_offs[u] = r * ROW + tf_swz8(r, ch) * 16;
        x_v[u] = (r < M);
    }

    auto load = [&](int s, int g) {
        unsigned char* p = buf + s * STAGE;
        const size_t koff = static_cast<size_t>(g) * 64;
        #pragma unroll
        for (int u = 0; u < 2; ++u) cp16z(p + w_offs[u], w_ptrs[u] + koff, w_v[u]);
        if (x_v[0]) cp16(p + x_offs[0], x_ptrs[0] + koff);
        else if (g == g0) *reinterpret_cast<uint4*>(p + x_offs[0]) = make_uint4(0, 0, 0, 0);
        if (M > 4) {
            if (x_v[1]) cp16(p + x_offs[1], x_ptrs[1] + koff);
            else if (g == g0) *reinterpret_cast<uint4*>(p + x_offs[1]) = make_uint4(0, 0, 0, 0);
        }
        if (M > 8) {
            if (x_v[2]) cp16(p + x_offs[2], x_ptrs[2] + koff);
            else if (g == g0) *reinterpret_cast<uint4*>(p + x_offs[2]) = make_uint4(0, 0, 0, 0);
        }
        if (M > 12) {
            if (x_v[3]) cp16(p + x_offs[3], x_ptrs[3] + koff);
            else if (g == g0) *reinterpret_cast<uint4*>(p + x_offs[3]) = make_uint4(0, 0, 0, 0);
        }
    };

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) { if (s < per) load(s, g0 + s); commit(); }

    const int a_r = (lane & 7) + ((lane >> 3) & 1) * 8, a_ch = (lane >> 4);
    const int b_r1 = (lane & 7), b_ch = (lane >> 3) & 1;
    uint32_t ar[2][4], br[2][2];
    auto lfrags = [&](int bi, const unsigned char* p, int kt) {
        ldmatrix4(ar[bi], p + a_r * ROW + tf_swz8(a_r, kt * 2 + a_ch) * 16);
        ldmatrix2(br[bi], p + X_B + b_r1 * ROW + tf_swz8(b_r1, kt * 2 + b_ch) * 16);
    };

    int stg = 0, nxt_stg = STAGES - 1;
    if (per > 0) { wait<STAGES - 2>(); __syncwarp(); lfrags(0, buf, 0); }
    for (int it = 0; it < per; ++it) {
        const unsigned char* p = buf + stg * STAGE;
        #pragma unroll
        for (int kt = 0; kt < 3; ++kt) {
            lfrags((kt + 1) & 1, p, kt + 1);
            mma(acc, ar[kt & 1], br[kt & 1][0], br[kt & 1][1]);
        }
        const int nxt = it + STAGES - 1;
        if (nxt < per) load(nxt_stg, g0 + nxt);
        commit();
        mma(acc, ar[1], br[1][0], br[1][1]);
        stg = (stg + 1 == STAGES) ? 0 : (stg + 1);
        nxt_stg = (nxt_stg + 1 == STAGES) ? 0 : (nxt_stg + 1);
        if (it + 1 < per) { wait<STAGES - 2>(); __syncwarp(); lfrags(0, buf + stg * STAGE, 0); }
    }
    wait<0>();

    if (SK_INTER == 1) {
        __syncthreads();
        float4* sm = reinterpret_cast<float4*>(all_buf);
        sm[wk * 32 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
        __syncthreads();
        if (wk != 0) return;
        float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
        #pragma unroll
        for (int s = 0; s < WK; ++s) {
            const float4 v = sm[s * 32 + lane];
            sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
        }
        acc[0] = sum.x; acc[1] = sum.y; acc[2] = sum.z; acc[3] = sum.w;
    } else {
        __shared__ int s_last;
        float4* bt = reinterpret_cast<float4*>(part) + static_cast<size_t>(tile_id) * total_sk * 32;
        tf_st_cg_f4(bt + static_cast<size_t>(my_slice) * 32 + lane, make_float4(acc[0], acc[1], acc[2], acc[3]));
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const int prev = atomicAdd(&counters[tile_id], 1);
            const int last = (prev == SK_INTER - 1) ? 1 : 0;
            if (last) atomicExch(&counters[tile_id], 0);
            s_last = last;
        }
        __syncthreads();
        if (!s_last || wk != 0) return;
        float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int s = 0; s < total_sk; ++s) {
            const float4 v = tf_ld_cg_f4(bt + static_cast<size_t>(s) * 32 + lane);
            sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
        }
        acc[0] = sum.x; acc[1] = sum.y; acc[2] = sum.z; acc[3] = sum.w;
    }

    const int gcol = n0 + (lane & 3) * 2;
    if (gcol < parts.total_n) {
        const int r0 = (lane >> 2);
        if (r0 < M) tf_store_epi_pair(parts, out, ldo, r0, gcol, acc[0], acc[1], act_mode);
        if (r0 + 8 < M) tf_store_epi_pair(parts, out, ldo, r0 + 8, gcol, acc[2], acc[3], act_mode);
    }
}

// 4-warp (1 warp per stream s=0..3) fused hc_up + hc_mix for M = 1..16!
// Grid: (D / 8, 1, 1), Block: 128 -> 4x higher occupancy (13.8 warps/SM) with 100% serial K=0..K-1!
// SMEM = 4 * 3072 = 12,288 B (12 KiB). 0-bit exact with hc_up_mix_32x16d and hc_up_mix_64x32d!
template <int STAGES>
__device__ __forceinline__ void qwen4_hc_up_mix_16x8d_s4_body(
    const __nv_bfloat16* __restrict__ low,
    const unsigned short* __restrict__ w_up,
    const __nv_bfloat16* __restrict__ normed,
    __nv_bfloat16* __restrict__ mixed,
    int M, int D, int K) {
    using namespace qmm_frag;
    constexpr int ROW = 64, X_B = 16 * ROW, W_B = 32 * ROW, STAGE = X_B + W_B;
    extern __shared__ __align__(128) unsigned char buf[];
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, s_id = tid >> 5;
    const int d0 = static_cast<int>(blockIdx.x) * 8;
    const int KG = K >> 5;

    const int xr = tid >> 2, xch = tid & 3;
    const bool x_ok = (tid < 64 && xr < M);
    const __nv_bfloat16* x_ptr = x_ok ? (low + static_cast<size_t>(xr) * K + xch * 8) : nullptr;
    const uint32_t x_off = (tid < 64) ? (xr * ROW + tf_swz4(xr, xch) * 16) : 0;

    const int wr = tid >> 2, wch = tid & 3;
    const int ws = wr >> 3, wd = wr & 7;
    const unsigned short* w_ptr = w_up + static_cast<size_t>(ws * D + d0 + wd) * K + wch * 8;
    const uint32_t w_off = X_B + wr * ROW + tf_swz4(wr, wch) * 16;

    auto load = [&](int stg, int g) {
        unsigned char* p = buf + stg * STAGE;
        const size_t koff = static_cast<size_t>(g) * 32;
        cp16(p + w_off, w_ptr + koff);
        if (tid < 64) {
            if (x_ok) cp16(p + x_off, x_ptr + koff);
            else if (g == 0) *reinterpret_cast<uint4*>(p + x_off) = make_uint4(0, 0, 0, 0);
        }
    };

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) { if (s < KG) load(s, s); commit(); }

    const int a_r = (lane & 7) + ((lane >> 3) & 1) * 8, a_ch = (lane >> 4);
    const int b_r1 = (lane & 7), b_ch = (lane >> 3) & 1;
    uint32_t ar[2][4], br[2][2];
    auto lfrags = [&](int bi, const unsigned char* p, int kt) {
        ldmatrix4(ar[bi], p + a_r * ROW + tf_swz4(a_r, kt * 2 + a_ch) * 16);
        const int rb = s_id * 8 + b_r1;
        ldmatrix2(br[bi], p + X_B + rb * ROW + tf_swz4(rb, kt * 2 + b_ch) * 16);
    };

    if (KG > 0) { wait<STAGES - 2>(); __syncthreads(); lfrags(0, buf, 0); }
    for (int it = 0; it < KG; ++it) {
        const unsigned char* p = buf + (it % STAGES) * STAGE;
        lfrags(1, p, 1);
        mma(acc, ar[0], br[0][0], br[0][1]);
        const int nxt = it + STAGES - 1;
        if (nxt < KG) load(nxt % STAGES, nxt);
        commit();
        mma(acc, ar[1], br[1][0], br[1][1]);
        if (it + 1 < KG) { wait<STAGES - 2>(); __syncthreads(); lfrags(0, buf + ((it + 1) % STAGES) * STAGE, 0); }
    }
    wait<0>();

    const int dc = d0 + (lane & 3) * 2;
    const int r0 = (lane >> 2);
    float term[4] = {0.f, 0.f, 0.f, 0.f};
    if (r0 < M) {
        const float2 nf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(normed + (static_cast<size_t>(r0) * 4 + s_id) * D + dc));
        term[0] = tf_glue::rbf(__fmul_rn(tf_fast_sig_bf16(tf_glue::rbf(acc[0])), nf.x));
        term[1] = tf_glue::rbf(__fmul_rn(tf_fast_sig_bf16(tf_glue::rbf(acc[1])), nf.y));
    }
    if (r0 + 8 < M) {
        const float2 nf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(normed + (static_cast<size_t>(r0 + 8) * 4 + s_id) * D + dc));
        term[2] = tf_glue::rbf(__fmul_rn(tf_fast_sig_bf16(tf_glue::rbf(acc[2])), nf.x));
        term[3] = tf_glue::rbf(__fmul_rn(tf_fast_sig_bf16(tf_glue::rbf(acc[3])), nf.y));
    }
    __syncthreads();
    float4* sm = reinterpret_cast<float4*>(buf);
    sm[s_id * 32 + lane] = make_float4(term[0], term[1], term[2], term[3]);
    __syncthreads();
    if (s_id != 0) return;

    float4 sum = sm[lane];
    #pragma unroll
    for (int s = 1; s < 4; ++s) {
        const float4 v = sm[s * 32 + lane];
        sum.x = __fadd_rn(sum.x, v.x); sum.y = __fadd_rn(sum.y, v.y);
        sum.z = __fadd_rn(sum.z, v.z); sum.w = __fadd_rn(sum.w, v.w);
    }
    if (r0 < M) {
        *reinterpret_cast<__nv_bfloat162*>(mixed + static_cast<size_t>(r0) * D + dc) =
            __floats2bfloat162_rn(__fmul_rn(sum.x, 0.25f), __fmul_rn(sum.y, 0.25f));
    }
    if (r0 + 8 < M) {
        *reinterpret_cast<__nv_bfloat162*>(mixed + static_cast<size_t>(r0 + 8) * D + dc) =
            __floats2bfloat162_rn(__fmul_rn(sum.z, 0.25f), __fmul_rn(sum.w, 0.25f));
    }
}

// BK=64 zero-sync-in-K-loop hc_up_mix for M=1..16, K=256 (16 KiB SMEM, 128B full cache lines, 0-bit exact!).
__device__ __forceinline__ void qwen4_hc_up_mix_16x8d_k64_body(
    const __nv_bfloat16* __restrict__ low,
    const unsigned short* __restrict__ w_up,
    const __nv_bfloat16* __restrict__ normed,
    __nv_bfloat16* __restrict__ mixed,
    int M, int D) {
    using namespace qmm_frag;
    extern __shared__ __align__(128) unsigned char buf[];
    constexpr int ROW = 128, X_STAGE = 16 * ROW, W_STAGE = 8 * ROW;
    unsigned char* s_x = buf;
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, s_id = tid >> 5;
    unsigned char* s_w = buf + 8192 + s_id * (2 * W_STAGE);
    const int d0 = static_cast<int>(blockIdx.x) * 8;

    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int r = tid >> 3, ch = tid & 7;
        unsigned char* dst = s_x + g * X_STAGE + r * ROW + tf_swz8(r, ch) * 16;
        if (r < M) cp16(dst, low + static_cast<size_t>(r) * 256 + g * 64 + ch * 8);
        else *reinterpret_cast<uint4*>(dst) = make_uint4(0, 0, 0, 0);
    }

    const unsigned short* w_ptr0 = w_up + static_cast<size_t>(s_id * D + d0 + (lane >> 3)) * 256 + (lane & 7) * 8;
    const unsigned short* w_ptr1 = w_up + static_cast<size_t>(s_id * D + d0 + 4 + (lane >> 3)) * 256 + (lane & 7) * 8;
    const uint32_t w_off0 = (lane >> 3) * ROW + tf_swz8(lane >> 3, lane & 7) * 16;
    const uint32_t w_off1 = (4 + (lane >> 3)) * ROW + tf_swz8(4 + (lane >> 3), lane & 7) * 16;

    auto load_w = [&](int stg, int g) {
        unsigned char* pw = s_w + stg * W_STAGE;
        cp16(pw + w_off0, w_ptr0 + g * 64);
        cp16(pw + w_off1, w_ptr1 + g * 64);
    };
    load_w(0, 0);
    commit();
    load_w(1, 1);
    commit();

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    const int a_r = (lane & 7) + ((lane >> 3) & 1) * 8, a_ch = (lane >> 4);
    const int b_r1 = (lane & 7), b_ch = (lane >> 3) & 1;

    wait<1>();
    __syncthreads();

    uint32_t ar[2][4], br[2][2];
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        if (g > 0) {
            if (g < 3) wait<1>(); else wait<0>();
            __syncwarp();
        }
        const unsigned char* px = s_x + g * X_STAGE;
        const unsigned char* pw = s_w + (g & 1) * W_STAGE;
        ldmatrix4(ar[0], px + a_r * ROW + tf_swz8(a_r, a_ch) * 16);
        ldmatrix2(br[0], pw + b_r1 * ROW + tf_swz8(b_r1, b_ch) * 16);
        #pragma unroll
        for (int kt = 0; kt < 3; ++kt) {
            ldmatrix4(ar[(kt + 1) & 1], px + a_r * ROW + tf_swz8(a_r, (kt + 1) * 2 + a_ch) * 16);
            ldmatrix2(br[(kt + 1) & 1], pw + b_r1 * ROW + tf_swz8(b_r1, (kt + 1) * 2 + b_ch) * 16);
            mma(acc, ar[kt & 1], br[kt & 1][0], br[kt & 1][1]);
        }
        if (g + 2 < 4) {
            __syncwarp();
            load_w((g + 2) & 1, g + 2);
            commit();
        }
        mma(acc, ar[1], br[1][0], br[1][1]);
    }

    const int dc = d0 + (lane & 3) * 2;
    const int r0 = (lane >> 2);
    float term[4] = {0.f, 0.f, 0.f, 0.f};
    if (r0 < M) {
        const float2 nf = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(normed + (static_cast<size_t>(r0) * 4 + s_id) * D + dc)));
        term[0] = tf_glue::rbf(__fmul_rn(tf_fast_sig_bf16(tf_glue::rbf(acc[0])), nf.x));
        term[1] = tf_glue::rbf(__fmul_rn(tf_fast_sig_bf16(tf_glue::rbf(acc[1])), nf.y));
    }
    if (r0 + 8 < M) {
        const float2 nf = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(normed + (static_cast<size_t>(r0 + 8) * 4 + s_id) * D + dc)));
        term[2] = tf_glue::rbf(__fmul_rn(tf_fast_sig_bf16(tf_glue::rbf(acc[2])), nf.x));
        term[3] = tf_glue::rbf(__fmul_rn(tf_fast_sig_bf16(tf_glue::rbf(acc[3])), nf.y));
    }
    __syncthreads();
    float4* sm = reinterpret_cast<float4*>(buf);
    sm[s_id * 32 + lane] = make_float4(term[0], term[1], term[2], term[3]);
    __syncthreads();
    if (s_id != 0) return;

    float4 sum = sm[lane];
    #pragma unroll
    for (int s = 1; s < 4; ++s) {
        const float4 v = sm[s * 32 + lane];
        sum.x = __fadd_rn(sum.x, v.x); sum.y = __fadd_rn(sum.y, v.y);
        sum.z = __fadd_rn(sum.z, v.z); sum.w = __fadd_rn(sum.w, v.w);
    }
    if (r0 < M) {
        *reinterpret_cast<__nv_bfloat162*>(mixed + static_cast<size_t>(r0) * D + dc) =
            __floats2bfloat162_rn(__fmul_rn(sum.x, 0.25f), __fmul_rn(sum.y, 0.25f));
    }
    if (r0 + 8 < M) {
        *reinterpret_cast<__nv_bfloat162*>(mixed + static_cast<size_t>(r0 + 8) * D + dc) =
            __floats2bfloat162_rn(__fmul_rn(sum.z, 0.25f), __fmul_rn(sum.w, 0.25f));
    }
}

// Transposed BK=64 Tensor Core Small-M: A = W[16, 64] (4x cp16/warp, 128B cache lines), B = X[BM_MAX, 64].
// 4 warps/CTA intra-CTA Split-K; 100% 0-bit identical across M = 1..16 (and 0-bit exact with tc64_16x8_wk4!).
// BM_MAX=8 uses 36 KiB SMEM (M<=8); BM_MAX=16 uses 48 KiB SMEM (M=9..16, <= 99 KiB sm_86).
template <int WK, int STAGES, int BM_MAX>
__device__ __forceinline__ void qwen4_bf16_tc64_w16_wk_body(
    const __nv_bfloat16* __restrict__ x,
    TfBf16Multi parts,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ part,
    int* __restrict__ counters,
    int M, int K, int ldo, int SK_INTER, int act_mode) {
    using namespace qmm_frag;
    static_assert(BM_MAX == 8 || BM_MAX == 16, "BM_MAX");
    constexpr int NT_M = BM_MAX / 8;
    constexpr int ROW = 128;
    constexpr int W_B = 16 * ROW;
    constexpr int X_B = BM_MAX * ROW;
    constexpr int STAGE = W_B + X_B;
    constexpr int WARP_BUF = STAGES * STAGE;

    extern __shared__ __align__(128) unsigned char all_buf[];
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, wk = tid >> 5;
    unsigned char* buf = all_buf + wk * WARP_BUF;

    const int tile_id = static_cast<int>(blockIdx.x), slice_inter = static_cast<int>(blockIdx.z);
    const int n0 = tile_id * 16;
    const int total_sk = WK * SK_INTER;
    const int my_slice = slice_inter * WK + wk;
    const int KG = K >> 6;
    const int g0 = (KG * my_slice) / total_sk, g1 = (KG * (my_slice + 1)) / total_sk, per = g1 - g0;

    const unsigned short* w_ptrs[4]; uint32_t w_offs[4]; bool w_v[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int c = lane + u * 32;
        const int r = c >> 3, ch = c & 7;
        const int gcol = n0 + r;
        const bool valid = (gcol < parts.total_n);
        const TfResolvedPart rp = valid ? tf_resolve_bf16_part(parts, gcol)
                                        : TfResolvedPart{ parts.p[0].w, nullptr, 0, 0, 0, 0 };
        w_ptrs[u] = rp.w + static_cast<size_t>(rp.local_col) * K + ch * 8;
        w_offs[u] = r * ROW + tf_swz8(r, ch) * 16;
        w_v[u] = valid;
    }

    constexpr int X_ITERS = (BM_MAX * 8) / 32;
    const __nv_bfloat16* x_ptrs[X_ITERS]; uint32_t x_offs[X_ITERS]; bool x_v[X_ITERS];
    #pragma unroll
    for (int u = 0; u < X_ITERS; ++u) {
        const int c = lane + u * 32;
        const int r = c >> 3, ch = c & 7;
        x_ptrs[u] = x + static_cast<size_t>(min(r, M - 1)) * K + ch * 8;
        x_offs[u] = W_B + r * ROW + tf_swz8(r, ch) * 16;
        x_v[u] = (r < M);
    }

    auto load = [&](int s, int g) {
        unsigned char* p = buf + s * STAGE;
        const size_t koff = static_cast<size_t>(g) * 64;
        #pragma unroll
        for (int u = 0; u < 4; ++u) cp16z(p + w_offs[u], w_ptrs[u] + koff, w_v[u]);
        if (x_v[0]) cp16(p + x_offs[0], x_ptrs[0] + koff);
        else if (g == g0) *reinterpret_cast<uint4*>(p + x_offs[0]) = make_uint4(0, 0, 0, 0);
        if (M > 4) {
            if (x_v[1]) cp16(p + x_offs[1], x_ptrs[1] + koff);
            else if (g == g0) *reinterpret_cast<uint4*>(p + x_offs[1]) = make_uint4(0, 0, 0, 0);
        } else if (g == g0) {
            *reinterpret_cast<uint4*>(p + x_offs[1]) = make_uint4(0, 0, 0, 0);
        }
        if constexpr (BM_MAX == 16) {
            if (M > 8) {
                if (x_v[2]) cp16(p + x_offs[2], x_ptrs[2] + koff);
                else if (g == g0) *reinterpret_cast<uint4*>(p + x_offs[2]) = make_uint4(0, 0, 0, 0);
            } else if (g == g0) {
                *reinterpret_cast<uint4*>(p + x_offs[2]) = make_uint4(0, 0, 0, 0);
            }
            if (M > 12) {
                if (x_v[3]) cp16(p + x_offs[3], x_ptrs[3] + koff);
                else if (g == g0) *reinterpret_cast<uint4*>(p + x_offs[3]) = make_uint4(0, 0, 0, 0);
            } else if (g == g0) {
                *reinterpret_cast<uint4*>(p + x_offs[3]) = make_uint4(0, 0, 0, 0);
            }
        }
    };

    float acc[NT_M][4];
    #pragma unroll
    for (int j = 0; j < NT_M; ++j) acc[j][0] = acc[j][1] = acc[j][2] = acc[j][3] = 0.f;

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) { if (s < per) load(s, g0 + s); commit(); }

    const int a_r = (lane & 7) + ((lane >> 3) & 1) * 8, a_ch = (lane >> 4);
    const int b_r1 = (lane & 7), b_r2 = ((lane >> 4) * 8) + (lane & 7), b_ch = (lane >> 3) & 1;
    uint32_t ar[2][4], br[2][NT_M][2];
    auto lfrags = [&](int bi, const unsigned char* p, int kt) {
        ldmatrix4(ar[bi], p + a_r * ROW + tf_swz8(a_r, kt * 2 + a_ch) * 16);
        if constexpr (NT_M == 2) {
            uint32_t b4[4];
            ldmatrix4(b4, p + W_B + b_r2 * ROW + tf_swz8(b_r2, kt * 2 + b_ch) * 16);
            br[bi][0][0] = b4[0]; br[bi][0][1] = b4[1];
            br[bi][1][0] = b4[2]; br[bi][1][1] = b4[3];
        } else {
            ldmatrix2(br[bi][0], p + W_B + b_r1 * ROW + tf_swz8(b_r1, kt * 2 + b_ch) * 16);
        }
    };

    int stg = 0, nxt_stg = STAGES - 1;
    if (per > 0) { wait<STAGES - 2>(); __syncwarp(); lfrags(0, buf, 0); }
    for (int it = 0; it < per; ++it) {
        const unsigned char* p = buf + stg * STAGE;
        #pragma unroll
        for (int kt = 0; kt < 3; ++kt) {
            lfrags((kt + 1) & 1, p, kt + 1);
            #pragma unroll
            for (int j = 0; j < NT_M; ++j)
                mma(acc[j], ar[kt & 1], br[kt & 1][j][0], br[kt & 1][j][1]);
        }
        const int nxt = it + STAGES - 1;
        if (nxt < per) load(nxt_stg, g0 + nxt);
        commit();
        #pragma unroll
        for (int j = 0; j < NT_M; ++j)
            mma(acc[j], ar[1], br[1][j][0], br[1][j][1]);
        stg = (stg + 1 == STAGES) ? 0 : (stg + 1);
        nxt_stg = (nxt_stg + 1 == STAGES) ? 0 : (nxt_stg + 1);
        if (it + 1 < per) { wait<STAGES - 2>(); __syncwarp(); lfrags(0, buf + stg * STAGE, 0); }
    }
    wait<0>();

    if (SK_INTER == 1) {
        if constexpr (WK == 4) {
            __syncthreads();
            constexpr int TILE_ELEMS = BM_MAX * 16;
            float* s_part = reinterpret_cast<float*>(all_buf);
            const int n_lo = lane >> 2;
            #pragma unroll
            for (int j = 0; j < NT_M; ++j) {
                const int m_lo = j * 8 + (lane & 3) * 2;
                s_part[wk * TILE_ELEMS + m_lo * 16 + n_lo]           = acc[j][0];
                s_part[wk * TILE_ELEMS + (m_lo + 1) * 16 + n_lo]     = acc[j][1];
                s_part[wk * TILE_ELEMS + m_lo * 16 + n_lo + 8]       = acc[j][2];
                s_part[wk * TILE_ELEMS + (m_lo + 1) * 16 + n_lo + 8] = acc[j][3];
            }
            __syncthreads();
            bool can_vec_store = false;
            __nv_bfloat16* vec_dst = nullptr;
            int vec_ldo = 0;
            int vec_base_col = 0;
            if (act_mode == 0 && n0 + 16 <= parts.total_n) {
                const TfResolvedPart rp0 = tf_resolve_bf16_part(parts, n0);
                if (rp0.local_col + 16 <= rp0.part_n) {
                    __nv_bfloat16* dst = rp0.out ? reinterpret_cast<__nv_bfloat16*>(rp0.out) : out;
                    const int dst_ldo = rp0.out ? rp0.ldo : ldo;
                    const int base_col = (rp0.out ? 0 : rp0.col_off) + rp0.local_col;
                    if ((base_col & 7) == 0 && (dst_ldo & 7) == 0 && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
                        can_vec_store = true;
                        vec_dst = dst;
                        vec_ldo = dst_ldo;
                        vec_base_col = base_col;
                    }
                }
            }
            constexpr int TOTAL_PAIRS = BM_MAX * 8;
            if (can_vec_store) {
                __nv_bfloat16* s_out = reinterpret_cast<__nv_bfloat16*>(all_buf + 4 * TILE_ELEMS * sizeof(float));
                if (tid < TOTAL_PAIRS) {
                    const int r = tid >> 3, c2 = (tid & 7) * 2;
                    // Exact serial order 0->1->2->3 for 0-bit parity with original WK reduction.
                    const float v0 = ((s_part[0 * TILE_ELEMS + r * 16 + c2] + s_part[1 * TILE_ELEMS + r * 16 + c2]) +
                                       s_part[2 * TILE_ELEMS + r * 16 + c2]) + s_part[3 * TILE_ELEMS + r * 16 + c2];
                    const float v1 = ((s_part[0 * TILE_ELEMS + r * 16 + c2 + 1] + s_part[1 * TILE_ELEMS + r * 16 + c2 + 1]) +
                                       s_part[2 * TILE_ELEMS + r * 16 + c2 + 1]) + s_part[3 * TILE_ELEMS + r * 16 + c2 + 1];
                    *reinterpret_cast<__nv_bfloat162*>(s_out + r * 16 + c2) = __floats2bfloat162_rn(v0, v1);
                }
                __syncthreads();
                if (tid < BM_MAX * 2) {
                    const int rr = tid >> 1, vv = tid & 1;
                    if (rr < M) {
                        reinterpret_cast<uint4*>(vec_dst + static_cast<size_t>(rr) * vec_ldo + vec_base_col)[vv] =
                            reinterpret_cast<const uint4*>(s_out + rr * 16)[vv];
                    }
                }
                return;
            }
            if (tid < TOTAL_PAIRS) {
                const int r = tid >> 3, c2 = (tid & 7) * 2;
                // Exact serial order 0->1->2->3 for 0-bit parity with original WK reduction.
                const float v0 = ((s_part[0 * TILE_ELEMS + r * 16 + c2] + s_part[1 * TILE_ELEMS + r * 16 + c2]) +
                                   s_part[2 * TILE_ELEMS + r * 16 + c2]) + s_part[3 * TILE_ELEMS + r * 16 + c2];
                const float v1 = ((s_part[0 * TILE_ELEMS + r * 16 + c2 + 1] + s_part[1 * TILE_ELEMS + r * 16 + c2 + 1]) +
                                   s_part[2 * TILE_ELEMS + r * 16 + c2 + 1]) + s_part[3 * TILE_ELEMS + r * 16 + c2 + 1];
                const int gcol = n0 + c2;
                if (r < M && gcol < parts.total_n) tf_store_epi_pair(parts, out, ldo, r, gcol, v0, v1, act_mode);
            }
            return;
        }
    } else {
        __shared__ int s_last;
        constexpr int PER_SLICE_F4 = NT_M * 32;
        float4* base_tile = reinterpret_cast<float4*>(part) + static_cast<size_t>(tile_id) * total_sk * PER_SLICE_F4;
        float4* my_dst = base_tile + static_cast<size_t>(my_slice) * PER_SLICE_F4;
        #pragma unroll
        for (int j = 0; j < NT_M; ++j)
            tf_st_cg_f4(my_dst + j * 32 + lane, make_float4(acc[j][0], acc[j][1], acc[j][2], acc[j][3]));
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const int prev = atomicAdd(&counters[tile_id], 1);
            const int last = (prev == SK_INTER - 1) ? 1 : 0;
            if (last) atomicExch(&counters[tile_id], 0);
            s_last = last;
        }
        __syncthreads();
        if (!s_last || wk != 0) return;
        #pragma unroll
        for (int j = 0; j < NT_M; ++j) {
            float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
            for (int s = 0; s < total_sk; ++s) {
                const float4 v = tf_ld_cg_f4(base_tile + static_cast<size_t>(s) * PER_SLICE_F4 + j * 32 + lane);
                sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
            }
            acc[j][0] = sum.x; acc[j][1] = sum.y; acc[j][2] = sum.z; acc[j][3] = sum.w;
        }
    }

    __syncwarp();
    float* s_out = reinterpret_cast<float*>(all_buf);
    const int n_lo = lane >> 2;
    #pragma unroll
    for (int j = 0; j < NT_M; ++j) {
        const int m_lo = j * 8 + (lane & 3) * 2;
        s_out[m_lo * 16 + n_lo]           = acc[j][0];
        s_out[(m_lo + 1) * 16 + n_lo]     = acc[j][1];
        s_out[m_lo * 16 + n_lo + 8]       = acc[j][2];
        s_out[(m_lo + 1) * 16 + n_lo + 8] = acc[j][3];
    }
    __syncwarp();
    for (int idx = lane; idx < M * 8; idx += 32) {
        const int r = idx >> 3, c2 = (idx & 7) * 2, gcol = n0 + c2;
        if (gcol < parts.total_n)
            tf_store_epi_pair(parts, out, ldo, r, gcol, s_out[r * 16 + c2], s_out[r * 16 + c2 + 1], act_mode);
    }
}

// BK=64 32x32 Tensor Core GEMM (24 KiB SMEM, 128 threads, coalesced SMEM-staged per-part uint4 epilogue).
// Ideal for fused multi-part projections (r+g+u+sr, qsa.kvi) at M=65..128 with SK=1 and narrow gdn.ba at M=17..128!
__device__ __forceinline__ void qwen4_bf16_tc64_32x32_body(
    const __nv_bfloat16* __restrict__ x,
    TfBf16Multi parts,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ part,
    int* __restrict__ counters,
    int M, int K, int ldo, int SK, int group_m, int act_mode) {
    using namespace qmm_frag;
    constexpr int BM = 32, BN = 32, WM = 2, WN = 2, STAGES = 3;
    using T = TfBf16Tc64Tile<BM, BN, WM, WN, STAGES>;
    extern __shared__ __align__(128) unsigned char buf[];
    __shared__ int s_is_last;

    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int wm = warp / WN, wn = warp % WN;
    const int tile_id = static_cast<int>(blockIdx.x), slice = static_cast<int>(blockIdx.z);
    const int2 at = tile_of(tile_id, M, parts.total_n, BM, BN, group_m);
    const int m0 = at.x, n0 = at.y;
    const int KG = K >> 6;
    const int g0 = (KG * slice) / SK, g1 = (KG * (slice + 1)) / SK, per = g1 - g0;

    constexpr int X_ITERS = (BM * T::CHUNKS + T::THREADS - 1) / T::THREADS;
    constexpr int W_ITERS = (BN * T::CHUNKS + T::THREADS - 1) / T::THREADS;
    const __nv_bfloat16* x_ptrs[X_ITERS]; uint32_t x_smem_off[X_ITERS]; bool x_valid[X_ITERS];
    #pragma unroll
    for (int u = 0; u < X_ITERS; ++u) {
        const int c = tid + u * T::THREADS;
        const int r = c >> 3, ch = c & 7;
        x_ptrs[u] = x + static_cast<size_t>(min(m0 + r, M - 1)) * K + ch * 8;
        x_smem_off[u] = r * T::ROW + tf_swz8(r, ch) * 16;
        x_valid[u] = (m0 + r < M);
    }
    const unsigned short* w_ptrs[W_ITERS]; uint32_t w_smem_off[W_ITERS]; bool w_valid[W_ITERS];
    #pragma unroll
    for (int u = 0; u < W_ITERS; ++u) {
        const int c = tid + u * T::THREADS;
        const int r = c >> 3, ch = c & 7;
        const int gcol = n0 + r;
        const bool valid = (gcol < parts.total_n);
        const TfResolvedPart rp = valid ? tf_resolve_bf16_part(parts, gcol)
                                        : TfResolvedPart{ parts.p[0].w, nullptr, 0, 0, 0, 0 };
        w_ptrs[u] = rp.w + static_cast<size_t>(rp.local_col) * K + ch * 8;
        w_smem_off[u] = T::X + r * T::ROW + tf_swz8(r, ch) * 16;
        w_valid[u] = valid;
    }

    auto load = [&](int s, int g) {
        unsigned char* p = buf + s * T::STAGE;
        const size_t k_off = static_cast<size_t>(g) * 64;
        #pragma unroll
        for (int u = 0; u < X_ITERS; ++u) {
            if (x_valid[u]) cp16(p + x_smem_off[u], x_ptrs[u] + k_off);
            else if (g == g0) *reinterpret_cast<uint4*>(p + x_smem_off[u]) = make_uint4(0, 0, 0, 0);
        }
        #pragma unroll
        for (int u = 0; u < W_ITERS; ++u) cp16z(p + w_smem_off[u], w_ptrs[u] + k_off, w_valid[u]);
    };

    float acc[2][4];
    acc[0][0] = acc[0][1] = acc[0][2] = acc[0][3] = 0.f;
    acc[1][0] = acc[1][1] = acc[1][2] = acc[1][3] = 0.f;

    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) { if (s < per) load(s, g0 + s); commit(); }

    const int a_lane_r = (lane & 7) + ((lane >> 3) & 1) * 8, a_lane_ch = (lane >> 4);
    const int b_lane_r2 = ((lane >> 4) * 8) + (lane & 7), b_lane_ch = (lane >> 3) & 1;
    uint32_t a_reg[2][4], b_reg[2][2][2];
    auto load_frags = [&](int bi, const unsigned char* p, int kt) {
        const unsigned char* pw = p + T::X;
        const int r = wm * 16 + a_lane_r;
        ldmatrix4(a_reg[bi], p + r * T::ROW + tf_swz8(r, kt * 2 + a_lane_ch) * 16);
        uint32_t b4[4];
        const int rb = wn * 16 + b_lane_r2;
        ldmatrix4(b4, pw + rb * T::ROW + tf_swz8(rb, kt * 2 + b_lane_ch) * 16);
        b_reg[bi][0][0] = b4[0]; b_reg[bi][0][1] = b4[1];
        b_reg[bi][1][0] = b4[2]; b_reg[bi][1][1] = b4[3];
    };

    int stg = 0, nxt_stg = STAGES - 1;
    if (per > 0) { wait<STAGES - 2>(); __syncthreads(); load_frags(0, buf, 0); }
    for (int it = 0; it < per; ++it) {
        const unsigned char* p = buf + stg * T::STAGE;
        #pragma unroll
        for (int kt = 0; kt < 3; ++kt) {
            load_frags((kt + 1) & 1, p, kt + 1);
            mma(acc[0], a_reg[kt & 1], b_reg[kt & 1][0][0], b_reg[kt & 1][0][1]);
            mma(acc[1], a_reg[kt & 1], b_reg[kt & 1][1][0], b_reg[kt & 1][1][1]);
        }
        const int next = it + STAGES - 1;
        if (next < per) load(nxt_stg, g0 + next);
        commit();
        mma(acc[0], a_reg[1], b_reg[1][0][0], b_reg[1][0][1]);
        mma(acc[1], a_reg[1], b_reg[1][1][0], b_reg[1][1][1]);
        stg = (stg + 1 == STAGES) ? 0 : (stg + 1);
        nxt_stg = (nxt_stg + 1 == STAGES) ? 0 : (nxt_stg + 1);
        if (it + 1 < per) { wait<STAGES - 2>(); __syncthreads(); load_frags(0, buf + stg * T::STAGE, 0); }
    }
    wait<0>();

    if (SK > 1) {
        constexpr int PER_SLICE_F4 = 2 * T::THREADS;
        float4* base_tile = reinterpret_cast<float4*>(part) + static_cast<size_t>(tile_id) * SK * PER_SLICE_F4;
        float4* my_dst = base_tile + static_cast<size_t>(slice) * PER_SLICE_F4;
        tf_st_cg_f4(my_dst + tid, make_float4(acc[0][0], acc[0][1], acc[0][2], acc[0][3]));
        tf_st_cg_f4(my_dst + T::THREADS + tid, make_float4(acc[1][0], acc[1][1], acc[1][2], acc[1][3]));
        __threadfence();
        __syncthreads();
        if (tid == 0) {
            const int prev = atomicAdd(&counters[tile_id], 1);
            const int last = (prev == SK - 1) ? 1 : 0;
            if (last) atomicExch(&counters[tile_id], 0);
            s_is_last = last;
        }
        __syncthreads();
        if (!s_is_last) return;

        float4 s0 = make_float4(0.f, 0.f, 0.f, 0.f), s1 = make_float4(0.f, 0.f, 0.f, 0.f);
        if (SK == 2) {
            const float4 a0 = tf_ld_cg_f4(base_tile + tid), a1 = tf_ld_cg_f4(base_tile + T::THREADS + tid);
            const float4 b0 = tf_ld_cg_f4(base_tile + PER_SLICE_F4 + tid), b1 = tf_ld_cg_f4(base_tile + PER_SLICE_F4 + T::THREADS + tid);
            s0 = make_float4(a0.x + b0.x, a0.y + b0.y, a0.z + b0.z, a0.w + b0.w);
            s1 = make_float4(a1.x + b1.x, a1.y + b1.y, a1.z + b1.z, a1.w + b1.w);
        } else if (SK == 4) {
            const float4 a0 = tf_ld_cg_f4(base_tile + 0 * PER_SLICE_F4 + tid), a1 = tf_ld_cg_f4(base_tile + 0 * PER_SLICE_F4 + T::THREADS + tid);
            const float4 b0 = tf_ld_cg_f4(base_tile + 1 * PER_SLICE_F4 + tid), b1 = tf_ld_cg_f4(base_tile + 1 * PER_SLICE_F4 + T::THREADS + tid);
            const float4 c0 = tf_ld_cg_f4(base_tile + 2 * PER_SLICE_F4 + tid), c1 = tf_ld_cg_f4(base_tile + 2 * PER_SLICE_F4 + T::THREADS + tid);
            const float4 d0 = tf_ld_cg_f4(base_tile + 3 * PER_SLICE_F4 + tid), d1 = tf_ld_cg_f4(base_tile + 3 * PER_SLICE_F4 + T::THREADS + tid);
            s0 = make_float4(((a0.x + b0.x) + c0.x) + d0.x, ((a0.y + b0.y) + c0.y) + d0.y,
                             ((a0.z + b0.z) + c0.z) + d0.z, ((a0.w + b0.w) + c0.w) + d0.w);
            s1 = make_float4(((a1.x + b1.x) + c1.x) + d1.x, ((a1.y + b1.y) + c1.y) + d1.y,
                             ((a1.z + b1.z) + c1.z) + d1.z, ((a1.w + b1.w) + c1.w) + d1.w);
        } else {
            for (int s = 0; s < SK; ++s) {
                const float4 v0 = tf_ld_cg_f4(base_tile + static_cast<size_t>(s) * PER_SLICE_F4 + tid);
                const float4 v1 = tf_ld_cg_f4(base_tile + static_cast<size_t>(s) * PER_SLICE_F4 + T::THREADS + tid);
                s0.x += v0.x; s0.y += v0.y; s0.z += v0.z; s0.w += v0.w;
                s1.x += v1.x; s1.y += v1.y; s1.z += v1.z; s1.w += v1.w;
            }
        }
        acc[0][0] = s0.x; acc[0][1] = s0.y; acc[0][2] = s0.z; acc[0][3] = s0.w;
        acc[1][0] = s1.x; acc[1][1] = s1.y; acc[1][2] = s1.z; acc[1][3] = s1.w;
    }

    if (n0 + BN <= parts.total_n) {
        const TfResolvedPart rp0 = tf_resolve_bf16_part(parts, n0);
        if (rp0.local_col + BN <= rp0.part_n) {
            __nv_bfloat16* dst = rp0.out ? reinterpret_cast<__nv_bfloat16*>(rp0.out) : out;
            const int dst_ldo = rp0.out ? rp0.ldo : ldo;
            const int dst_col = (rp0.out ? 0 : rp0.col_off) + rp0.local_col;
            if ((dst_col & 7) == 0 && (dst_ldo & 7) == 0 && ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u)) {
                __syncthreads();
                unsigned short* s_out = reinterpret_cast<unsigned short*>(buf);
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int lc = wn * 16 + j * 8 + (lane & 3) * 2;
                    const int lr0 = wm * 16 + (lane >> 2);
                    if (act_mode == 1) {
                        s_out[lr0 * BN + lc]           = tf_hc_act_s4_from_f32(acc[j][0]);
                        s_out[lr0 * BN + lc + 1]       = tf_hc_act_s4_from_f32(acc[j][1]);
                        s_out[(lr0 + 8) * BN + lc]     = tf_hc_act_s4_from_f32(acc[j][2]);
                        s_out[(lr0 + 8) * BN + lc + 1] = tf_hc_act_s4_from_f32(acc[j][3]);
                    } else {
                        *reinterpret_cast<__nv_bfloat162*>(s_out + lr0 * BN + lc) = __floats2bfloat162_rn(acc[j][0], acc[j][1]);
                        *reinterpret_cast<__nv_bfloat162*>(s_out + (lr0 + 8) * BN + lc) = __floats2bfloat162_rn(acc[j][2], acc[j][3]);
                    }
                }
                __syncthreads();
                const int r = tid >> 2, v = tid & 3, row = m0 + r;
                if (row < M) {
                    reinterpret_cast<uint4*>(dst + static_cast<size_t>(row) * dst_ldo + dst_col)[v] =
                        reinterpret_cast<const uint4*>(s_out + r * BN)[v];
                }
                return;
            }
        }
    }

    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        const int gcol = n0 + wn * 16 + j * 8 + (lane & 3) * 2;
        if (gcol >= parts.total_n) continue;
        const int r0 = m0 + wm * 16 + (lane >> 2);
        if (r0 < M) tf_store_epi_pair(parts, out, ldo, r0, gcol, acc[j][0], acc[j][1], act_mode);
        if (r0 + 8 < M) tf_store_epi_pair(parts, out, ldo, r0 + 8, gcol, acc[j][2], acc[j][3], act_mode);
    }
}

#endif

extern "C" __global__ void __launch_bounds__(64) qwen4_bf16_tc32_16x16(
    const __nv_bfloat16* x, TfBf16Multi parts, __nv_bfloat16* out, float* part, int* counters,
    int M, int K, int ldo, int SK, int group_m, int act_mode) { TF_PDL_TOP();
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    qwen4_bf16_tc32_body<16, 16, 1, 2, 4>(x, parts, out, part, counters, M, K, ldo, SK, group_m, act_mode);
#endif
}

extern "C" __global__ void __launch_bounds__(128) qwen4_bf16_tc32_16x32(
    const __nv_bfloat16* x, TfBf16Multi parts, __nv_bfloat16* out, float* part, int* counters,
    int M, int K, int ldo, int SK, int group_m, int act_mode) { TF_PDL_TOP();
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    qwen4_bf16_tc32_body<16, 32, 1, 4, 4>(x, parts, out, part, counters, M, K, ldo, SK, group_m, act_mode);
#endif
}

extern "C" __global__ void __launch_bounds__(128) qwen4_bf16_tc32_32x64(
    const __nv_bfloat16* x, TfBf16Multi parts, __nv_bfloat16* out, float* part, int* counters,
    int M, int K, int ldo, int SK, int group_m, int act_mode) { TF_PDL_TOP();
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    qwen4_bf16_tc32_body<32, 64, 2, 2, 4>(x, parts, out, part, counters, M, K, ldo, SK, group_m, act_mode);
#endif
}

extern "C" __global__ void __launch_bounds__(128) qwen4_bf16_tc32_64x64(
    const __nv_bfloat16* x, TfBf16Multi parts, __nv_bfloat16* out, float* part, int* counters,
    int M, int K, int ldo, int SK, int group_m, int act_mode) { TF_PDL_TOP();
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    qwen4_bf16_tc32_body<64, 64, 2, 2, 4>(x, parts, out, part, counters, M, K, ldo, SK, group_m, act_mode);
#endif
}

extern "C" __global__ void __launch_bounds__(256) qwen4_bf16_tc32_64x128(
    const __nv_bfloat16* x, TfBf16Multi parts, __nv_bfloat16* out, float* part, int* counters,
    int M, int K, int ldo, int SK, int group_m, int act_mode) { TF_PDL_TOP();
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    qwen4_bf16_tc32_body<64, 128, 2, 4, 4>(x, parts, out, part, counters, M, K, ldo, SK, group_m, act_mode);
#endif
}

extern "C" __global__ void __launch_bounds__(32, 8) qwen4_bf16_tc64_16x8_w1(
    const __nv_bfloat16* x, TfBf16Multi parts, __nv_bfloat16* out, float* part, int* counters,
    int M, int K, int ldo, int SK, int group_m, int act_mode) { TF_PDL_TOP();
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    qwen4_bf16_tc64_body<16, 8, 1, 1, 4>(x, parts, out, part, counters, M, K, ldo, SK, group_m, act_mode);
#endif
}

extern "C" __global__ void __launch_bounds__(128) qwen4_bf16_tc64_16x32(
    const __nv_bfloat16* x, TfBf16Multi parts, __nv_bfloat16* out, float* part, int* counters,
    int M, int K, int ldo, int SK, int group_m, int act_mode) { TF_PDL_TOP();
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    qwen4_bf16_tc64_body<16, 32, 1, 4, 4>(x, parts, out, part, counters, M, K, ldo, SK, group_m, act_mode);
#endif
}

extern "C" __global__ void __launch_bounds__(128) qwen4_bf16_tc64_32x64(
    const __nv_bfloat16* x, TfBf16Multi parts, __nv_bfloat16* out, float* part, int* counters,
    int M, int K, int ldo, int SK, int group_m, int act_mode) { TF_PDL_TOP();
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    qwen4_bf16_tc64_body<32, 64, 2, 2, 3>(x, parts, out, part, counters, M, K, ldo, SK, group_m, act_mode);
#endif
}

extern "C" __global__ void __launch_bounds__(128) qwen4_bf16_tc64_64x64(
    const __nv_bfloat16* x, TfBf16Multi parts, __nv_bfloat16* out, float* part, int* counters,
    int M, int K, int ldo, int SK, int group_m, int act_mode) { TF_PDL_TOP();
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    qwen4_bf16_tc64_body<64, 64, 2, 2, 3>(x, parts, out, part, counters, M, K, ldo, SK, group_m, act_mode);
#endif
}

extern "C" __global__ void __launch_bounds__(256) qwen4_bf16_tc64_64x128(
    const __nv_bfloat16* x, TfBf16Multi parts, __nv_bfloat16* out, float* part, int* counters,
    int M, int K, int ldo, int SK, int group_m, int act_mode) { TF_PDL_TOP();
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    qwen4_bf16_tc64_body<64, 128, 2, 4, 3>(x, parts, out, part, counters, M, K, ldo, SK, group_m, act_mode);
#endif
}

extern "C" __global__ void __launch_bounds__(128) qwen4_bf16_tc64_16x8_wk4(
    const __nv_bfloat16* x, TfBf16Multi parts, __nv_bfloat16* out, float* part, int* counters,
    int M, int K, int ldo, int SK_INTER, int act_mode) { TF_PDL_TOP();
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    qwen4_bf16_tc64_16x8_wk_body<4, 3>(x, parts, out, part, counters, M, K, ldo, SK_INTER, act_mode);
#endif
}

extern "C" __global__ void __launch_bounds__(128) qwen4_bf16_tc64_w16x8_wk4(
    const __nv_bfloat16* x, TfBf16Multi parts, __nv_bfloat16* out, float* part, int* counters,
    int M, int K, int ldo, int SK_INTER, int act_mode) { TF_PDL_TOP();
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    qwen4_bf16_tc64_w16_wk_body<4, 3, 8>(x, parts, out, part, counters, M, K, ldo, SK_INTER, act_mode);
#endif
}

extern "C" __global__ void __launch_bounds__(128) qwen4_bf16_tc64_w16x16_wk4(
    const __nv_bfloat16* x, TfBf16Multi parts, __nv_bfloat16* out, float* part, int* counters,
    int M, int K, int ldo, int SK_INTER, int act_mode) { TF_PDL_TOP();
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    qwen4_bf16_tc64_w16_wk_body<4, 3, 16>(x, parts, out, part, counters, M, K, ldo, SK_INTER, act_mode);
#endif
}

extern "C" __global__ void __launch_bounds__(128) qwen4_bf16_tc64_32x32(
    const __nv_bfloat16* x, TfBf16Multi parts, __nv_bfloat16* out, float* part, int* counters,
    int M, int K, int ldo, int SK, int group_m, int act_mode) { TF_PDL_TOP();
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    qwen4_bf16_tc64_32x32_body(x, parts, out, part, counters, M, K, ldo, SK, group_m, act_mode);
#endif
}

// Separate-reduce Split-K BK=64 Tensor Core GEMM (M=17..128, SK >= 4):
// Eliminates st.cg / __threadfence() / atomicAdd barrier stalls while preserving
// 0-bit-exact linear s=0..SK-1 reduction order with tc64_16x8_wk4 and tc32_32x64.
// Uses 4-float-padded row stride part_ld = (N + 3) & ~3 so even odd N (e.g. 1281)
// gets 100% coalesced 16-byte float4 stores and loads.
template <int BM, int BN, int WM, int WN, int STAGES>
__device__ __forceinline__ void qwen4_bf16_tc64_sk_part_body(
    const __nv_bfloat16* __restrict__ x,
    TfBf16Multi parts,
    float* __restrict__ part,
    int M, int K, int SK, int group_m) {
    using namespace qmm_frag;
    using T = TfBf16Tc64Tile<BM, BN, WM, WN, STAGES>;
    extern __shared__ __align__(128) unsigned char buf[];
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int wm = warp / WN, wn = warp % WN;
    const int tile_id = static_cast<int>(blockIdx.x), slice = static_cast<int>(blockIdx.z);
    const int2 at = tile_of(tile_id, M, parts.total_n, BM, BN, group_m);
    const int m0 = at.x, n0 = at.y;
    const int KG = K >> 6;
    const int g0 = (KG * slice) / SK, g1 = (KG * (slice + 1)) / SK, per = g1 - g0;

    constexpr int X_ITERS = (BM * T::CHUNKS + T::THREADS - 1) / T::THREADS;
    constexpr int W_ITERS = (BN * T::CHUNKS + T::THREADS - 1) / T::THREADS;
    const __nv_bfloat16* x_ptrs[X_ITERS]; uint32_t x_smem_off[X_ITERS]; bool x_valid[X_ITERS];
    #pragma unroll
    for (int u = 0; u < X_ITERS; ++u) {
        const int c = tid + u * T::THREADS;
        if (c < BM * T::CHUNKS) {
            const int r = c >> 3, ch = c & 7;
            x_ptrs[u] = x + static_cast<size_t>(min(m0 + r, M - 1)) * K + ch * 8;
            x_smem_off[u] = r * T::ROW + tf_swz8(r, ch) * 16;
            x_valid[u] = (m0 + r < M);
        }
    }
    const unsigned short* w_ptrs[W_ITERS]; uint32_t w_smem_off[W_ITERS]; bool w_valid[W_ITERS];
    #pragma unroll
    for (int u = 0; u < W_ITERS; ++u) {
        const int c = tid + u * T::THREADS;
        if (c < BN * T::CHUNKS) {
            const int r = c >> 3, ch = c & 7;
            const int gcol = n0 + r;
            const bool valid = (gcol < parts.total_n);
            const TfResolvedPart rp = valid ? tf_resolve_bf16_part(parts, gcol)
                                            : TfResolvedPart{ parts.p[0].w, nullptr, 0, 0, 0, 0 };
            w_ptrs[u] = rp.w + static_cast<size_t>(rp.local_col) * K + ch * 8;
            w_smem_off[u] = T::X + r * T::ROW + tf_swz8(r, ch) * 16;
            w_valid[u] = valid;
        }
    }
    auto load = [&](int s, int g) {
        unsigned char* p = buf + s * T::STAGE;
        const size_t k_off = static_cast<size_t>(g) * 64;
        #pragma unroll
        for (int u = 0; u < X_ITERS; ++u) {
            if (tid + u * T::THREADS < BM * T::CHUNKS) {
                if (x_valid[u]) cp16(p + x_smem_off[u], x_ptrs[u] + k_off);
                else if (g == g0) *reinterpret_cast<uint4*>(p + x_smem_off[u]) = make_uint4(0, 0, 0, 0);
            }
        }
        #pragma unroll
        for (int u = 0; u < W_ITERS; ++u) {
            if (tid + u * T::THREADS < BN * T::CHUNKS)
                cp16z(p + w_smem_off[u], w_ptrs[u] + k_off, w_valid[u]);
        }
    };

    float acc[T::MT][T::NT][4];
    #pragma unroll
    for (int i = 0; i < T::MT; ++i)
        #pragma unroll
        for (int j = 0; j < T::NT; ++j)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;
    #pragma unroll
    for (int s = 0; s < STAGES - 1; ++s) { if (s < per) load(s, g0 + s); commit(); }

    const int a_lane_r = (lane & 7) + ((lane >> 3) & 1) * 8, a_lane_ch = (lane >> 4);
    const int b_lane_r2 = ((lane >> 4) * 8) + (lane & 7), b_lane_ch = (lane >> 3) & 1;
    uint32_t a_reg[2][T::MT][4], b_reg[2][T::NT][2];
    auto load_frags = [&](int bi, const unsigned char* p, int kt) {
        const unsigned char* pw = p + T::X;
        #pragma unroll
        for (int i = 0; i < T::MT; ++i) {
            const int r = wm * (BM / WM) + i * 16 + a_lane_r;
            ldmatrix4(a_reg[bi][i], p + r * T::ROW + tf_swz8(r, kt * 2 + a_lane_ch) * 16);
        }
        #pragma unroll
        for (int j = 0; j < T::NT; j += 2) {
            uint32_t b4[4];
            const int rb = wn * (BN / WN) + j * 8 + b_lane_r2;
            ldmatrix4(b4, pw + rb * T::ROW + tf_swz8(rb, kt * 2 + b_lane_ch) * 16);
            b_reg[bi][j][0] = b4[0]; b_reg[bi][j][1] = b4[1];
            b_reg[bi][j + 1][0] = b4[2]; b_reg[bi][j + 1][1] = b4[3];
        }
    };

    if (per > 0) { wait<STAGES - 2>(); __syncthreads(); load_frags(0, buf, 0); }
    for (int it = 0; it < per; ++it) {
        const unsigned char* p = buf + (it % STAGES) * T::STAGE;
        #pragma unroll
        for (int kt = 0; kt < 3; ++kt) {
            load_frags((kt + 1) & 1, p, kt + 1);
            #pragma unroll
            for (int i = 0; i < T::MT; ++i)
                #pragma unroll
                for (int j = 0; j < T::NT; ++j)
                    mma(acc[i][j], a_reg[kt & 1][i], b_reg[kt & 1][j][0], b_reg[kt & 1][j][1]);
        }
        const int next = it + STAGES - 1;
        if (next < per) load(next % STAGES, g0 + next);
        commit();
        #pragma unroll
        for (int i = 0; i < T::MT; ++i)
            #pragma unroll
            for (int j = 0; j < T::NT; ++j)
                mma(acc[i][j], a_reg[1][i], b_reg[1][j][0], b_reg[1][j][1]);
        if (it + 1 < per) { wait<STAGES - 2>(); __syncthreads(); load_frags(0, buf + ((it + 1) % STAGES) * T::STAGE, 0); }
    }
    wait<0>();
    __syncthreads();

    float* sm = reinterpret_cast<float*>(buf);
    const int lr = lane >> 2, lc = (lane & 3) * 2;
    #pragma unroll
    for (int i = 0; i < T::MT; ++i) {
        const int r0 = wm * (BM / WM) + i * 16 + lr;
        #pragma unroll
        for (int j = 0; j < T::NT; ++j) {
            const int c0 = wn * (BN / WN) + j * 8 + lc;
            sm[r0 * BN + c0] = acc[i][j][0];
            sm[r0 * BN + c0 + 1] = acc[i][j][1];
            sm[(r0 + 8) * BN + c0] = acc[i][j][2];
            sm[(r0 + 8) * BN + c0 + 1] = acc[i][j][3];
        }
    }
    __syncthreads();

    const int part_ld = (parts.total_n + 3) & ~3;
    const size_t slice_stride = static_cast<size_t>(M) * part_ld;
    float* dst_slice = part + static_cast<size_t>(slice) * slice_stride;
    const int total_f4 = (BM * BN) >> 2;
    const int bn4 = BN >> 2;
    for (int idx = tid; idx < total_f4; idx += T::THREADS) {
        const int r = idx / bn4, c4 = idx % bn4;
        const int row = m0 + r;
        const int col = n0 + c4 * 4;
        if (row < M && col < part_ld) {
            *reinterpret_cast<float4*>(dst_slice + static_cast<size_t>(row) * part_ld + col) =
                reinterpret_cast<const float4*>(sm)[idx];
        }
    }
}

extern "C" __global__ void __launch_bounds__(128) qwen4_bf16_tc64_32x64_sep(
    const __nv_bfloat16* x, TfBf16Multi parts, float* part,
    int M, int K, int SK, int group_m) { TF_PDL_TOP();
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    qwen4_bf16_tc64_sk_part_body<32, 64, 2, 2, 2>(x, parts, part, M, K, SK, group_m);
#endif
}

extern "C" __global__ void __launch_bounds__(128) qwen4_bf16_tc64_64x64_sep(
    const __nv_bfloat16* x, TfBf16Multi parts, float* part,
    int M, int K, int SK, int group_m) { TF_PDL_TOP();
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    qwen4_bf16_tc64_sk_part_body<64, 64, 2, 2, 2>(x, parts, part, M, K, SK, group_m);
#endif
}

extern "C" __global__ void __launch_bounds__(32) qwen4_bf16_sk_reduce(
    const float* __restrict__ part,
    TfBf16Multi parts,
    __nv_bfloat16* __restrict__ out,
    int M, int ldo, int SK, int act_mode) { TF_PDL_TOP();
    const int N = parts.total_n;
    const int part_ld = (N + 3) & ~3;
    const int ld4 = part_ld >> 2;
    const int total_f4 = M * ld4;
    const int tid = static_cast<int>(blockIdx.x) * 32 + static_cast<int>(threadIdx.x);
    if (tid >= total_f4) return;
    const int row = tid / ld4, c4 = tid % ld4;
    const int col0 = c4 * 4;
    const size_t slice_stride = static_cast<size_t>(M) * part_ld;
    const float* p = part + static_cast<size_t>(row) * part_ld + col0;
    float4 sum = make_float4(0.f, 0.f, 0.f, 0.f);
    if (SK == 16) {
        #pragma unroll
        for (int s = 0; s < 16; ++s) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(p + static_cast<size_t>(s) * slice_stride));
            sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
        }
    } else if (SK == 4) {
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(p + static_cast<size_t>(s) * slice_stride));
            sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
        }
    } else {
        for (int s = 0; s < SK; ++s) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(p + static_cast<size_t>(s) * slice_stride));
            sum.x += v.x; sum.y += v.y; sum.z += v.z; sum.w += v.w;
        }
    }
    if (parts.count == 1 && !parts.p[0].out && (ldo & 3) == 0 && (parts.p[0].col_off & 3) == 0 && col0 + 3 < N) {
        uint2 packed;
        unsigned short* h = reinterpret_cast<unsigned short*>(&packed);
        if (act_mode == 1) {
            h[0] = tf_hc_act_s4_from_f32(sum.x);
            h[1] = tf_hc_act_s4_from_f32(sum.y);
            h[2] = tf_hc_act_s4_from_f32(sum.z);
            h[3] = tf_hc_act_s4_from_f32(sum.w);
        } else {
            h[0] = tf_wo_round(sum.x);
            h[1] = tf_wo_round(sum.y);
            h[2] = tf_wo_round(sum.z);
            h[3] = tf_wo_round(sum.w);
        }
        *reinterpret_cast<uint2*>(out + static_cast<size_t>(row) * ldo + parts.p[0].col_off + col0) = packed;
        return;
    }
    if (col0 < N) tf_store_epi_pair(parts, out, ldo, row, col0, sum.x, sum.y, act_mode);
    if (col0 + 2 < N) tf_store_epi_pair(parts, out, ldo, row, col0 + 2, sum.z, sum.w, act_mode);
}

// Piggybacked row-invariant hc.inject [M, 4] = normed [M, 4*D] @ w_inj [4, 4*D]^T.
// Uses M*4 parallel 1-column CTAs (128-thread fixed reduction across all tile sizes) -> zero straggler tail, 0-bit exact!
__device__ __forceinline__ void qwen4_hc_inject_cta_128(
    const __nv_bfloat16* __restrict__ normed,
    const unsigned short* __restrict__ w_inj,
    __nv_bfloat16* __restrict__ inj_out,
    int inj_idx, int M, int wide) {
    const int tid = static_cast<int>(threadIdx.x);
    const int row = inj_idx >> 2;
    const int col = inj_idx & 3;
    if (row >= M) return;
    __shared__ float s_w[4];
    if (tid < 128) {
        const __nv_bfloat16* xr = normed + static_cast<size_t>(row) * wide;
        const unsigned short* wr = w_inj + static_cast<size_t>(col) * wide;
        const int vec_wide = wide & ~7;
        const int k8 = vec_wide >> 3;
        const uint4* xr4 = reinterpret_cast<const uint4*>(xr);
        const uint4* wr4 = reinterpret_cast<const uint4*>(wr);
        float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
        int i = tid;
        for (; i + 384 < k8; i += 512) {
            const uint4 x0 = __ldg(xr4 + i),       x1 = __ldg(xr4 + i + 128);
            const uint4 x2 = __ldg(xr4 + i + 256), x3 = __ldg(xr4 + i + 384);
            const uint4 w0 = __ldg(wr4 + i),       w1 = __ldg(wr4 + i + 128);
            const uint4 w2 = __ldg(wr4 + i + 256), w3 = __ldg(wr4 + i + 384);
            a0 = tf_bf16_dot8_fast(x0, w0, a0);
            a1 = tf_bf16_dot8_fast(x1, w1, a1);
            a2 = tf_bf16_dot8_fast(x2, w2, a2);
            a3 = tf_bf16_dot8_fast(x3, w3, a3);
        }
        float acc = (a0 + a1) + (a2 + a3);
        for (; i < k8; i += 128) {
            acc = tf_bf16_dot8_fast(__ldg(xr4 + i), __ldg(wr4 + i), acc);
        }
        for (int k = vec_wide + tid; k < wide; k += 128) {
            const float xv = __bfloat162float(xr[k]);
            const float wv = __bfloat162float(__ushort_as_bfloat16(wr[k]));
            acc = __fmaf_rn(xv, wv, acc);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) acc += __shfl_xor_sync(0xffffffffu, acc, off);
        if ((tid & 31) == 0) s_w[tid >> 5] = acc;
    }
    __syncthreads();
    if (tid == 0) {
        const float sum = __fadd_rn(__fadd_rn(s_w[0], s_w[1]), __fadd_rn(s_w[2], s_w[3]));
        inj_out[static_cast<size_t>(row) * 4 + col] = __float2bfloat16_rn(sum);
    }
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
// Fast BK=64 2-stage (48 KiB SMEM, 4 K-steps) hc_up_mix_64x32d body for K == 256.
__device__ __forceinline__ void qwen4_hc_up_mix_64x32d_k64_body(
    const __nv_bfloat16* __restrict__ low,
    const unsigned short* __restrict__ w_up,
    const __nv_bfloat16* __restrict__ normed,
    __nv_bfloat16* __restrict__ mixed,
    int M, int D) {
    using namespace qmm_frag;
    extern __shared__ __align__(128) unsigned char buf[];
    constexpr int ROW = 128;
    constexpr int X_B = 64 * ROW;
    constexpr int W_B = 4 * 32 * ROW;
    constexpr int STAGE = X_B + W_B;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp >> 2, s_id = warp & 3;
    const int n_d = D >> 5;
    const int bid = static_cast<int>(blockIdx.x);
    const int tm = bid / n_d, td = bid - tm * n_d;
    const int m0 = tm * 64, d0 = td * 32;

    const __nv_bfloat16* xp[2]; uint32_t xo[2]; bool xv[2];
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int c = tid + u * 256, r = c >> 3, ch = c & 7;
        xp[u] = low + static_cast<size_t>(min(m0 + r, M - 1)) * 256 + ch * 8;
        xo[u] = r * ROW + tf_swz8(r, ch) * 16;
        xv[u] = (m0 + r < M);
    }
    const unsigned short* wp[4]; uint32_t wo[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int c = tid + u * 256, r = c >> 3, ch = c & 7;
        const int s = r >> 5, ld = r & 31;
        wp[u] = w_up + static_cast<size_t>(s * D + d0 + ld) * 256 + ch * 8;
        wo[u] = X_B + r * ROW + tf_swz8(r, ch) * 16;
    }
    auto load = [&](int stg, int g) {
        unsigned char* p = buf + stg * STAGE;
        const int koff = g * 64;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            if (xv[u]) cp16(p + xo[u], xp[u] + koff);
            else if (g == 0) *reinterpret_cast<uint4*>(p + xo[u]) = make_uint4(0, 0, 0, 0);
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) cp16(p + wo[u], wp[u] + koff);
    };
    load(0, 0); commit();

    float acc[2][4][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            acc[i][j][0] = acc[i][j][1] = acc[i][j][2] = acc[i][j][3] = 0.f;

    const int a_r = (lane & 7) + ((lane >> 3) & 1) * 8, a_ch = (lane >> 4);
    const int b_r2 = ((lane >> 4) * 8) + (lane & 7), b_ch = (lane >> 3) & 1;

    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        if (g + 1 < 4) { load((g + 1) & 1, g + 1); commit(); wait<1>(); }
        else { wait<0>(); }
        __syncthreads();
        const unsigned char* px = buf + (g & 1) * STAGE;
        const unsigned char* pw = px + X_B + s_id * (32 * ROW);
        #pragma unroll
        for (int kt = 0; kt < 4; ++kt) {
            uint32_t a0[4], a1[4], b0[4], b1[4];
            ldmatrix4(a0, px + (wm * 32 + a_r) * ROW + tf_swz8(wm * 32 + a_r, kt * 2 + a_ch) * 16);
            ldmatrix4(a1, px + (wm * 32 + 16 + a_r) * ROW + tf_swz8(wm * 32 + 16 + a_r, kt * 2 + a_ch) * 16);
            ldmatrix4(b0, pw + b_r2 * ROW + tf_swz8(b_r2, kt * 2 + b_ch) * 16);
            ldmatrix4(b1, pw + (16 + b_r2) * ROW + tf_swz8(16 + b_r2, kt * 2 + b_ch) * 16);
            mma(acc[0][0], a0, b0[0], b0[1]); mma(acc[0][1], a0, b0[2], b0[3]);
            mma(acc[0][2], a0, b1[0], b1[1]); mma(acc[0][3], a0, b1[2], b1[3]);
            mma(acc[1][0], a1, b0[0], b0[1]); mma(acc[1][1], a1, b0[2], b0[3]);
            mma(acc[1][2], a1, b1[0], b1[1]); mma(acc[1][3], a1, b1[2], b1[3]);
        }
        if (g + 1 < 4) __syncthreads();
    }

    __syncthreads();
    float* sm = reinterpret_cast<float*>(buf);
    const int r_off = lane >> 2, c_off = (lane & 3) * 2;
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        const int lr0 = wm * 32 + i * 16 + r_off, lr1 = lr0 + 8;
        const int r0 = m0 + lr0, r1 = m0 + lr1;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int lc = j * 8 + c_off;
            if (r0 < M) {
                const float2 nf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(normed + (static_cast<size_t>(r0) * 4 + s_id) * D + d0 + lc));
                sm[(s_id * 64 + lr0) * 32 + lc + 0] = tf_glue::rbf(__fmul_rn(tf_fast_sig_bf16(tf_glue::rbf(acc[i][j][0])), nf.x));
                sm[(s_id * 64 + lr0) * 32 + lc + 1] = tf_glue::rbf(__fmul_rn(tf_fast_sig_bf16(tf_glue::rbf(acc[i][j][1])), nf.y));
            }
            if (r1 < M) {
                const float2 nf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(normed + (static_cast<size_t>(r1) * 4 + s_id) * D + d0 + lc));
                sm[(s_id * 64 + lr1) * 32 + lc + 0] = tf_glue::rbf(__fmul_rn(tf_fast_sig_bf16(tf_glue::rbf(acc[i][j][2])), nf.x));
                sm[(s_id * 64 + lr1) * 32 + lc + 1] = tf_glue::rbf(__fmul_rn(tf_fast_sig_bf16(tf_glue::rbf(acc[i][j][3])), nf.y));
            }
        }
    }
    __syncthreads();

    const int r = tid >> 2, h = tid & 3;
    if (m0 + r < M) {
        uint4 out_v;
        __nv_bfloat162* ob = reinterpret_cast<__nv_bfloat162*>(&out_v);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx0 = r * 32 + h * 8 + j * 2;
            const int idx1 = idx0 + 1;
            const float s0 = __fadd_rn(__fadd_rn(sm[0 * 2048 + idx0], sm[1 * 2048 + idx0]),
                                       __fadd_rn(sm[2 * 2048 + idx0], sm[3 * 2048 + idx0]));
            const float s1 = __fadd_rn(__fadd_rn(sm[0 * 2048 + idx1], sm[1 * 2048 + idx1]),
                                       __fadd_rn(sm[2 * 2048 + idx1], sm[3 * 2048 + idx1]));
            ob[j] = __floats2bfloat162_rn(__fmul_rn(s0, 0.25f), __fmul_rn(s1, 0.25f));
        }
        *reinterpret_cast<uint4*>(mixed + static_cast<size_t>(m0 + r) * D + d0 + h * 8) = out_v;
    }
}
#endif

extern "C" __global__ void __launch_bounds__(128) qwen4_hc_up_mix_16x8d(
    const __nv_bfloat16* low, const unsigned short* w_up, const __nv_bfloat16* normed, __nv_bfloat16* mixed,
    const unsigned short* w_inj, __nv_bfloat16* inj_out,
    int M, int D, int K) { TF_PDL_TOP();
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    const int mix_tiles = D >> 3;
    if (static_cast<int>(blockIdx.x) >= mix_tiles) {
        qwen4_hc_inject_cta_128(normed, w_inj, inj_out, static_cast<int>(blockIdx.x) - mix_tiles, M, 4 * D);
        return;
    }
    if (K == 256) {
        qwen4_hc_up_mix_16x8d_k64_body(low, w_up, normed, mixed, M, D);
    } else {
        qwen4_hc_up_mix_16x8d_s4_body<4>(low, w_up, normed, mixed, M, D, K);
    }
#endif
}

#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
// BK=64 2-stage (24576B exact) fused hc_up + hc_mix for M=17..96, K=256: full 128B cache lines + d0-outer L2 swizzle!
__device__ __forceinline__ void qwen4_hc_up_mix_32x16d_k64_body(
    const __nv_bfloat16* __restrict__ low,
    const unsigned short* __restrict__ w_up,
    const __nv_bfloat16* __restrict__ normed,
    __nv_bfloat16* __restrict__ mixed,
    int M, int D) {
    using namespace qmm_frag;
    constexpr int BM = 32, BN_D = 16, BN = 64, WN = 2, THREADS = 128;
    constexpr int ROW = 128, X_B = BM * ROW, W_B = BN * ROW, STAGE = X_B + W_B;

    extern __shared__ __align__(128) unsigned char buf[];
    const int tid = static_cast<int>(threadIdx.x), lane = tid & 31, warp = tid >> 5;
    const int wm = warp / WN, wn = warp % WN;
    const int rt = (M + 31) >> 5;
    const int tile_id = static_cast<int>(blockIdx.x);
    const int d0 = (tile_id / rt) * BN_D;
    const int m0 = (tile_id % rt) * BM;

    const __nv_bfloat16* x_ptrs[2]; uint32_t x_offs[2]; bool x_v[2];
    #pragma unroll
    for (int u = 0; u < 2; ++u) {
        const int c = tid + u * THREADS;
        const int r = c >> 3, ch = c & 7;
        x_ptrs[u] = low + static_cast<size_t>(min(m0 + r, M - 1)) * 256 + ch * 8;
        x_offs[u] = r * ROW + tf_swz8(r, ch) * 16;
        x_v[u] = (m0 + r < M);
    }
    const unsigned short* w_ptrs[4]; uint32_t w_offs[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        const int c = tid + u * THREADS;
        const int r = c >> 3, ch = c & 7;
        const int w_grp = r >> 5, s_idx = (r >> 3) & 3, d_sub = r & 7;
        const int col = s_idx * D + d0 + w_grp * 8 + d_sub;
        w_ptrs[u] = w_up + static_cast<size_t>(col) * 256 + ch * 8;
        w_offs[u] = X_B + r * ROW + tf_swz8(r, ch) * 16;
    }

    auto load = [&](int stg, int g) {
        unsigned char* p = buf + stg * STAGE;
        const size_t koff = static_cast<size_t>(g) * 64;
        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            if (x_v[u]) cp16(p + x_offs[u], x_ptrs[u] + koff);
            else if (g == 0) *reinterpret_cast<uint4*>(p + x_offs[u]) = make_uint4(0, 0, 0, 0);
        }
        #pragma unroll
        for (int u = 0; u < 4; ++u) cp16(p + w_offs[u], w_ptrs[u] + koff);
    };

    float acc[4][4];
    #pragma unroll
    for (int s = 0; s < 4; ++s) acc[s][0] = acc[s][1] = acc[s][2] = acc[s][3] = 0.f;

    load(0, 0); commit();

    const int a_r = (lane & 7) + ((lane >> 3) & 1) * 8, a_ch = (lane >> 4);
    const int b_r2 = ((lane >> 4) * 8) + (lane & 7), b_ch = (lane >> 3) & 1;
    uint32_t ar[2][4], br[2][4][2];
    auto lfrags = [&](int bi, const unsigned char* p, int kt) {
        const unsigned char* pw = p + X_B;
        const int ra = wm * 16 + a_r;
        ldmatrix4(ar[bi], p + ra * ROW + tf_swz8(ra, kt * 2 + a_ch) * 16);
        #pragma unroll
        for (int s = 0; s < 4; s += 2) {
            uint32_t b4[4];
            const int rb = wn * 32 + s * 8 + b_r2;
            ldmatrix4(b4, pw + rb * ROW + tf_swz8(rb, kt * 2 + b_ch) * 16);
            br[bi][s][0] = b4[0]; br[bi][s][1] = b4[1];
            br[bi][s + 1][0] = b4[2]; br[bi][s + 1][1] = b4[3];
        }
    };

    wait<0>(); __syncthreads();
    lfrags(0, buf, 0);
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const unsigned char* p = buf + (g & 1) * STAGE;
        if (g + 1 < 4) { load((g + 1) & 1, g + 1); commit(); }
        #pragma unroll
        for (int kt = 0; kt < 3; ++kt) {
            lfrags((kt + 1) & 1, p, kt + 1);
            #pragma unroll
            for (int s = 0; s < 4; ++s) mma(acc[s], ar[kt & 1], br[kt & 1][s][0], br[kt & 1][s][1]);
        }
        #pragma unroll
        for (int s = 0; s < 4; ++s) mma(acc[s], ar[1], br[1][s][0], br[1][s][1]);
        if (g + 1 < 4) { wait<0>(); __syncthreads(); lfrags(0, buf + ((g + 1) & 1) * STAGE, 0); }
    }

    const int dc = d0 + wn * 8 + (lane & 3) * 2;
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        const int row = m0 + wm * 16 + (lane >> 2) + h * 8;
        if (row >= M) continue;
        float t0 = 0.f, t1 = 0.f;
        const size_t nbase = static_cast<size_t>(row) * 4 * D + dc;
        #pragma unroll
        for (int s = 0; s < 4; ++s) {
            const float2 nf = __bfloat1622float2(__ldg(reinterpret_cast<const __nv_bfloat162*>(normed + nbase + static_cast<size_t>(s) * D)));
            const float u0 = tf_glue::rbf(acc[s][2 * h]);
            const float u1 = tf_glue::rbf(acc[s][2 * h + 1]);
            t0 = __fadd_rn(t0, tf_glue::rbf(__fmul_rn(tf_fast_sig_bf16(u0), nf.x)));
            t1 = __fadd_rn(t1, tf_glue::rbf(__fmul_rn(tf_fast_sig_bf16(u1), nf.y)));
        }
        *reinterpret_cast<__nv_bfloat162*>(mixed + static_cast<size_t>(row) * D + dc) =
            __floats2bfloat162_rn(__fmul_rn(t0, 0.25f), __fmul_rn(t1, 0.25f));
    }
}
#endif

extern "C" __global__ void __launch_bounds__(128) qwen4_hc_up_mix_32x16d(
    const __nv_bfloat16* low, const unsigned short* w_up, const __nv_bfloat16* normed, __nv_bfloat16* mixed,
    const unsigned short* w_inj, __nv_bfloat16* inj_out,
    int M, int D, int K) { TF_PDL_TOP();
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    const int mix_tiles = ((M + 31) >> 5) * (D >> 4);
    if (static_cast<int>(blockIdx.x) >= mix_tiles) {
        qwen4_hc_inject_cta_128(normed, w_inj, inj_out, static_cast<int>(blockIdx.x) - mix_tiles, M, 4 * D);
        return;
    }
    if (K == 256) {
        qwen4_hc_up_mix_32x16d_k64_body(low, w_up, normed, mixed, M, D);
    } else {
        qwen4_hc_up_mix_body<32, 16, 2, 2, 4>(low, w_up, normed, mixed, M, D, K);
    }
#endif
}

extern "C" __global__ void __launch_bounds__(256) qwen4_hc_up_mix_64x32d(
    const __nv_bfloat16* low, const unsigned short* w_up, const __nv_bfloat16* normed, __nv_bfloat16* mixed,
    const unsigned short* w_inj, __nv_bfloat16* inj_out,
    int M, int D, int K) { TF_PDL_TOP();
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    const int mix_tiles = ((M + 63) >> 6) * (D >> 5);
    if (static_cast<int>(blockIdx.x) >= mix_tiles) {
        qwen4_hc_inject_cta_128(normed, w_inj, inj_out, static_cast<int>(blockIdx.x) - mix_tiles, M, 4 * D);
        return;
    }
    if (K == 256) {
        qwen4_hc_up_mix_64x32d_k64_body(low, w_up, normed, mixed, M, D);
    } else {
        qwen4_hc_up_mix_body<64, 32, 2, 4, 4>(low, w_up, normed, mixed, M, D, K);
    }
#endif
}

// Single-launch column scatter packing up to 4 contiguous [rows, w_i] matrices into [rows, dst_width].
extern "C" __global__ void __launch_bounds__(256) qwen4_pack_cols(
    unsigned short* __restrict__ dst,
    int rows, int dst_width,
    const unsigned short* __restrict__ s0, int c0, int w0,
    const unsigned short* __restrict__ s1, int c1, int w1,
    const unsigned short* __restrict__ s2, int c2, int w2,
    const unsigned short* __restrict__ s3, int c3, int w3,
    int vec8) { TF_PDL_TOP();
    const int row = blockIdx.y;
    if (row >= rows) return;
    const int idx = blockIdx.x * 256 + threadIdx.x;

    if (vec8) {
        const int w0v = w0 >> 3, w1v = w1 >> 3, w2v = w2 >> 3, w3v = w3 >> 3;
        const int dwv = dst_width >> 3;
        uint4* d_row = reinterpret_cast<uint4*>(dst) + (TF_INDEX)row * dwv;
        int local = idx;
        if (local < w0v) {
            d_row[(c0 >> 3) + local] = reinterpret_cast<const uint4*>(s0)[(TF_INDEX)row * w0v + local];
            return;
        }
        local -= w0v;
        if (local < w1v) {
            d_row[(c1 >> 3) + local] = reinterpret_cast<const uint4*>(s1)[(TF_INDEX)row * w1v + local];
            return;
        }
        local -= w1v;
        if (local < w2v) {
            d_row[(c2 >> 3) + local] = reinterpret_cast<const uint4*>(s2)[(TF_INDEX)row * w2v + local];
            return;
        }
        local -= w2v;
        if (local < w3v) {
            d_row[(c3 >> 3) + local] = reinterpret_cast<const uint4*>(s3)[(TF_INDEX)row * w3v + local];
        }
        return;
    }

    unsigned short* d_row = dst + (TF_INDEX)row * dst_width;
    int local = idx;
    if (local < w0) { d_row[c0 + local] = s0[(TF_INDEX)row * w0 + local]; return; }
    local -= w0;
    if (local < w1) { d_row[c1 + local] = s1[(TF_INDEX)row * w1 + local]; return; }
    local -= w1;
    if (local < w2) { d_row[c2 + local] = s2[(TF_INDEX)row * w2 + local]; return; }
    local -= w2;
    if (local < w3) { d_row[c3 + local] = s3[(TF_INDEX)row * w3 + local]; }
}

// Broadcast [rows, hidden] BF16 token embeddings across `streams` HC streams into [rows, streams * hidden].
extern "C" __global__ void __launch_bounds__(256) qwen4_broadcast_streams(
    const unsigned short* __restrict__ src,
    unsigned short* __restrict__ dst,
    int rows, int hidden, int streams, int vec8) { TF_PDL_TOP();
    const TF_INDEX idx = (TF_INDEX)blockIdx.x * 256 + threadIdx.x;
    if (vec8) {
        const int h8 = hidden >> 3;
        const TF_INDEX total8 = (TF_INDEX)rows * streams * h8;
        if (idx >= total8) return;
        const TF_INDEX row = idx / ((TF_INDEX)streams * h8);
        const int col8 = (int)(idx % h8);
        reinterpret_cast<uint4*>(dst)[idx] = reinterpret_cast<const uint4*>(src)[row * h8 + col8];
        return;
    }
    const TF_INDEX total = (TF_INDEX)rows * streams * hidden;
    if (idx >= total) return;
    const TF_INDEX row = idx / ((TF_INDEX)streams * hidden);
    const int col = (int)(idx % hidden);
    dst[idx] = src[row * hidden + col];
}

// Direct-register zero-SMEM BF16 m16n8k16 GEMM for small-M narrow-N wide-K (e.g. hc.down [256, 8192], M <= 8).
// Uses K-permuted 16B coalesced uint4 loads directly into registers (2x m16n8k16 per uint4, zero SMEM W staging,
// zero shuffles), 8-warp intra-CTA Split-K + inter-CTA Split-K to saturate all 124 SMs on CMP 170HX.
extern "C" __global__ void __launch_bounds__(256, 4) qwen4_bf16_regtc_w16x8_wk8(
    const __nv_bfloat16* __restrict__ x,
    TfBf16Multi parts,
    __nv_bfloat16* __restrict__ out,
    float* __restrict__ part,
    int* __restrict__ counters,
    int M, int K, int ldo, int SK_INTER, int act_mode) { TF_PDL_TOP();
#if !defined(__CUDA_ARCH__) || __CUDA_ARCH__ >= 800
    using namespace qmm_frag;
    constexpr int WK = 8;
    const int ntile = static_cast<int>(blockIdx.x), slice = static_cast<int>(blockIdx.z);
    const int n0 = ntile * 16;
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, t = lane & 3;
    const int total_sk = SK_INTER * WK;
    const int my_sk = slice * WK + warp;
    const int kg32 = K >> 5;
    const int g0 = (kg32 * my_sk) / total_sk;
    const int g1 = (kg32 * (my_sk + 1)) / total_sk;

    const bool v_lo = (n0 + g) < parts.total_n;
    const bool v_hi = (n0 + g + 8) < parts.total_n;
    const TfResolvedPart rp_lo = v_lo ? tf_resolve_bf16_part(parts, n0 + g) : TfResolvedPart{parts.p[0].w, nullptr, 0, 0, 0, 0};
    const TfResolvedPart rp_hi = v_hi ? tf_resolve_bf16_part(parts, n0 + g + 8) : TfResolvedPart{parts.p[0].w, nullptr, 0, 0, 0, 0};
    const uint4* w_lo = reinterpret_cast<const uint4*>(rp_lo.w + static_cast<size_t>(rp_lo.local_col) * K);
    const uint4* w_hi = reinterpret_cast<const uint4*>(rp_hi.w + static_cast<size_t>(rp_hi.local_col) * K);
    const bool x_ok = (g < M);
    const uint4* x_row = reinterpret_cast<const uint4*>(x + static_cast<size_t>(x_ok ? g : 0) * K);

    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    int gk = g0;
    if (gk < g1) {
        uint4 w0_lo = v_lo ? tf_ld_cs_u4(w_lo + gk * 4 + t) : make_uint4(0, 0, 0, 0);
        uint4 w0_hi = v_hi ? tf_ld_cs_u4(w_hi + gk * 4 + t) : make_uint4(0, 0, 0, 0);
        uint4 x0 = x_ok ? __ldg(x_row + gk * 4 + t) : make_uint4(0, 0, 0, 0);
#pragma unroll 1
        for (; gk + 1 < g1; ++gk) {
            const uint4 w1_lo = v_lo ? tf_ld_cs_u4(w_lo + (gk + 1) * 4 + t) : make_uint4(0, 0, 0, 0);
            const uint4 w1_hi = v_hi ? tf_ld_cs_u4(w_hi + (gk + 1) * 4 + t) : make_uint4(0, 0, 0, 0);
            const uint4 x1 = x_ok ? __ldg(x_row + (gk + 1) * 4 + t) : make_uint4(0, 0, 0, 0);
            uint32_t a0[4] = {w0_lo.x, w0_hi.x, w0_lo.y, w0_hi.y};
            uint32_t a1[4] = {w0_lo.z, w0_hi.z, w0_lo.w, w0_hi.w};
            mma(acc, a0, x0.x, x0.y);
            mma(acc, a1, x0.z, x0.w);
            w0_lo = w1_lo;
            w0_hi = w1_hi;
            x0 = x1;
        }
        uint32_t a0[4] = {w0_lo.x, w0_hi.x, w0_lo.y, w0_hi.y};
        uint32_t a1[4] = {w0_lo.z, w0_hi.z, w0_lo.w, w0_hi.w};
        mma(acc, a0, x0.x, x0.y);
        mma(acc, a1, x0.z, x0.w);
    }

    __shared__ float4 s_red[WK][32];
    __shared__ int s_is_last;
    s_red[warp][lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
    __syncthreads();
    if (warp != 0) return;

    float4 sum = s_red[0][lane];
#pragma unroll
    for (int w = 1; w < WK; ++w) {
        const float4 v = s_red[w][lane];
        sum.x += v.x;
        sum.y += v.y;
        sum.z += v.z;
        sum.w += v.w;
    }

    if (SK_INTER > 1) {
        float4* base_tile = reinterpret_cast<float4*>(part) + static_cast<size_t>(ntile) * SK_INTER * 32;
        tf_st_cg_f4(base_tile + slice * 32 + lane, sum);
        __threadfence();
        __syncwarp();
        if (lane == 0) {
            const int prev = atomicAdd(&counters[ntile], 1);
            const int last = (prev == SK_INTER - 1) ? 1 : 0;
            if (last) atomicExch(&counters[ntile], 0);
            s_is_last = last;
        }
        __syncwarp();
        if (!s_is_last) return;
        sum = make_float4(0.f, 0.f, 0.f, 0.f);
        for (int s = 0; s < SK_INTER; ++s) {
            const float4 v = tf_ld_cg_f4(base_tile + s * 32 + lane);
            sum.x += v.x;
            sum.y += v.y;
            sum.z += v.z;
            sum.w += v.w;
        }
    }

    auto store_elem = [&](int lr, int lc, float val) {
        if (lc < M && n0 + lr < parts.total_n) {
            const TfResolvedPart rp = (lr < 8) ? rp_lo : rp_hi;
            __nv_bfloat16* dst = rp.out ? reinterpret_cast<__nv_bfloat16*>(rp.out) : out;
            const int dst_ldo = rp.out ? rp.ldo : ldo;
            const int dst_col = (rp.out ? 0 : rp.col_off) + rp.local_col;
            const unsigned short bits = (act_mode == 1) ? tf_hc_act_s4_from_f32(val)
                                                        : __bfloat16_as_ushort(__float2bfloat16_rn(val));
            dst[static_cast<size_t>(lc) * dst_ldo + dst_col] = __ushort_as_bfloat16(bits);
        }
    };
    store_elem(g, 2 * t, sum.x);
    store_elem(g, 2 * t + 1, sum.y);
    store_elem(g + 8, 2 * t, sum.z);
    store_elem(g + 8, 2 * t + 1, sum.w);
#endif
}

extern "C" __device__ int tf_pdl_all = 1;
