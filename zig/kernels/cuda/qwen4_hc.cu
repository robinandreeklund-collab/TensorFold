#include "tf_pdl.cuh"
// Shared hyper-connection activation, pointwise, dense activation, and fused/vectorized 4-stream HC kernels;
// the original Flash Next image remains unchanged.
#include "common/glue_math.cuh"
#include "qwen4_moe_route.cuh"
#include <cuda_fp16.h>
#define TF_INLINE __device__ __forceinline__
#define TF_DATA
#define TF_INDEX unsigned long long
#define TF_FROM_BITS __uint_as_float
#define TF_TO_BITS __float_as_uint
#define TF_LDEXP ldexpf
#define TF_FMA __fmaf_rn
#define TF_HALF(bits) __half2float(__ushort_as_half(bits))
#include "../metal/core/weight_only.h"
__device__ __forceinline__ float hc_sigmoid(float x) {
    const float e = tf_glue::tf_exp(-fabsf(x));
    return x < 0 ? __fdiv_rn(e, __fadd_rn(1.0f,e)) : __fdiv_rn(1.0f, __fadd_rn(1.0f,e));
}
__device__ __forceinline__ float hc_silu(float x) {
    const float e = tf_glue::tf_exp(-fabsf(x));
    return __fdiv_rn(x < 0 ? __fmul_rn(x,e) : x, __fadd_rn(1.0f,e));
}
#define TF_HC_EXP tf_glue::tf_exp
#define TF_HC_SIGMOID hc_sigmoid
#define TF_HC_SILU hc_silu
#include "../metal/core/hc_activation.h"
template<int CONTROL>
__device__ __forceinline__ void hc_run(const unsigned short* x,unsigned short* out,int rows,int cols,int streams,int injection,int repeat) {
    const unsigned long long i=(unsigned long long)blockIdx.x*blockDim.x+threadIdx.x;
    const unsigned long long count=(unsigned long long)rows*cols;
    if(i>=count || (CONTROL==3 && i==count-1))return;
    unsigned short bits=tf_hc_activation(x[i],streams,injection);
    if(CONTROL==1 && isnan(tf_wo_bf(bits))) bits=0;
    if(CONTROL==2) bits=tf_wo_round(tf_wo_bf(bits)+float(repeat));
    out[i]=bits;
}
#define TF_HC_KERNEL(NAME,CONTROL) \
extern "C" __global__ void __launch_bounds__(256) NAME(const unsigned short* x,unsigned short* out,int rows,int cols,int streams,int injection,int repeat) { TF_PDL_TOP();hc_run<CONTROL>(x,out,rows,cols,streams,injection,repeat);}
TF_HC_KERNEL(qwen4_hc_activation,0)
TF_HC_KERNEL(qwen4_hc_activation_bad_nan,1)
TF_HC_KERNEL(qwen4_hc_activation_bad_repeat,2)
TF_HC_KERNEL(qwen4_hc_activation_bad_tail,3)

template<int CONTROL>
__device__ __forceinline__ void hc_pointwise(const unsigned short* x,const unsigned short* branch,const unsigned short* gate,
    unsigned short* out,int rows,int hidden,int streams,int op,int round_mid,int gate_stride,int gate_dim,int repeat) {
    const unsigned long long i=(unsigned long long)blockIdx.x*blockDim.x+threadIdx.x;
    const unsigned long long count=(unsigned long long)rows*hidden*(op==0?streams:1);
    if(i>=count || (CONTROL==3 && i==count-1))return;
    unsigned short bits;
    if(op==0) {
        unsigned long long row, d, s;
        if(count<=0xffffffffull && (hidden&(hidden-1))==0 && (streams&(streams-1))==0) {
            const unsigned idx=static_cast<unsigned>(i);
            const unsigned h_shift=static_cast<unsigned>(__ffs(hidden)-1);
            const unsigned s_shift=static_cast<unsigned>(__ffs(streams)-1);
            d=idx&static_cast<unsigned>(hidden-1);
            s=(idx>>h_shift)&static_cast<unsigned>(streams-1);
            row=idx>>(h_shift+s_shift);
        } else if(count<=0xffffffffull) {
            const unsigned idx=static_cast<unsigned>(i);
            const unsigned uh=static_cast<unsigned>(hidden);
            const unsigned us=static_cast<unsigned>(streams);
            const unsigned q=idx/uh;
            d=idx-q*uh;
            row=q/us;
            s=q-static_cast<unsigned>(row)*us;
        } else {
            row=i/(hidden*streams);
            d=i%hidden;
            s=(i/hidden)%streams;
        }
        bits=tf_hc_branch(x[i],branch[row*hidden+d],gate[row*streams+s],round_mid);
    } else {
        unsigned long long row, d, at;
        if(count<=0xffffffffull && (hidden&(hidden-1))==0) {
            const unsigned idx=static_cast<unsigned>(i);
            const unsigned h_shift=static_cast<unsigned>(__ffs(hidden)-1);
            d=idx&static_cast<unsigned>(hidden-1);
            row=idx>>h_shift;
            if(gate_dim>0 && (gate_dim&(gate_dim-1))==0) {
                const unsigned gd_shift=static_cast<unsigned>(__ffs(gate_dim)-1);
                at=row*static_cast<unsigned>(gate_stride)+((d>>gd_shift)<<(gd_shift+1))+static_cast<unsigned>(gate_dim)+(d&static_cast<unsigned>(gate_dim-1));
            } else {
                at=gate_dim>0?row*gate_stride+(d/gate_dim)*(2*gate_dim)+gate_dim+d%gate_dim:i;
            }
        } else {
            row=i/hidden;
            d=i%hidden;
            at=gate_dim>0?row*gate_stride+(d/gate_dim)*(2*gate_dim)+gate_dim+d%gate_dim:i;
        }
        bits=tf_hc_output_gate(x[i],branch[at],round_mid);
    }
    if(CONTROL==1 && isnan(tf_wo_bf(bits)))bits=0;
    if(CONTROL==2)bits=tf_wo_round(tf_wo_bf(bits)+float(repeat));
    out[i]=bits;
}
#define TF_HC_POINTWISE(NAME,CONTROL) \
extern "C" __global__ void __launch_bounds__(256) NAME(const unsigned short* x,const unsigned short* branch,const unsigned short* gate,unsigned short* out,int rows,int hidden,int streams,int op,int round_mid,int gate_stride,int gate_dim,int repeat) { TF_PDL_TOP();hc_pointwise<CONTROL>(x,branch,gate,out,rows,hidden,streams,op,round_mid,gate_stride,gate_dim,repeat);}
TF_HC_POINTWISE(qwen4_hc_pointwise,0)
TF_HC_POINTWISE(qwen4_hc_pointwise_bad_nan,1)
TF_HC_POINTWISE(qwen4_hc_pointwise_bad_repeat,2)
TF_HC_POINTWISE(qwen4_hc_pointwise_bad_tail,3)

// ---------------------------------------------------------------------------
// Fused & vectorized 4-stream HC kernels (128-bit uint4/float4, single-pass).
// Placed before qwen4_dense_run so qwen4_ple_cuda_host.zig slices only the dense tail.
// ---------------------------------------------------------------------------

// Single-barrier serial warp sum (bit-exact with tf_common::block_sum_serial when `scratch` is not reused).
__device__ __forceinline__ float hc_block_sum_serial_once(float v, float* scratch) {
    v = tf_common::warp_sum(v);
    const int warps = blockDim.x >> 5;
    if ((threadIdx.x & 31) == 0) scratch[threadIdx.x >> 5] = v;
    __syncthreads();
    float total = 0.0f;
#pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < warps) total = __fadd_rn(total, scratch[w]);
    }
    return total;
}

__device__ __forceinline__ void hc_unpack4(const uint2& u, float* f) {
    const __nv_bfloat162* h = reinterpret_cast<const __nv_bfloat162*>(&u);
    const float2 t0 = __bfloat1622float2(h[0]);
    const float2 t1 = __bfloat1622float2(h[1]);
    f[0] = t0.x; f[1] = t0.y; f[2] = t1.x; f[3] = t1.y;
}

__device__ __forceinline__ uint2 hc_pack4(const float* f) {
    uint2 u;
    __nv_bfloat162* h = reinterpret_cast<__nv_bfloat162*>(&u);
    h[0] = __floats2bfloat162_rn(f[0], f[1]);
    h[1] = __floats2bfloat162_rn(f[2], f[3]);
    return u;
}

__device__ __forceinline__ float hc_fast_rcp_approx(float x) {
    float r;
    asm("rcp.approx.f32 %0, %1;" : "=f"(r) : "f"(x));
    return r;
}

__device__ __forceinline__ uint4 hc_ld_cs_u4(const uint4* p) {
    uint4 v;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

__device__ __forceinline__ void hc_st_cs_u4(uint4* p, uint4 v) {
    asm volatile("st.global.cs.v4.u32 [%0], {%1, %2, %3, %4};"
                 :: "l"(p), "r"(v.x), "r"(v.y), "r"(v.z), "r"(v.w));
}

// Exhaustively verified 0 / 65,536 BF16 diffs vs reference hc_act_elem(x, 4, injection) on sm_80/sm_86.
__device__ __forceinline__ unsigned short hc_act_elem_s4_fast(unsigned short x, int injection) {
    if (x == 0xbc80u) return injection ? 0x3f80u : 0xbb00u;
    const float xf = tf_wo_bf(x);
    const float d = tf_wo_bf(tf_wo_round(__fmul_rn(xf, 0.25f)));
    const float e = __expf(-fabsf(d));
    const float inv = __frcp_rn(__fadd_rn(1.0f, e));
    if (injection) {
        const float num = (d < 0.0f) ? e : 1.0f;
        const float sig = tf_wo_bf(tf_wo_round(__fmul_rn(num, inv)));
        return tf_wo_round(__fmul_rn(2.0f, sig));
    }
    const float num = (d < 0.0f) ? __fmul_rn(d, e) : d;
    return tf_wo_round(__fmul_rn(num, inv));
}

__device__ __forceinline__ unsigned short hc_act_elem(unsigned short x, int streams, int injection) {
    if (streams == 4) return hc_act_elem_s4_fast(x, injection);
    const float xf = tf_wo_bf(x);
    const float divided = tf_wo_bf(tf_wo_round(xf / float(streams)));
    const float value = injection ? 2.0f * tf_wo_bf(tf_wo_round(hc_sigmoid(divided))) : hc_silu(divided);
    return tf_wo_round(value);
}

// Exhaustively verified 0 / 65,536 BF16 diffs vs tf_glue::rbf(tf_glue::tf_sigmoid(x)) on sm_80/sm_86.
__device__ __forceinline__ float hc_fast_sig_bf16(float x) {
    return tf_glue::rbf(hc_fast_rcp_approx(__fadd_rn(1.0f, __expf(-x))));
}

// Single-pass RMSNorm over [rows, S, D]: eliminates global `sums` writes and second HBM read of H for D <= 2048.
// Grid: (rows, S), Block: 256.
extern "C" __global__ void __launch_bounds__(256) qwen4_hc_norm_single(
    const __nv_bfloat16* __restrict__ H,
    const float* __restrict__ SCALE,
    __nv_bfloat16* __restrict__ OUT,
    float eps, int D, int S) { TF_PDL_TOP();
    __shared__ float red[8];
    const int r = blockIdx.x, s = blockIdx.y, t = threadIdx.x;
    const size_t base = (static_cast<size_t>(r) * S + s) * D;
    const size_t sbase = static_cast<size_t>(s) * D;
    const bool vec_ok = ((D & 7) == 0) &&
                        (((reinterpret_cast<uintptr_t>(H + base) |
                           reinterpret_cast<uintptr_t>(OUT + base) |
                           reinterpret_cast<uintptr_t>(SCALE + sbase)) & 15u) == 0u);

    if (vec_ok && D <= 2048) {
        const int off = t * 8;
        float x[8];
        float4 g0, g1;
        float ss = 0.0f;
        if (off < D) {
            const uint4 raw = *reinterpret_cast<const uint4*>(H + base + off);
            // Prefetch SCALE before the block reduction barrier to overlap memory latency.
            g0 = *reinterpret_cast<const float4*>(SCALE + sbase + off);
            g1 = *reinterpret_cast<const float4*>(SCALE + sbase + off + 4);
            tf_common::unpack8(raw, x);
#pragma unroll
            for (int k = 0; k < 8; ++k) ss = __fadd_rn(ss, __fmul_rn(x[k], x[k]));
        }
        const float total = hc_block_sum_serial_once(ss, red);
        const float rinv = tf_common::rms_scale(total, D, eps);
        if (off < D) {
            float y[8];
            y[0] = __fmul_rn(__fmul_rn(x[0], rinv), g0.x);
            y[1] = __fmul_rn(__fmul_rn(x[1], rinv), g0.y);
            y[2] = __fmul_rn(__fmul_rn(x[2], rinv), g0.z);
            y[3] = __fmul_rn(__fmul_rn(x[3], rinv), g0.w);
            y[4] = __fmul_rn(__fmul_rn(x[4], rinv), g1.x);
            y[5] = __fmul_rn(__fmul_rn(x[5], rinv), g1.y);
            y[6] = __fmul_rn(__fmul_rn(x[6], rinv), g1.z);
            y[7] = __fmul_rn(__fmul_rn(x[7], rinv), g1.w);
            *reinterpret_cast<uint4*>(OUT + base + off) = tf_common::pack8(y);
        }
        return;
    }

    if (vec_ok) {
        float ss = 0.0f;
        for (int off = t * 8; off < D; off += 256 * 8) {
            const uint4 raw = *reinterpret_cast<const uint4*>(H + base + off);
            float x[8];
            tf_common::unpack8(raw, x);
#pragma unroll
            for (int k = 0; k < 8; ++k) ss = __fadd_rn(ss, __fmul_rn(x[k], x[k]));
        }
        const float total = hc_block_sum_serial_once(ss, red);
        const float rinv = tf_common::rms_scale(total, D, eps);
        for (int off = t * 8; off < D; off += 256 * 8) {
            const uint4 raw = *reinterpret_cast<const uint4*>(H + base + off);
            float x[8];
            tf_common::unpack8(raw, x);
            const float4 g0 = *reinterpret_cast<const float4*>(SCALE + sbase + off);
            const float4 g1 = *reinterpret_cast<const float4*>(SCALE + sbase + off + 4);
            float y[8];
            y[0] = __fmul_rn(__fmul_rn(x[0], rinv), g0.x);
            y[1] = __fmul_rn(__fmul_rn(x[1], rinv), g0.y);
            y[2] = __fmul_rn(__fmul_rn(x[2], rinv), g0.z);
            y[3] = __fmul_rn(__fmul_rn(x[3], rinv), g0.w);
            y[4] = __fmul_rn(__fmul_rn(x[4], rinv), g1.x);
            y[5] = __fmul_rn(__fmul_rn(x[5], rinv), g1.y);
            y[6] = __fmul_rn(__fmul_rn(x[6], rinv), g1.z);
            y[7] = __fmul_rn(__fmul_rn(x[7], rinv), g1.w);
            *reinterpret_cast<uint4*>(OUT + base + off) = tf_common::pack8(y);
        }
        return;
    }

    float ss = 0.0f;
    for (int d = t; d < D; d += 256) {
        const float v = tf_glue::bf(H[base + d]);
        ss = __fadd_rn(ss, __fmul_rn(v, v));
    }
    const float total = hc_block_sum_serial_once(ss, red);
    const float rinv = tf_common::rms_scale(total, D, eps);
    for (int d = t; d < D; d += 256) {
        OUT[base + d] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(tf_glue::bf(H[base + d]), rinv), SCALE[sbase + d]));
    }
}

// Single-pass vectorized HC stream mix: MIXED[r, d] = rbf(sum_s rbf(rbf(sigmoid(UP[r,s,d])) * NORMED[r,s,d]) / S).
// Dispatches vec8 (uint4), vec4 (uint2), vec2 (uint32_t), or scalar cleanly from (gridDim.y * blockDim.x) vs D.
extern "C" __global__ void __launch_bounds__(256) qwen4_hc_mix_vec(
    const __nv_bfloat16* __restrict__ UP,
    const __nv_bfloat16* __restrict__ NORMED,
    __nv_bfloat16* __restrict__ MIXED,
    int D, int S) { TF_PDL_TOP();
    const int r = blockIdx.x;
    const int tid_row = blockIdx.y * blockDim.x + threadIdx.x;
    const int t_row = gridDim.y * blockDim.x;
    const uintptr_t ptr_or = reinterpret_cast<uintptr_t>(UP) |
                             reinterpret_cast<uintptr_t>(NORMED) |
                             reinterpret_cast<uintptr_t>(MIXED);
    const float inv_s = static_cast<float>(S);

    // Path 1: 128-bit uint4 (8 BF16 elements/thread) — ideal for prefill / large rows.
    if ((D & 7) == 0 && (ptr_or & 15u) == 0u && t_row * 4 < D) {
        const int d0 = tid_row * 8;
        if (d0 >= D) return;
        const size_t row_base = static_cast<size_t>(r) * S * D + d0;
        float total[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        if (S == 4) {
            // 2-deep software-pipelined streaming uint4 loads across all 4 streams.
            uint4 u_cur = hc_ld_cs_u4(reinterpret_cast<const uint4*>(UP + row_base));
            uint4 n_cur = hc_ld_cs_u4(reinterpret_cast<const uint4*>(NORMED + row_base));
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                uint4 u_nxt, n_nxt;
                if (s + 1 < 4) {
                    const size_t nxt = row_base + static_cast<size_t>(s + 1) * D;
                    u_nxt = hc_ld_cs_u4(reinterpret_cast<const uint4*>(UP + nxt));
                    n_nxt = hc_ld_cs_u4(reinterpret_cast<const uint4*>(NORMED + nxt));
                }
                float u[8], n[8];
                tf_common::unpack8(u_cur, u);
                tf_common::unpack8(n_cur, n);
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float sig = hc_fast_sig_bf16(u[k]);
                    total[k] = __fadd_rn(total[k], tf_glue::rbf(__fmul_rn(sig, n[k])));
                }
                if (s + 1 < 4) { u_cur = u_nxt; n_cur = n_nxt; }
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) total[k] = __fmul_rn(total[k], 0.25f);
        } else {
            for (int s = 0; s < S; ++s) {
                const size_t at = row_base + static_cast<size_t>(s) * D;
                const uint4 uraw = *reinterpret_cast<const uint4*>(UP + at);
                const uint4 nraw = *reinterpret_cast<const uint4*>(NORMED + at);
                float u[8], n[8];
                tf_common::unpack8(uraw, u);
                tf_common::unpack8(nraw, n);
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    const float sig = hc_fast_sig_bf16(u[k]);
                    total[k] = __fadd_rn(total[k], tf_glue::rbf(__fmul_rn(sig, n[k])));
                }
            }
#pragma unroll
            for (int k = 0; k < 8; ++k) total[k] = __fdiv_rn(total[k], inv_s);
        }
        *reinterpret_cast<uint4*>(MIXED + static_cast<size_t>(r) * D + d0) = tf_common::pack8(total);
        return;
    }

    // Path 2: 64-bit uint2 (4 BF16 elements/thread) — ideal for medium batches (c=8..16).
    if ((D & 3) == 0 && (ptr_or & 7u) == 0u && t_row * 2 < D) {
        const int d0 = tid_row * 4;
        if (d0 >= D) return;
        const size_t row_base = static_cast<size_t>(r) * S * D + d0;
        float total[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (S == 4) {
            const uint2 u0 = *reinterpret_cast<const uint2*>(UP + row_base);
            const uint2 n0 = *reinterpret_cast<const uint2*>(NORMED + row_base);
            const uint2 u1 = *reinterpret_cast<const uint2*>(UP + row_base + D);
            const uint2 n1 = *reinterpret_cast<const uint2*>(NORMED + row_base + D);
            const uint2 u2 = *reinterpret_cast<const uint2*>(UP + row_base + 2 * D);
            const uint2 n2 = *reinterpret_cast<const uint2*>(NORMED + row_base + 2 * D);
            const uint2 u3 = *reinterpret_cast<const uint2*>(UP + row_base + 3 * D);
            const uint2 n3 = *reinterpret_cast<const uint2*>(NORMED + row_base + 3 * D);
            const uint2 us[4] = {u0, u1, u2, u3};
            const uint2 ns[4] = {n0, n1, n2, n3};
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                float u[4], n[4];
                hc_unpack4(us[s], u);
                hc_unpack4(ns[s], n);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float sig = hc_fast_sig_bf16(u[k]);
                    total[k] = __fadd_rn(total[k], tf_glue::rbf(__fmul_rn(sig, n[k])));
                }
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) total[k] = __fmul_rn(total[k], 0.25f);
        } else {
            for (int s = 0; s < S; ++s) {
                const size_t at = row_base + static_cast<size_t>(s) * D;
                const uint2 uraw = *reinterpret_cast<const uint2*>(UP + at);
                const uint2 nraw = *reinterpret_cast<const uint2*>(NORMED + at);
                float u[4], n[4];
                hc_unpack4(uraw, u);
                hc_unpack4(nraw, n);
#pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float sig = hc_fast_sig_bf16(u[k]);
                    total[k] = __fadd_rn(total[k], tf_glue::rbf(__fmul_rn(sig, n[k])));
                }
            }
#pragma unroll
            for (int k = 0; k < 4; ++k) total[k] = __fdiv_rn(total[k], inv_s);
        }
        *reinterpret_cast<uint2*>(MIXED + static_cast<size_t>(r) * D + d0) = hc_pack4(total);
        return;
    }

    // Path 3: 32-bit packed bf16x2 (2 BF16 elements/thread) — ideal for low-latency decode (c=1..4).
    if ((D & 1) == 0 && (ptr_or & 3u) == 0u && t_row < D) {
        const int d0 = tid_row * 2;
        if (d0 >= D) return;
        const size_t row_base = static_cast<size_t>(r) * S * D + d0;
        float t0 = 0.0f, t1 = 0.0f;
        if (S == 4) {
            const __nv_bfloat162 u0 = *reinterpret_cast<const __nv_bfloat162*>(UP + row_base);
            const __nv_bfloat162 n0 = *reinterpret_cast<const __nv_bfloat162*>(NORMED + row_base);
            const __nv_bfloat162 u1 = *reinterpret_cast<const __nv_bfloat162*>(UP + row_base + D);
            const __nv_bfloat162 n1 = *reinterpret_cast<const __nv_bfloat162*>(NORMED + row_base + D);
            const __nv_bfloat162 u2 = *reinterpret_cast<const __nv_bfloat162*>(UP + row_base + 2 * D);
            const __nv_bfloat162 n2 = *reinterpret_cast<const __nv_bfloat162*>(NORMED + row_base + 2 * D);
            const __nv_bfloat162 u3 = *reinterpret_cast<const __nv_bfloat162*>(UP + row_base + 3 * D);
            const __nv_bfloat162 n3 = *reinterpret_cast<const __nv_bfloat162*>(NORMED + row_base + 3 * D);
            const __nv_bfloat162 us[4] = {u0, u1, u2, u3};
            const __nv_bfloat162 ns[4] = {n0, n1, n2, n3};
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float2 uf = __bfloat1622float2(us[s]);
                const float2 nf = __bfloat1622float2(ns[s]);
                t0 = __fadd_rn(t0, tf_glue::rbf(__fmul_rn(hc_fast_sig_bf16(uf.x), nf.x)));
                t1 = __fadd_rn(t1, tf_glue::rbf(__fmul_rn(hc_fast_sig_bf16(uf.y), nf.y)));
            }
            t0 = __fmul_rn(t0, 0.25f);
            t1 = __fmul_rn(t1, 0.25f);
        } else {
            for (int s = 0; s < S; ++s) {
                const size_t at = row_base + static_cast<size_t>(s) * D;
                const float2 uf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(UP + at));
                const float2 nf = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(NORMED + at));
                t0 = __fadd_rn(t0, tf_glue::rbf(__fmul_rn(hc_fast_sig_bf16(uf.x), nf.x)));
                t1 = __fadd_rn(t1, tf_glue::rbf(__fmul_rn(hc_fast_sig_bf16(uf.y), nf.y)));
            }
            t0 = __fdiv_rn(t0, inv_s);
            t1 = __fdiv_rn(t1, inv_s);
        }
        *reinterpret_cast<__nv_bfloat162*>(MIXED + static_cast<size_t>(r) * D + d0) = __floats2bfloat162_rn(t0, t1);
        return;
    }

    const int d = tid_row;
    if (d >= D) return;
    float total = 0.0f;
    for (int s = 0; s < S; ++s) {
        const size_t at = (static_cast<size_t>(r) * S + s) * D + d;
        const float sig = hc_fast_sig_bf16(tf_glue::bf(UP[at]));
        total = __fadd_rn(total, tf_glue::rbf(__fmul_rn(sig, tf_glue::bf(NORMED[at]))));
    }
    MIXED[static_cast<size_t>(r) * D + d] = __float2bfloat16_rn(S == 4 ? __fmul_rn(total, 0.25f) : __fdiv_rn(total, inv_s));
}

// Vectorized multi-stream branch writeback: reads BRANCH once per column group and updates all S streams via uint4.
// Eliminates shared memory and __syncthreads() when S == 4 by broadcasting the 8-byte gate row directly from L1.
extern "C" __global__ void __launch_bounds__(256) qwen4_hc_writeback_vec(
    const __nv_bfloat16* __restrict__ X,
    const __nv_bfloat16* __restrict__ BRANCH,
    const __nv_bfloat16* __restrict__ GATE,
    __nv_bfloat16* __restrict__ OUT,
    int D, int S, int round_mid) { TF_PDL_TOP();
    const int r = blockIdx.x;
    const int tid_row = blockIdx.y * blockDim.x + threadIdx.x;
    const bool vec_ok = ((D & 7) == 0) &&
                        (((reinterpret_cast<uintptr_t>(X) |
                           reinterpret_cast<uintptr_t>(BRANCH) |
                           reinterpret_cast<uintptr_t>(OUT)) & 15u) == 0u) &&
                        (static_cast<int>(gridDim.y * blockDim.x) < D);

    const bool do_round = (round_mid & 1) != 0;
    const bool do_inj_act = (round_mid & 2) != 0;

    if (vec_ok && S == 4) {
        const int d0 = tid_row * 8;
        if (d0 >= D) return;
        const __nv_bfloat16* gptr = GATE + static_cast<size_t>(r) * 4;
        float g[4];
        if (do_inj_act) {
#pragma unroll
            for (int s = 0; s < 4; ++s) g[s] = tf_wo_bf(hc_act_elem(__bfloat16_as_ushort(gptr[s]), 4, 1));
        } else if ((reinterpret_cast<uintptr_t>(gptr) & 7u) == 0u) {
            hc_unpack4(*reinterpret_cast<const uint2*>(gptr), g);
        } else {
#pragma unroll
            for (int s = 0; s < 4; ++s) g[s] = tf_glue::bf(gptr[s]);
        }
        const uint4 braw = *reinterpret_cast<const uint4*>(BRANCH + static_cast<size_t>(r) * D + d0);
        float b[8];
        tf_common::unpack8(braw, b);
        const size_t row_base = static_cast<size_t>(r) * 4 * D + d0;
        if (do_round) {
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const size_t at = row_base + static_cast<size_t>(s) * D;
                const uint4 xraw = *reinterpret_cast<const uint4*>(X + at);
                float h[8], y[8];
                tf_common::unpack8(xraw, h);
                const float gs = g[s];
#pragma unroll
                for (int k = 0; k < 8; ++k) y[k] = __fadd_rn(h[k], tf_glue::rbf(__fmul_rn(b[k], gs)));
                *reinterpret_cast<uint4*>(OUT + at) = tf_common::pack8(y);
            }
        } else {
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const size_t at = row_base + static_cast<size_t>(s) * D;
                const uint4 xraw = *reinterpret_cast<const uint4*>(X + at);
                float h[8], y[8];
                tf_common::unpack8(xraw, h);
                const float gs = g[s];
#pragma unroll
                for (int k = 0; k < 8; ++k) y[k] = __fmaf_rn(b[k], gs, h[k]);
                *reinterpret_cast<uint4*>(OUT + at) = tf_common::pack8(y);
            }
        }
        return;
    }

    __shared__ float sg[8];
    if (threadIdx.x < S) {
        const unsigned short raw_g = __bfloat16_as_ushort(GATE[static_cast<size_t>(r) * S + threadIdx.x]);
        sg[threadIdx.x] = do_inj_act ? tf_wo_bf(hc_act_elem(raw_g, S, 1)) : tf_wo_bf(raw_g);
    }
    __syncthreads();

    if (vec_ok) {
        const int d0 = tid_row * 8;
        if (d0 >= D) return;
        const uint4 braw = *reinterpret_cast<const uint4*>(BRANCH + static_cast<size_t>(r) * D + d0);
        float b[8];
        tf_common::unpack8(braw, b);
        for (int s = 0; s < S; ++s) {
            const size_t at = (static_cast<size_t>(r) * S + s) * D + d0;
            const uint4 xraw = *reinterpret_cast<const uint4*>(X + at);
            float h[8], y[8];
            tf_common::unpack8(xraw, h);
            const float g = sg[s];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                y[k] = do_round ? __fadd_rn(h[k], tf_glue::rbf(__fmul_rn(b[k], g))) : __fmaf_rn(b[k], g, h[k]);
            }
            *reinterpret_cast<uint4*>(OUT + at) = tf_common::pack8(y);
        }
        return;
    }

    const int d = tid_row;
    if (d >= D) return;
    const float bv = tf_glue::bf(BRANCH[static_cast<size_t>(r) * D + d]);
    for (int s = 0; s < S; ++s) {
        const size_t at = (static_cast<size_t>(r) * S + s) * D + d;
        const float hv = tf_glue::bf(X[at]);
        const float g = sg[s];
        const float y = do_round ? __fadd_rn(hv, tf_glue::rbf(__fmul_rn(bv, g))) : __fmaf_rn(bv, g, hv);
        OUT[at] = __float2bfloat16_rn(y);
    }
}

// Ultra-fused writeback + next-boundary RMSNorm: collapses writeback + hc_sum + hc_norm (3 launches -> 1 launch)
// and keeps updated H in registers for D <= 2048 so H_OUT is never re-read from HBM. Supports H_OUT == H_IN.
// Grid: (rows, S), Block: 256.
extern "C" __global__ void __launch_bounds__(256) qwen4_hc_writeback_norm_fused(
    const __nv_bfloat16* __restrict__ H_IN,
    const __nv_bfloat16* __restrict__ BRANCH,
    const __nv_bfloat16* __restrict__ GATE,
    const float* __restrict__ SCALE,
    __nv_bfloat16* __restrict__ H_OUT,
    __nv_bfloat16* __restrict__ NORM_OUT,
    float eps, int D, int S, int round_mid) { TF_PDL_TOP();
    __shared__ float red[4][8];
    const int r = blockIdx.x, t = threadIdx.x;
    const bool do_round = (round_mid & 1) != 0;
    const bool do_inj_act = (round_mid & 2) != 0;

    // 1-CTA-per-row 4-stream fused path (gridDim.y == 1, S == 4, D <= 2048): reads BRANCH once (4x bandwidth savings).
    if (gridDim.y == 1 && S == 4 && (D & 7) == 0 && D <= 2048) {
        const size_t row_base = static_cast<size_t>(r) * 4 * D;
        const size_t bbase = static_cast<size_t>(r) * D;
        const bool aligned16 = (((reinterpret_cast<uintptr_t>(H_IN + row_base) |
                                  reinterpret_cast<uintptr_t>(BRANCH + bbase) |
                                  reinterpret_cast<uintptr_t>(H_OUT + row_base) |
                                  reinterpret_cast<uintptr_t>(NORM_OUT + row_base) |
                                  reinterpret_cast<uintptr_t>(SCALE)) & 15u) == 0u);
        if (aligned16) {
            const int off = t * 8;
            float gs[4];
            const unsigned short* gptr = reinterpret_cast<const unsigned short*>(GATE + static_cast<size_t>(r) * 4);
#pragma unroll
            for (int si = 0; si < 4; ++si) {
                gs[si] = do_inj_act ? tf_wo_bf(hc_act_elem_s4_fast(gptr[si], 1)) : tf_wo_bf(gptr[si]);
            }
            float b[8];
            if (off < D) {
                const uint4 braw = hc_ld_cs_u4(reinterpret_cast<const uint4*>(BRANCH + bbase + off));
                tf_common::unpack8(braw, b);
            }
            uint4 h_cur = (off < D) ? hc_ld_cs_u4(reinterpret_cast<const uint4*>(H_IN + row_base + off))
                                    : make_uint4(0, 0, 0, 0);
#pragma unroll
            for (int si = 0; si < 4; ++si) {
                const size_t base = row_base + static_cast<size_t>(si) * D;
                const size_t sbase = static_cast<size_t>(si) * D;
                uint4 h_nxt;
                if (si + 1 < 4 && off < D) {
                    h_nxt = hc_ld_cs_u4(reinterpret_cast<const uint4*>(H_IN + row_base + static_cast<size_t>(si + 1) * D + off));
                }
                float hnew[8];
                float4 g0, g1;
                float ss = 0.0f;
                if (off < D) {
                    g0 = __ldg(reinterpret_cast<const float4*>(SCALE + sbase + off));
                    g1 = __ldg(reinterpret_cast<const float4*>(SCALE + sbase + off + 4));
                    float h[8];
                    tf_common::unpack8(h_cur, h);
                    const float g = gs[si];
                    if (do_round) {
#pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            hnew[k] = tf_glue::rbf(__fadd_rn(h[k], tf_glue::rbf(__fmul_rn(b[k], g))));
                            ss = __fadd_rn(ss, __fmul_rn(hnew[k], hnew[k]));
                        }
                    } else {
#pragma unroll
                        for (int k = 0; k < 8; ++k) {
                            hnew[k] = tf_glue::rbf(__fmaf_rn(b[k], g, h[k]));
                            ss = __fadd_rn(ss, __fmul_rn(hnew[k], hnew[k]));
                        }
                    }
                    hc_st_cs_u4(reinterpret_cast<uint4*>(H_OUT + base + off), tf_common::pack8(hnew));
                }
                const float total = hc_block_sum_serial_once(ss, red[si]);
                const float rinv = tf_common::rms_scale(total, D, eps);
                if (off < D) {
                    float y[8];
                    y[0] = __fmul_rn(__fmul_rn(hnew[0], rinv), g0.x);
                    y[1] = __fmul_rn(__fmul_rn(hnew[1], rinv), g0.y);
                    y[2] = __fmul_rn(__fmul_rn(hnew[2], rinv), g0.z);
                    y[3] = __fmul_rn(__fmul_rn(hnew[3], rinv), g0.w);
                    y[4] = __fmul_rn(__fmul_rn(hnew[4], rinv), g1.x);
                    y[5] = __fmul_rn(__fmul_rn(hnew[5], rinv), g1.y);
                    y[6] = __fmul_rn(__fmul_rn(hnew[6], rinv), g1.z);
                    y[7] = __fmul_rn(__fmul_rn(hnew[7], rinv), g1.w);
                    *reinterpret_cast<uint4*>(NORM_OUT + base + off) = tf_common::pack8(y);
                }
                if (si + 1 < 4) h_cur = h_nxt;
            }
            return;
        }
    }

    const int s = blockIdx.y;
    const unsigned short raw_g = __bfloat16_as_ushort(GATE[static_cast<size_t>(r) * S + s]);
    const float g = do_inj_act ? tf_wo_bf(hc_act_elem(raw_g, S, 1)) : tf_wo_bf(raw_g);
    const size_t base = (static_cast<size_t>(r) * S + s) * D;
    const size_t bbase = static_cast<size_t>(r) * D;
    const size_t sbase = static_cast<size_t>(s) * D;
    const bool vec_ok = ((D & 7) == 0) &&
                        (((reinterpret_cast<uintptr_t>(H_IN + base) |
                           reinterpret_cast<uintptr_t>(BRANCH + bbase) |
                           reinterpret_cast<uintptr_t>(H_OUT + base) |
                           reinterpret_cast<uintptr_t>(NORM_OUT + base) |
                           reinterpret_cast<uintptr_t>(SCALE + sbase)) & 15u) == 0u);

    if (vec_ok && D <= 2048) {
        const int off = t * 8;
        float hnew[8];
        float4 g0, g1;
        float ss = 0.0f;
        if (off < D) {
            const uint4 hraw = __ldg(reinterpret_cast<const uint4*>(H_IN + base + off));
            const uint4 braw = __ldg(reinterpret_cast<const uint4*>(BRANCH + bbase + off));
            // Issue SCALE prefetch before writeback math & reduction barrier.
            g0 = __ldg(reinterpret_cast<const float4*>(SCALE + sbase + off));
            g1 = __ldg(reinterpret_cast<const float4*>(SCALE + sbase + off + 4));
            float h[8], b[8];
            tf_common::unpack8(hraw, h);
            tf_common::unpack8(braw, b);
            if (do_round) {
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    hnew[k] = tf_glue::rbf(__fadd_rn(h[k], tf_glue::rbf(__fmul_rn(b[k], g))));
                    ss = __fadd_rn(ss, __fmul_rn(hnew[k], hnew[k]));
                }
            } else {
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    hnew[k] = tf_glue::rbf(__fmaf_rn(b[k], g, h[k]));
                    ss = __fadd_rn(ss, __fmul_rn(hnew[k], hnew[k]));
                }
            }
            *reinterpret_cast<uint4*>(H_OUT + base + off) = tf_common::pack8(hnew);
        }
        const float total = hc_block_sum_serial_once(ss, red[0]);
        const float rinv = tf_common::rms_scale(total, D, eps);
        if (off < D) {
            float y[8];
            y[0] = __fmul_rn(__fmul_rn(hnew[0], rinv), g0.x);
            y[1] = __fmul_rn(__fmul_rn(hnew[1], rinv), g0.y);
            y[2] = __fmul_rn(__fmul_rn(hnew[2], rinv), g0.z);
            y[3] = __fmul_rn(__fmul_rn(hnew[3], rinv), g0.w);
            y[4] = __fmul_rn(__fmul_rn(hnew[4], rinv), g1.x);
            y[5] = __fmul_rn(__fmul_rn(hnew[5], rinv), g1.y);
            y[6] = __fmul_rn(__fmul_rn(hnew[6], rinv), g1.z);
            y[7] = __fmul_rn(__fmul_rn(hnew[7], rinv), g1.w);
            *reinterpret_cast<uint4*>(NORM_OUT + base + off) = tf_common::pack8(y);
        }
        return;
    }

    float ss = 0.0f;
    for (int d = t; d < D; d += 256) {
        const float hv = tf_glue::bf(H_IN[base + d]);
        const float bv = tf_glue::bf(BRANCH[bbase + d]);
        const float v = do_round ? __fadd_rn(hv, tf_glue::rbf(__fmul_rn(bv, g))) : __fmaf_rn(bv, g, hv);
        const float r_v = tf_glue::rbf(v);
        H_OUT[base + d] = __float2bfloat16_rn(r_v);
        ss = __fadd_rn(ss, __fmul_rn(r_v, r_v));
    }
    const float total = hc_block_sum_serial_once(ss, red[0]);
    const float rinv = tf_common::rms_scale(total, D, eps);
    for (int d = t; d < D; d += 256) {
        NORM_OUT[base + d] = __float2bfloat16_rn(__fmul_rn(__fmul_rn(tf_glue::bf(H_OUT[base + d]), rinv), SCALE[sbase + d]));
    }
}

// Fused MoE FP32 top-8 mix + HC residual writeback + next-boundary RMSNorm (0-bit exact with q4_mix_f32 + qwen4_hc_writeback_norm_fused).
// Eliminates the intermediate [rows, D] BF16 branch buffer write/read and 40 kernel launches/round.
// Requires D % 8 == 0, D <= 2048, S == 4, 16-byte aligned pointers; Grid: (rows, S) or (rows, 1), Block: 256.
extern "C" __global__ void __launch_bounds__(256) qwen4_moe_mix_hc_writeback_norm_fused(
    const float* __restrict__ EXPERTS_F32,
    const __nv_bfloat16* __restrict__ WEIGHTS,
    const __nv_bfloat16* __restrict__ SHARED,
    const __nv_bfloat16* __restrict__ SHARED_GATE,
    const __nv_bfloat16* __restrict__ H_IN,
    const __nv_bfloat16* __restrict__ HC_GATE,
    const float* __restrict__ SCALE,
    __nv_bfloat16* __restrict__ H_OUT,
    __nv_bfloat16* __restrict__ NORM_OUT,
    float eps, int D, int S, int round_mid) { TF_PDL_TOP();
    __shared__ float sw[8];
    __shared__ float sg;
    __shared__ float red[4][8];
    const int r = blockIdx.x, t = threadIdx.x;
    const bool do_round = (round_mid & 1) != 0;
    const bool do_inj_act = (round_mid & 2) != 0;

    if (t < 8) sw[t] = __bfloat162float(WEIGHTS[static_cast<size_t>(r) * 8 + t]);
    if (t == 0) sg = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-__bfloat162float(SHARED_GATE[r])))));
    __syncthreads();

    const int off = t * 8;
    float b[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};
    if (off < D) {
        float sum0[4] = {0.f, 0.f, 0.f, 0.f}, sum1[4] = {0.f, 0.f, 0.f, 0.f};
        const bool stream_ld = (gridDim.y == 1u && gridDim.x > 16u);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const size_t slot = static_cast<size_t>(r) * 8 + j;
            const float* base_f = EXPERTS_F32 + slot * D + off;
            float4 f0, f1;
            if (stream_ld) {
                asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(f0.x), "=f"(f0.y), "=f"(f0.z), "=f"(f0.w) : "l"(base_f));
                asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(f1.x), "=f"(f1.y), "=f"(f1.z), "=f"(f1.w) : "l"(base_f + 4));
            } else {
                f0 = *reinterpret_cast<const float4*>(base_f);
                f1 = *reinterpret_cast<const float4*>(base_f + 4);
            }
            const float wj = sw[j];
            sum0[0] += __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16_rn(f0.x)) * wj));
            sum0[1] += __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16_rn(f0.y)) * wj));
            sum0[2] += __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16_rn(f0.z)) * wj));
            sum0[3] += __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16_rn(f0.w)) * wj));
            sum1[0] += __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16_rn(f1.x)) * wj));
            sum1[1] += __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16_rn(f1.y)) * wj));
            sum1[2] += __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16_rn(f1.z)) * wj));
            sum1[3] += __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16_rn(f1.w)) * wj));
        }
        const uint4 sraw = *reinterpret_cast<const uint4*>(SHARED + static_cast<size_t>(r) * D + off);
        float sv[8];
        tf_common::unpack8(sraw, sv);
        const float sgv = sg;
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const float o0 = __bfloat162float(__float2bfloat16(sum0[k])) + __bfloat162float(__float2bfloat16(sv[k] * sgv));
            const float o1 = __bfloat162float(__float2bfloat16(sum1[k])) + __bfloat162float(__float2bfloat16(sv[k + 4] * sgv));
            b[k] = __bfloat162float(__float2bfloat16_rn(o0));
            b[k + 4] = __bfloat162float(__float2bfloat16_rn(o1));
        }
    }

    if (gridDim.y == 1 && S == 4) {
        const size_t row_base = static_cast<size_t>(r) * 4 * D;
        float gs[4];
        const unsigned short* gptr = reinterpret_cast<const unsigned short*>(HC_GATE + static_cast<size_t>(r) * 4);
#pragma unroll
        for (int si = 0; si < 4; ++si) {
            gs[si] = do_inj_act ? tf_wo_bf(hc_act_elem_s4_fast(gptr[si], 1)) : tf_wo_bf(gptr[si]);
        }
        uint4 h_cur = (off < D) ? hc_ld_cs_u4(reinterpret_cast<const uint4*>(H_IN + row_base + off))
                                : make_uint4(0, 0, 0, 0);
#pragma unroll
        for (int si = 0; si < 4; ++si) {
            const size_t base = row_base + static_cast<size_t>(si) * D;
            const size_t sbase = static_cast<size_t>(si) * D;
            uint4 h_nxt;
            if (si + 1 < 4 && off < D) {
                h_nxt = hc_ld_cs_u4(reinterpret_cast<const uint4*>(H_IN + row_base + static_cast<size_t>(si + 1) * D + off));
            }
            float hnew[8];
            float4 g0, g1;
            float ss = 0.0f;
            if (off < D) {
                g0 = __ldg(reinterpret_cast<const float4*>(SCALE + sbase + off));
                g1 = __ldg(reinterpret_cast<const float4*>(SCALE + sbase + off + 4));
                float h[8];
                tf_common::unpack8(h_cur, h);
                const float g = gs[si];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    hnew[k] = do_round ? tf_glue::rbf(__fadd_rn(h[k], tf_glue::rbf(__fmul_rn(b[k], g))))
                                       : tf_glue::rbf(__fmaf_rn(b[k], g, h[k]));
                    ss = __fadd_rn(ss, __fmul_rn(hnew[k], hnew[k]));
                }
                hc_st_cs_u4(reinterpret_cast<uint4*>(H_OUT + base + off), tf_common::pack8(hnew));
            }
            const float total = hc_block_sum_serial_once(ss, red[si]);
            const float rinv = tf_common::rms_scale(total, D, eps);
            if (off < D) {
                float y[8];
                y[0] = __fmul_rn(__fmul_rn(hnew[0], rinv), g0.x);
                y[1] = __fmul_rn(__fmul_rn(hnew[1], rinv), g0.y);
                y[2] = __fmul_rn(__fmul_rn(hnew[2], rinv), g0.z);
                y[3] = __fmul_rn(__fmul_rn(hnew[3], rinv), g0.w);
                y[4] = __fmul_rn(__fmul_rn(hnew[4], rinv), g1.x);
                y[5] = __fmul_rn(__fmul_rn(hnew[5], rinv), g1.y);
                y[6] = __fmul_rn(__fmul_rn(hnew[6], rinv), g1.z);
                y[7] = __fmul_rn(__fmul_rn(hnew[7], rinv), g1.w);
                *reinterpret_cast<uint4*>(NORM_OUT + base + off) = tf_common::pack8(y);
            }
            if (si + 1 < 4) h_cur = h_nxt;
        }
        return;
    }

    const int si = blockIdx.y;
    const unsigned short raw_g = __bfloat16_as_ushort(HC_GATE[static_cast<size_t>(r) * S + si]);
    const float g = do_inj_act ? tf_wo_bf(hc_act_elem(raw_g, S, 1)) : tf_wo_bf(raw_g);
    const size_t base = (static_cast<size_t>(r) * S + si) * D;
    const size_t sbase = static_cast<size_t>(si) * D;
    float hnew[8];
    float4 g0, g1;
    float ss = 0.0f;
    if (off < D) {
        const uint4 hraw = hc_ld_cs_u4(reinterpret_cast<const uint4*>(H_IN + base + off));
        g0 = __ldg(reinterpret_cast<const float4*>(SCALE + sbase + off));
        g1 = __ldg(reinterpret_cast<const float4*>(SCALE + sbase + off + 4));
        float h[8];
        tf_common::unpack8(hraw, h);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            hnew[k] = do_round ? tf_glue::rbf(__fadd_rn(h[k], tf_glue::rbf(__fmul_rn(b[k], g))))
                               : tf_glue::rbf(__fmaf_rn(b[k], g, h[k]));
            ss = __fadd_rn(ss, __fmul_rn(hnew[k], hnew[k]));
        }
        hc_st_cs_u4(reinterpret_cast<uint4*>(H_OUT + base + off), tf_common::pack8(hnew));
    }
    const float total = hc_block_sum_serial_once(ss, red[0]);
    const float rinv = tf_common::rms_scale(total, D, eps);
    if (off < D) {
        float y[8];
        y[0] = __fmul_rn(__fmul_rn(hnew[0], rinv), g0.x);
        y[1] = __fmul_rn(__fmul_rn(hnew[1], rinv), g0.y);
        y[2] = __fmul_rn(__fmul_rn(hnew[2], rinv), g0.z);
        y[3] = __fmul_rn(__fmul_rn(hnew[3], rinv), g0.w);
        y[4] = __fmul_rn(__fmul_rn(hnew[4], rinv), g1.x);
        y[5] = __fmul_rn(__fmul_rn(hnew[5], rinv), g1.y);
        y[6] = __fmul_rn(__fmul_rn(hnew[6], rinv), g1.z);
        y[7] = __fmul_rn(__fmul_rn(hnew[7], rinv), g1.w);
        *reinterpret_cast<uint4*>(NORM_OUT + base + off) = tf_common::pack8(y);
    }
}

// Fused MoE FP32 top-8 mix + HC residual writeback (without RMSNorm, e.g. layers followed by PLE).
// Grid: (rows, 1), Block: 256 (each thread handles 8 cols across all S streams).
extern "C" __global__ void __launch_bounds__(256) qwen4_moe_mix_hc_writeback_vec(
    const float* __restrict__ EXPERTS_F32,
    const __nv_bfloat16* __restrict__ WEIGHTS,
    const __nv_bfloat16* __restrict__ SHARED,
    const __nv_bfloat16* __restrict__ SHARED_GATE,
    const __nv_bfloat16* __restrict__ H_IN,
    const __nv_bfloat16* __restrict__ HC_GATE,
    __nv_bfloat16* __restrict__ H_OUT,
    int D, int S, int round_mid) { TF_PDL_TOP();
    __shared__ float sw[8];
    __shared__ float sg;
    const int r = blockIdx.x, t = threadIdx.x;
    const bool do_round = (round_mid & 1) != 0;
    const bool do_inj_act = (round_mid & 2) != 0;

    if (t < 8) sw[t] = __bfloat162float(WEIGHTS[static_cast<size_t>(r) * 8 + t]);
    if (t == 0) sg = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-__bfloat162float(SHARED_GATE[r])))));
    __syncthreads();

    const int off = t * 8;
    if (off >= D) return;
    float sum0[4] = {0.f, 0.f, 0.f, 0.f}, sum1[4] = {0.f, 0.f, 0.f, 0.f};
    const bool stream_ld = (gridDim.x > 16u);
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const size_t slot = static_cast<size_t>(r) * 8 + j;
        const float* base_f = EXPERTS_F32 + slot * D + off;
        float4 f0, f1;
        if (stream_ld) {
            asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(f0.x), "=f"(f0.y), "=f"(f0.z), "=f"(f0.w) : "l"(base_f));
            asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(f1.x), "=f"(f1.y), "=f"(f1.z), "=f"(f1.w) : "l"(base_f + 4));
        } else {
            f0 = *reinterpret_cast<const float4*>(base_f);
            f1 = *reinterpret_cast<const float4*>(base_f + 4);
        }
        const float wj = sw[j];
        sum0[0] += __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16_rn(f0.x)) * wj));
        sum0[1] += __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16_rn(f0.y)) * wj));
        sum0[2] += __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16_rn(f0.z)) * wj));
        sum0[3] += __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16_rn(f0.w)) * wj));
        sum1[0] += __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16_rn(f1.x)) * wj));
        sum1[1] += __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16_rn(f1.y)) * wj));
        sum1[2] += __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16_rn(f1.z)) * wj));
        sum1[3] += __bfloat162float(__float2bfloat16(__bfloat162float(__float2bfloat16_rn(f1.w)) * wj));
    }
    const uint4 sraw = *reinterpret_cast<const uint4*>(SHARED + static_cast<size_t>(r) * D + off);
    float sv[8], b[8];
    tf_common::unpack8(sraw, sv);
    const float sgv = sg;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const float o0 = __bfloat162float(__float2bfloat16(sum0[k])) + __bfloat162float(__float2bfloat16(sv[k] * sgv));
        const float o1 = __bfloat162float(__float2bfloat16(sum1[k])) + __bfloat162float(__float2bfloat16(sv[k + 4] * sgv));
        b[k] = __bfloat162float(__float2bfloat16_rn(o0));
        b[k + 4] = __bfloat162float(__float2bfloat16_rn(o1));
    }
    const size_t row_base = static_cast<size_t>(r) * S * D;
    const unsigned short* gptr = reinterpret_cast<const unsigned short*>(HC_GATE + static_cast<size_t>(r) * S);
    for (int si = 0; si < S; ++si) {
        const float g = do_inj_act ? tf_wo_bf(hc_act_elem(gptr[si], S, 1)) : tf_wo_bf(gptr[si]);
        const size_t base = row_base + static_cast<size_t>(si) * D;
        const uint4 hraw = hc_ld_cs_u4(reinterpret_cast<const uint4*>(H_IN + base + off));
        float h[8], hnew[8];
        tf_common::unpack8(hraw, h);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            hnew[k] = do_round ? tf_glue::rbf(__fadd_rn(h[k], tf_glue::rbf(__fmul_rn(b[k], g))))
                               : tf_glue::rbf(__fmaf_rn(b[k], g, h[k]));
        }
        hc_st_cs_u4(reinterpret_cast<uint4*>(H_OUT + base + off), tf_common::pack8(hnew));
    }
}

// Vectorized 128-bit HC activation (8 BF16 elements per thread, fast exact *0.25f for S=4).
extern "C" __global__ void __launch_bounds__(256) qwen4_hc_act_vec(
    const unsigned short* __restrict__ x,
    unsigned short* __restrict__ out,
    int rows, int cols, int streams, int injection) { TF_PDL_TOP();
    const unsigned long long count = static_cast<unsigned long long>(rows) * cols;
    const bool vec_ok = ((count & 7ull) == 0ull) &&
                        (((reinterpret_cast<uintptr_t>(x) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0u) &&
                        (static_cast<unsigned long long>(gridDim.x) * blockDim.x < count);
    if (vec_ok) {
        const unsigned long long i0 = (static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x) * 8ull;
        if (i0 >= count) return;
        const uint4 raw = __ldg(reinterpret_cast<const uint4*>(x + i0));
        const unsigned short* in_s = reinterpret_cast<const unsigned short*>(&raw);
        uint4 oraw;
        unsigned short* out_s = reinterpret_cast<unsigned short*>(&oraw);
#pragma unroll
        for (int k = 0; k < 8; ++k) out_s[k] = hc_act_elem(in_s[k], streams, injection);
        *reinterpret_cast<uint4*>(out + i0) = oraw;
        return;
    }
    const unsigned long long i = static_cast<unsigned long long>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count) return;
    out[i] = hc_act_elem(x[i], streams, injection);
}

// Vectorized dense SwiGLU activation preserving the BF16 SiLU rounding node.
// Dispatches vec8 (uint4), vec4 (uint2), vec2 (uint32_t), or scalar cleanly from (gridDim.y * blockDim.x) vs width.
extern "C" __global__ void __launch_bounds__(256) qwen4_dense_act_vec(
    const unsigned short* __restrict__ gate,
    const unsigned short* __restrict__ up,
    unsigned short* __restrict__ out,
    int width) { TF_PDL_TOP();
    const int row = blockIdx.x;
    const int tid_row = blockIdx.y * blockDim.x + threadIdx.x;
    const int t_row = gridDim.y * blockDim.x;
    const uintptr_t ptr_or = reinterpret_cast<uintptr_t>(gate) |
                             reinterpret_cast<uintptr_t>(up) |
                             reinterpret_cast<uintptr_t>(out);

    if ((width & 7) == 0 && (ptr_or & 15u) == 0u && t_row * 4 < width) {
        const int col0 = tid_row * 8;
        if (col0 >= width) return;
        const size_t at = static_cast<size_t>(row) * width + col0;
        const uint4 graw = *reinterpret_cast<const uint4*>(gate + at);
        const uint4 uraw = *reinterpret_cast<const uint4*>(up + at);
        const unsigned short* gs = reinterpret_cast<const unsigned short*>(&graw);
        const unsigned short* us = reinterpret_cast<const unsigned short*>(&uraw);
        uint4 oraw;
        unsigned short* os = reinterpret_cast<unsigned short*>(&oraw);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            os[k] = tf_wo_round(tf_wo_bf(tf_wo_round(hc_silu(tf_wo_bf(gs[k])))) * tf_wo_bf(us[k]));
        }
        *reinterpret_cast<uint4*>(out + at) = oraw;
        return;
    }

    if ((width & 3) == 0 && (ptr_or & 7u) == 0u && t_row * 2 < width) {
        const int col0 = tid_row * 4;
        if (col0 >= width) return;
        const size_t at = static_cast<size_t>(row) * width + col0;
        const uint2 graw = *reinterpret_cast<const uint2*>(gate + at);
        const uint2 uraw = *reinterpret_cast<const uint2*>(up + at);
        const unsigned short* gs = reinterpret_cast<const unsigned short*>(&graw);
        const unsigned short* us = reinterpret_cast<const unsigned short*>(&uraw);
        uint2 oraw;
        unsigned short* os = reinterpret_cast<unsigned short*>(&oraw);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            os[k] = tf_wo_round(tf_wo_bf(tf_wo_round(hc_silu(tf_wo_bf(gs[k])))) * tf_wo_bf(us[k]));
        }
        *reinterpret_cast<uint2*>(out + at) = oraw;
        return;
    }

    if ((width & 1) == 0 && (ptr_or & 3u) == 0u && t_row < width) {
        const int col0 = tid_row * 2;
        if (col0 >= width) return;
        const size_t at = static_cast<size_t>(row) * width + col0;
        const uint32_t graw = *reinterpret_cast<const uint32_t*>(gate + at);
        const uint32_t uraw = *reinterpret_cast<const uint32_t*>(up + at);
        const unsigned short g0 = static_cast<unsigned short>(graw & 0xffffu);
        const unsigned short g1 = static_cast<unsigned short>(graw >> 16);
        const unsigned short u0 = static_cast<unsigned short>(uraw & 0xffffu);
        const unsigned short u1 = static_cast<unsigned short>(uraw >> 16);
        const unsigned short o0 = tf_wo_round(tf_wo_bf(tf_wo_round(hc_silu(tf_wo_bf(g0)))) * tf_wo_bf(u0));
        const unsigned short o1 = tf_wo_round(tf_wo_bf(tf_wo_round(hc_silu(tf_wo_bf(g1)))) * tf_wo_bf(u1));
        *reinterpret_cast<uint32_t*>(out + at) = static_cast<uint32_t>(o0) | (static_cast<uint32_t>(o1) << 16);
        return;
    }

    const int col = tid_row;
    if (col >= width) return;
    const size_t at = static_cast<size_t>(row) * width + col;
    out[at] = tf_wo_round(tf_wo_bf(tf_wo_round(hc_silu(tf_wo_bf(gate[at])))) * tf_wo_bf(up[at]));
}

// Dense activation preserves the BF16 SiLU node before the up product.
template<int CONTROL>
__device__ __forceinline__ void qwen4_dense_run(const unsigned short* gate,const unsigned short* up,unsigned short* out,int width,int repeat) {
    const int row=blockIdx.x,col=blockIdx.y*blockDim.x+threadIdx.x;
    if(col>=width || (CONTROL==3 && col==width-1))return;
    const unsigned long long at=(unsigned long long)row*width+col;
    unsigned short bits=tf_wo_round(tf_wo_bf(tf_wo_round(hc_silu(tf_wo_bf(gate[at]))))*tf_wo_bf(up[at]));
    if(CONTROL==1 && isnan(tf_wo_bf(bits)))bits=0;
    if(CONTROL==2)bits=tf_wo_round(tf_wo_bf(bits)+float(repeat));
    out[at]=bits;
}
extern "C" __global__ void __launch_bounds__(256) qwen4_dense_act(const unsigned short* gate,const unsigned short* up,unsigned short* out,int width,int repeat) { TF_PDL_TOP();
    qwen4_dense_run<0>(gate,up,out,width,repeat);
}
extern "C" __global__ void __launch_bounds__(256) qwen4_dense_act_bad_nan(const unsigned short* gate,const unsigned short* up,unsigned short* out,int width,int repeat) { TF_PDL_TOP();
    qwen4_dense_run<1>(gate,up,out,width,repeat);
}
extern "C" __global__ void __launch_bounds__(256) qwen4_dense_act_bad_repeat(const unsigned short* gate,const unsigned short* up,unsigned short* out,int width,int repeat) { TF_PDL_TOP();
    qwen4_dense_run<2>(gate,up,out,width,repeat);
}
extern "C" __global__ void __launch_bounds__(256) qwen4_dense_act_bad_tail(const unsigned short* gate,const unsigned short* up,unsigned short* out,int width,int repeat) { TF_PDL_TOP();
    qwen4_dense_run<3>(gate,up,out,width,repeat);
}

extern "C" __device__ int tf_pdl_all = 1;
