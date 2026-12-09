#include "tf_pdl.cuh"
#pragma once
#include <cuda_bf16.h>
#include <math_constants.h>
#include <stdint.h>
#include "common/vec.cuh"

constexpr int q4_expert_count = 256;
constexpr int q4_top = 8;

// Exact contract order: NaN precedes finite/inf, larger precedes smaller, ties retain lower index; id < 0 is empty.
__device__ __forceinline__ bool q4_route_better(float va, int ia, float vb, int ib) {
    if (ib < 0) return ia >= 0;
    if (ia < 0) return false;
    const bool na = isnan(va), nb = isnan(vb);
    if (na != nb) return na;
    if (na) return ia < ib;
    if (va != vb) return va > vb;
    return ia < ib;
}

// Bijective total-order key for BF16 logits with index in [0, 255]:
// NaN (0xffff) > +inf (0xff80) > finite > ±0.0 (0x8000) > -inf (0x007f) > empty (0).
// Ties (including -0.0 vs +0.0 and any two NaNs) retain the lower expert index via (255 - idx).
__device__ __forceinline__ uint32_t q4_bf16_route_key(uint16_t raw, int idx) {
    const uint32_t mag = static_cast<uint32_t>(raw) & 0x7fffu;
    uint32_t ord;
    if (mag > 0x7f80u) {
        ord = 0xffffu;
    } else if (mag == 0u) {
        ord = 0x8000u;
    } else if ((raw & 0x8000u) != 0u) {
        ord = (~static_cast<uint32_t>(raw)) & 0xffffu;
    } else {
        ord = static_cast<uint32_t>(raw) | 0x8000u;
    }
    return (ord << 8) | static_cast<uint32_t>(255 - idx);
}

// Ties retain the lower expert index; softmax normalizes the selected logits.
// Supports 256-thread (8-warp, production dispatchRoute), 32-thread (1-warp), and single-thread (blockDim.x == 1, contract tests).
template<int fault>
__device__ __forceinline__ void route_row(const __nv_bfloat16 *logits, int *picks, __nv_bfloat16 *weights, unsigned repeat) {
    const int row = blockIdx.x;
    if (blockDim.x == 256) {
        __shared__ uint32_t s_cand[64];
        const int tid = threadIdx.x;
        const int warp = tid >> 5;
        const int lane = tid & 31;
        const __nv_bfloat16 *row_logits = logits + static_cast<size_t>(row) * q4_expert_count;
        const uint16_t raw = reinterpret_cast<const uint16_t *>(row_logits)[tid];
        uint32_t k = q4_bf16_route_key(raw, tid);

        // 32-lane warp bitonic sort -> descending order (lane 0 largest, lane 31 smallest).
#pragma unroll
        for (int size = 2; size <= 32; size <<= 1) {
            const bool asc = (lane & size) != 0;
#pragma unroll
            for (int stride = size >> 1; stride > 0; stride >>= 1) {
                const uint32_t other = __shfl_xor_sync(0xffffffffu, k, stride);
                const bool is_hi = (lane & stride) != 0;
                k = (asc == is_hi) ? max(k, other) : min(k, other);
            }
        }

        // Write each warp top-8 in alternating descending/ascending runs so pairs form 16-element bitonic sequences.
        if (lane < q4_top) {
            const int dst = (warp & 1) ? (warp * q4_top + (q4_top - 1 - lane)) : (warp * q4_top + lane);
            s_cand[dst] = k;
        }
        __syncthreads();

        if (warp == 0) {
            uint32_t a = s_cand[lane];
            uint32_t b = s_cand[lane + 32];
            // Merge 4 bitonic-16 pairs -> two descending-32 runs in parallel (ILP across a and b).
#pragma unroll
            for (int size = 16; size <= 32; size <<= 1) {
                const bool asc = (lane & size) != 0;
#pragma unroll
                for (int stride = size >> 1; stride > 0; stride >>= 1) {
                    const uint32_t oa = __shfl_xor_sync(0xffffffffu, a, stride);
                    const uint32_t ob = __shfl_xor_sync(0xffffffffu, b, stride);
                    const bool is_hi = (lane & stride) != 0;
                    a = (asc == is_hi) ? max(a, oa) : min(a, oa);
                    b = (asc == is_hi) ? max(b, ob) : min(b, ob);
                }
            }
            // Bitonic split of [a[0..7] desc, b[7..0] asc]: max keeps exact global top-8 in bitonic order.
            const uint32_t b_rev = __shfl_xor_sync(0xffffffffu, b, 7);
            uint32_t top = max(a, b_rev);
#pragma unroll
            for (int stride = 4; stride > 0; stride >>= 1) {
                const uint32_t other = __shfl_xor_sync(0xffffffffu, top, stride);
                top = (lane & stride) ? min(top, other) : max(top, other);
            }

            const int my_id = lane < q4_top ? (255 - static_cast<int>(top & 0xffu)) : 0;
            const float my_val = lane < q4_top ? __bfloat162float(row_logits[my_id]) : 0.0f;
            const float hi = __shfl_sync(0xffffffffu, my_val, 0);
            const float my_ex = lane < q4_top ? expf(my_val - hi) : 0.0f;
            float sum = 0.0f;
#pragma unroll
            for (int j = 0; j < q4_top; ++j) {
                const float ex_j = __shfl_sync(0xffffffffu, my_ex, j);
                sum += ex_j;
                if constexpr (fault == 4) sum = __bfloat162float(__float2bfloat16(sum));
            }
            if (lane < q4_top) {
                if constexpr (fault == 3) {
                    if (lane == q4_top - 1) return;
                }
                picks[static_cast<size_t>(row) * q4_top + lane] = my_id + (fault == 2 ? static_cast<int>(repeat) : 0);
                weights[static_cast<size_t>(row) * q4_top + lane] = __float2bfloat16((fault == 1 && !isfinite(sum)) ? 0.0f : my_ex / sum);
            }
        }
        return;
    }
    if (blockDim.x == 32) {
        const int lane = threadIdx.x;
        const __nv_bfloat16 *row_logits = logits + static_cast<size_t>(row) * q4_expert_count;
        float v[8];
        if ((reinterpret_cast<uintptr_t>(row_logits) & 15u) == 0u) {
            const uint4 raw = reinterpret_cast<const uint4*>(row_logits)[lane];
            tf_common::unpack8(raw, v);
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) v[j] = __bfloat162float(row_logits[lane * 8 + j]);
        }
        int id[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) id[j] = lane * 8 + j;

        int my_id = -1;
        float my_val = 0.0f;
        float hi = 0.0f;
#pragma unroll
        for (int k = 0; k < q4_top; ++k) {
            float bv = -CUDART_INF_F;
            int bi = -1;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                if (q4_route_better(v[j], id[j], bv, bi)) {
                    bv = v[j];
                    bi = id[j];
                }
            }
#pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                const float ov = __shfl_xor_sync(0xffffffffu, bv, off);
                const int oi = __shfl_xor_sync(0xffffffffu, bi, off);
                if (q4_route_better(ov, oi, bv, bi)) {
                    bv = ov;
                    bi = oi;
                }
            }
            if (k == 0) hi = bv;
            if (lane == k) {
                my_id = bi;
                my_val = bv;
            }
            if ((bi >> 3) == lane) id[bi & 7] = -1;
        }
        const float my_ex = lane < q4_top ? expf(my_val - hi) : 0.0f;
        float sum = 0.0f;
#pragma unroll
        for (int j = 0; j < q4_top; ++j) {
            const float ex_j = __shfl_sync(0xffffffffu, my_ex, j);
            sum += ex_j;
            if constexpr (fault == 4) sum = __bfloat162float(__float2bfloat16(sum));
        }
        if (lane < q4_top) {
            if constexpr (fault == 3) {
                if (lane == q4_top - 1) return;
            }
            picks[static_cast<size_t>(row) * q4_top + lane] = my_id + (fault == 2 ? static_cast<int>(repeat) : 0);
            weights[static_cast<size_t>(row) * q4_top + lane] = __float2bfloat16((fault == 1 && !isfinite(sum)) ? 0.0f : my_ex / sum);
        }
        return;
    }

    if (threadIdx.x != 0) return;
    int ids[q4_top];
    float values[q4_top];
    for (int j = 0; j < q4_top; ++j) {
        values[j] = -CUDART_INF_F;
        ids[j] = -1;
    }
    for (int i = 0; i < q4_expert_count; ++i) {
        float v = __bfloat162float(logits[static_cast<size_t>(row) * q4_expert_count + i]);
        for (int j = 0; j < q4_top; ++j)
            if (q4_route_better(v, i, values[j], ids[j])) {
                for (int k = q4_top - 1; k > j; --k) {
                    values[k] = values[k - 1];
                    ids[k] = ids[k - 1];
                }
                values[j] = v;
                ids[j] = i;
                break;
            }
    }
    float hi = values[0], sum = 0;
    for (int j = 0; j < q4_top; ++j) {
        values[j] = expf(values[j] - hi);
        sum += values[j];
        if (fault == 4) sum = __bfloat162float(__float2bfloat16(sum));
    }
    for (int j = 0; j < q4_top; ++j) {
        if (fault == 3 && j == q4_top - 1) continue;
        picks[static_cast<size_t>(row) * q4_top + j] = ids[j] + (fault == 2 ? static_cast<int>(repeat) : 0);
        weights[static_cast<size_t>(row) * q4_top + j] = __float2bfloat16(fault == 1 && !isfinite(sum) ? 0.0f : values[j] / sum);
    }
}

template<int fault>
__device__ __forceinline__ void mix_row(const __nv_bfloat16 *experts, const __nv_bfloat16 *weights,
                                  const __nv_bfloat16 *shared, const __nv_bfloat16 *gate, __nv_bfloat16 *out,
                                  unsigned d, unsigned repeat) {
    const unsigned row = blockIdx.y;
    __shared__ float sw[q4_top];
    __shared__ float sg;
    if (threadIdx.x < q4_top) sw[threadIdx.x] = __bfloat162float(weights[static_cast<size_t>(row) * q4_top + threadIdx.x]);
    if (threadIdx.x == 0) sg = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-__bfloat162float(gate[row])))));
    __syncthreads();

    if constexpr (fault == 0) {
        const bool aligned16 = ((reinterpret_cast<uintptr_t>(experts) | reinterpret_cast<uintptr_t>(shared) | reinterpret_cast<uintptr_t>(out)) & 15u) == 0u;
        if ((d & 7u) == 0u && aligned16 && gridDim.x * blockDim.x < d) {
            const unsigned x0 = (blockIdx.x * blockDim.x + threadIdx.x) * 8u;
            if (x0 >= d) return;
            float sum[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
            for (unsigned j = 0; j < q4_top; ++j) {
                const size_t slot = static_cast<size_t>(row) * q4_top + j;
                const uint4 raw = *reinterpret_cast<const uint4*>(experts + slot * d + x0);
                float ev[8];
                tf_common::unpack8(raw, ev);
                const float wj = sw[j];
#pragma unroll
                for (int k = 0; k < 8; ++k) {
                    sum[k] += __bfloat162float(__float2bfloat16(ev[k] * wj));
                }
            }
            const size_t row_off = static_cast<size_t>(row) * d + x0;
            const uint4 sraw = *reinterpret_cast<const uint4*>(shared + row_off);
            float sv[8];
            tf_common::unpack8(sraw, sv);
            float ov[8];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float gated = __bfloat162float(__float2bfloat16(sv[k] * sg));
                ov[k] = __bfloat162float(__float2bfloat16(sum[k])) + gated;
            }
            *reinterpret_cast<uint4*>(out + row_off) = tf_common::pack8(ov);
            return;
        }
    }

    const unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= d || (fault == 3 && x == d - 1))
        return;
    // Each weighted product is rounded to BF16 before the FP32 sum.
    float sum = 0;
#pragma unroll
    for (unsigned j = 0; j < q4_top; ++j) {
        const size_t slot = static_cast<size_t>(row) * q4_top + j;
        float product = __bfloat162float(experts[slot * d + x]) * sw[j];
        sum += __bfloat162float(__float2bfloat16(product));
        if (fault == 4) sum = __bfloat162float(__float2bfloat16(sum));
    }
    const size_t i = static_cast<size_t>(row) * d + x;
    const auto gated = __float2bfloat16(__bfloat162float(shared[i]) * sg);
    float value = __bfloat162float(__float2bfloat16(sum)) + __bfloat162float(gated);
    if (fault == 1 && !isfinite(value)) value = 0;
    if (fault == 2) value += repeat;
    out[i] = __float2bfloat16(value);
}

// Fused FP32-expert-output mix + sigmoid-gated shared residual -> BF16 output.
// Preserves exact bit-for-bit parity with f32ToBf16 + q4_mix while eliminating the intermediate BF16 round-trip.
extern "C" __global__ void __launch_bounds__(256) q4_mix_f32(
    const float * __restrict__ experts_f32,
    const __nv_bfloat16 * __restrict__ weights,
    const __nv_bfloat16 * __restrict__ shared,
    const __nv_bfloat16 * __restrict__ gate,
    __nv_bfloat16 * __restrict__ out,
    unsigned d) { TF_PDL_TOP();
    const unsigned row = blockIdx.y;
    __shared__ float sw[q4_top];
    __shared__ float sg;
    if (threadIdx.x < q4_top) sw[threadIdx.x] = __bfloat162float(weights[static_cast<size_t>(row) * q4_top + threadIdx.x]);
    if (threadIdx.x == 0) sg = __bfloat162float(__float2bfloat16(1.0f / (1.0f + expf(-__bfloat162float(gate[row])))));
    __syncthreads();

    const bool aligned = ((reinterpret_cast<uintptr_t>(experts_f32) & 15u) == 0u) &&
                         (((reinterpret_cast<uintptr_t>(shared) | reinterpret_cast<uintptr_t>(out)) & 7u) == 0u);
    if ((d & 3u) == 0u && aligned && gridDim.x * blockDim.x < d) {
        const unsigned x0 = (blockIdx.x * blockDim.x + threadIdx.x) * 4u;
        if (x0 >= d) return;
        float sum[4] = {0.0f, 0.0f, 0.0f, 0.0f};
#pragma unroll
        for (unsigned j = 0; j < q4_top; ++j) {
            const size_t slot = static_cast<size_t>(row) * q4_top + j;
            float4 f;
            const float4* fp = reinterpret_cast<const float4*>(experts_f32 + slot * d + x0);
            if (gridDim.y > 16u) {
                asm volatile("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];" : "=f"(f.x), "=f"(f.y), "=f"(f.z), "=f"(f.w) : "l"(fp));
            } else {
                f = *fp;
            }
            const float wj = sw[j];
            const float e0 = __bfloat162float(__float2bfloat16_rn(f.x));
            const float e1 = __bfloat162float(__float2bfloat16_rn(f.y));
            const float e2 = __bfloat162float(__float2bfloat16_rn(f.z));
            const float e3 = __bfloat162float(__float2bfloat16_rn(f.w));
            sum[0] += __bfloat162float(__float2bfloat16(e0 * wj));
            sum[1] += __bfloat162float(__float2bfloat16(e1 * wj));
            sum[2] += __bfloat162float(__float2bfloat16(e2 * wj));
            sum[3] += __bfloat162float(__float2bfloat16(e3 * wj));
        }
        const size_t row_off = static_cast<size_t>(row) * d + x0;
        const uint2 sraw = *reinterpret_cast<const uint2*>(shared + row_off);
        const __nv_bfloat162* sh = reinterpret_cast<const __nv_bfloat162*>(&sraw);
        const float2 s01 = __bfloat1622float2(sh[0]);
        const float2 s23 = __bfloat1622float2(sh[1]);
        const float o0 = __bfloat162float(__float2bfloat16(sum[0])) + __bfloat162float(__float2bfloat16(s01.x * sg));
        const float o1 = __bfloat162float(__float2bfloat16(sum[1])) + __bfloat162float(__float2bfloat16(s01.y * sg));
        const float o2 = __bfloat162float(__float2bfloat16(sum[2])) + __bfloat162float(__float2bfloat16(s23.x * sg));
        const float o3 = __bfloat162float(__float2bfloat16(sum[3])) + __bfloat162float(__float2bfloat16(s23.y * sg));
        uint2 oraw;
        __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(&oraw);
        oh[0] = __floats2bfloat162_rn(o0, o1);
        oh[1] = __floats2bfloat162_rn(o2, o3);
        *reinterpret_cast<uint2*>(out + row_off) = oraw;
        return;
    }

    const unsigned x = blockIdx.x * blockDim.x + threadIdx.x;
    if (x >= d) return;
    float sum = 0.0f;
#pragma unroll
    for (unsigned j = 0; j < q4_top; ++j) {
        const size_t slot = static_cast<size_t>(row) * q4_top + j;
        const float ev = __bfloat162float(__float2bfloat16_rn(experts_f32[slot * d + x]));
        sum += __bfloat162float(__float2bfloat16(ev * sw[j]));
    }
    const size_t i = static_cast<size_t>(row) * d + x;
    const auto gated = __float2bfloat16(__bfloat162float(shared[i]) * sg);
    out[i] = __float2bfloat16(__bfloat162float(__float2bfloat16(sum)) + __bfloat162float(gated));
}

// Keep the production ABI; only negative-control entry points receive a repeat counter.
#define Q4_ROUTE_ARGS const __nv_bfloat16 *logits, int *picks, __nv_bfloat16 *weights
#define Q4_MIX_ARGS const __nv_bfloat16 *experts, const __nv_bfloat16 *weights, const __nv_bfloat16 *shared, const __nv_bfloat16 *gate, __nv_bfloat16 *out, unsigned d
extern "C" __global__ void __launch_bounds__(256) q4_route(Q4_ROUTE_ARGS) { TF_PDL_TOP();
    route_row<0>(logits, picks, weights, 0);
}
extern "C" __global__ void __launch_bounds__(128) q4_mix(Q4_MIX_ARGS) { TF_PDL_TOP();
    mix_row<0>(experts, weights, shared, gate, out, d, 0);
}
#define Q4_CONTROL(label, fault) \
extern "C" __global__ void __launch_bounds__(256) q4_route_##label(Q4_ROUTE_ARGS, unsigned repeat) { TF_PDL_TOP(); \
    route_row<fault>(logits, picks, weights, repeat); \
} \
extern "C" __global__ void __launch_bounds__(128) q4_mix_##label(Q4_MIX_ARGS, unsigned repeat) { TF_PDL_TOP(); \
    mix_row<fault>(experts, weights, shared, gate, out, d, repeat); \
}
Q4_CONTROL(bad_nan, 1)
Q4_CONTROL(bad_repeat, 2)
Q4_CONTROL(bad_tail, 3)
Q4_CONTROL(bad_sums, 4)
#undef Q4_CONTROL
#undef Q4_ROUTE_ARGS
#undef Q4_MIX_ARGS
