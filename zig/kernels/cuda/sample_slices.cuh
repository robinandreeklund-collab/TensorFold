// sample.cu's sliced draws for a window's sampled rows: each slice's top_k, then gpu_sample's tail on them.
#pragma once
namespace tf_sample {

// Sliced draws: each slice's top_k into CK / CI, then gpu_sample's tail (its two candidate paths share that prefix).
constexpr unsigned SW = 8192, ST = 256, ST_K = 32;

__device__ __forceinline__ bool sliced(const Rule& rl, unsigned V) {
    return rl.top_k != 0u && rl.top_k <= ST_K && (V + SW - 1) / SW * rl.top_k <= C;
}

__device__ __forceinline__ void slice_top(const __nv_bfloat16* L, unsigned V, const Rule* rule, unsigned* CK, unsigned* CI) {
    const unsigned row = blockIdx.y, lo = blockIdx.x * SW, t = threadIdx.x;
    const unsigned warp = t >> 5, lane = t & 31;
    const Rule rl = rule[row];
    if (!sliced(rl, V)) return;
    const unsigned k = rl.top_k;
    const __nv_bfloat16* x = L + static_cast<size_t>(row) * V;

    // 1-pass uint4-vectorized load into registers (32 elems/thread) + per-thread max.
    unsigned rk[32];
    unsigned tmax = 0u;
    const bool aligned = ((reinterpret_cast<uintptr_t>(x + lo) & 15u) == 0u) && (lo + SW <= V);
    if (aligned) {
        const uint4* xv = reinterpret_cast<const uint4*>(x + lo);
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const unsigned base = g * (ST * 8) + t * 8;
            const uint4 raw = __ldg(xv + (base >> 3));
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&raw);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float2 f2 = __bfloat1622float2(p2[q]);
                const unsigned k0 = key(f2.x * rl.inv_t);
                const unsigned k1 = key(f2.y * rl.inv_t);
                rk[g * 8 + q * 2 + 0] = k0;
                rk[g * 8 + q * 2 + 1] = k1;
                tmax = max(tmax, max(k0, k1));
            }
        }
    } else {
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const unsigned base = g * (ST * 8) + t * 8;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const unsigned j = base + q;
                const unsigned kv = (lo + j < V) ? key(__bfloat162float(x[lo + j]) * rl.inv_t) : 0u;
                rk[g * 8 + q] = kv;
                tmax = max(tmax, kv);
            }
        }
    }

    // Exact pigeonhole lower bound: the k-th largest per-thread max guarantees >= k elements >= thresh.
    __shared__ unsigned tm_s[ST];
    __shared__ unsigned cand_k[512];
    __shared__ unsigned cand_i[512];
    __shared__ unsigned cand_n;
    tm_s[t] = tmax;
    if (t == 0) cand_n = 0u;
    __syncthreads();

    for (unsigned sz = 2u; sz <= ST; sz <<= 1) {
        for (unsigned stride = sz >> 1; stride > 0u; stride >>= 1) {
            const unsigned p = t ^ stride;
            if (p > t) {
                const unsigned a = tm_s[t], b = tm_s[p];
                if ((a < b) == ((t & sz) == 0u)) {
                    tm_s[t] = b;
                    tm_s[p] = a;
                }
            }
            __syncthreads();
        }
    }
    const unsigned thresh = tm_s[k - 1];

    unsigned my_cnt = 0u;
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        if (rk[i] >= thresh) ++my_cnt;
    }
    const unsigned w_off = warp_prefix_exclusive(my_cnt, lane);
    const unsigned w_tot = __shfl_sync(FULL, w_off + my_cnt, 31);
    unsigned w_base = 0u;
    if (lane == 0 && w_tot > 0u) w_base = atomicAdd(&cand_n, w_tot);
    w_base = __shfl_sync(FULL, w_base, 0);

    unsigned pos = w_base + w_off;
#pragma unroll
    for (int g = 0; g < 4; ++g) {
        const unsigned base = g * (ST * 8) + t * 8;
#pragma unroll
        for (int q = 0; q < 8; ++q) {
            const unsigned kv = rk[g * 8 + q];
            if (kv >= thresh && pos < 512u) {
                cand_k[pos] = kv;
                cand_i[pos] = base + q;
                ++pos;
            }
        }
    }
    __syncthreads();

    const unsigned n = cand_n;
    unsigned* ok = CK + row * C + blockIdx.x * k;
    unsigned* oi = CI + row * C + blockIdx.x * k;
    if (n <= 512u) {
        unsigned sn = 32u;
        while (sn < n) sn <<= 1;
        for (unsigned i = n + t; i < sn; i += ST) {
            cand_k[i] = 0u;
            cand_i[i] = 0xFFFFFFFFu;
        }
        __syncthreads();
        for (unsigned sz = 2u; sz <= sn; sz <<= 1) {
            for (unsigned stride = sz >> 1; stride > 0u; stride >>= 1) {
                for (unsigned i = t; i < sn; i += ST) {
                    const unsigned p = i ^ stride;
                    if (p > i) {
                        const unsigned ka = cand_k[i], kb = cand_k[p];
                        const unsigned ia = cand_i[i], ib = cand_i[p];
                        const bool a_first = ka > kb || (ka == kb && ia < ib);
                        if (a_first != ((i & sz) == 0u)) {
                            cand_k[i] = kb;
                            cand_k[p] = ka;
                            cand_i[i] = ib;
                            cand_i[p] = ia;
                        }
                    }
                }
                __syncthreads();
            }
        }
        if (t < k) {
            ok[t] = cand_k[t];
            oi[t] = lo + cand_i[t];
        }
        return;
    }

    // Rare tie-heavy fallback (>512 elements >= thresh): exact k-pass register selection.
    __shared__ unsigned wk[ST / 32], wi[ST / 32], win_s;
    for (unsigned r = 0; r < k; r++) {
        unsigned bk = 0u, bi = 0xFFFFFFFFu;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const unsigned base = g * (ST * 8) + t * 8;
#pragma unroll
            for (int q = 0; q < 8; ++q) {
                const unsigned kv = rk[g * 8 + q];
                const unsigned ji = base + q;
                if (kv > bk || (kv == bk && ji < bi)) {
                    bk = kv;
                    bi = ji;
                }
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const unsigned ok_ = __shfl_xor_sync(FULL, bk, off), oi_ = __shfl_xor_sync(FULL, bi, off);
            if (ok_ > bk || (ok_ == bk && oi_ < bi)) {
                bk = ok_;
                bi = oi_;
            }
        }
        if (lane == 0) {
            wk[warp] = bk;
            wi[warp] = bi;
        }
        __syncthreads();
        if (t == 0) {
            for (unsigned w = 1; w < ST / 32; w++)
                if (wk[w] > bk || (wk[w] == bk && wi[w] < bi)) {
                    bk = wk[w];
                    bi = wi[w];
                }
            ok[r] = bk;
            oi[r] = lo + bi;
            win_s = bi;
        }
        __syncthreads();
        const unsigned win_i = win_s;
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            const unsigned base = g * (ST * 8) + t * 8;
            if (win_i >= base && win_i < base + 8) rk[g * 8 + (win_i - base)] = 0u;
        }
    }
}

// Row r's draw: its slices' candidates sorted, the max their first, then gpu_sample's tail; else the one-block draw.
__device__ __forceinline__ void rows_finish(const __nv_bfloat16* L, unsigned V, const Rule* rule, const int* meta, const unsigned* CK,
                                            const unsigned* CI, unsigned* TOK) {
    __shared__ Shared s;
    const unsigned row = blockIdx.x, t = threadIdx.x;
    const Rule rl = rule[row];
    const unsigned position = static_cast<unsigned>(meta[row] + 1);
    if (!sliced(rl, V)) {
        const __nv_bfloat16* L_row = L + static_cast<size_t>(row) * V;
        if (rl.top_k == 0u || rl.top_k > C) sample_full<false>(L_row, V, rl, position, nullptr, TOK + row, nullptr, s);
        else gpu_sample<false>(L_row, V, rl, position, nullptr, TOK + row, nullptr, s);
        return;
    }
    const unsigned n = (V + SW - 1) / SW * rl.top_k;
    s.ck[t] = t < n ? CK[row * C + t] : 0u;
    s.ci[t] = t < n ? CI[row * C + t] : 0xFFFFFFFFu;
    unsigned sort_n = 32u;
    while (sort_n < n) sort_n <<= 1;
    __syncthreads();
    for (unsigned k = 2; k <= sort_n; k <<= 1) {
        for (unsigned j = k >> 1; j > 0; j >>= 1) {
            const unsigned p = t ^ j;
            if (p > t && p < sort_n) {
                const unsigned ka = s.ck[t], kb = s.ck[p], ia = s.ci[t], ib = s.ci[p];
                const bool a_first = ka > kb || (ka == kb && ia < ib);
                if (a_first != ((t & k) == 0)) {
                    s.ck[t] = kb;
                    s.ck[p] = ka;
                    s.ci[t] = ib;
                    s.ci[p] = ia;
                }
            }
            __syncthreads();
        }
    }
    pick<false>(rl, val(s.ck[0]), 0.0f, n, position, nullptr, TOK + row, nullptr, s);
}
}  // namespace tf_sample

// tf_draw_rows over SW-entry slices: grid (slices, rows) for each slice's top_k, then a block a row.
extern "C" __global__ void __launch_bounds__(256) tf_draw_slice_top(const __nv_bfloat16* L, unsigned V, const tf_sample::Rule* rule,
                                                                     unsigned* CK, unsigned* CI) {
    tf_sample::slice_top(L, V, rule, CK, CI);
}
extern "C" __global__ void __launch_bounds__(1024) tf_draw_rows_finish(const __nv_bfloat16* L, unsigned V, const tf_sample::Rule* rule,
                                                                        const int* meta, const unsigned* CK, const unsigned* CI,
                                                                        unsigned* TOK) {
    tf_sample::rows_finish(L, V, rule, meta, CK, CI, TOK);
}
