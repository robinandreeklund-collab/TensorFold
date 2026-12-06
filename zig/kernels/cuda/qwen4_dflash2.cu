// Qwen4-35B-A3B DFlash2 CUDA kernels:
// QH=16, KVH=2, G=8, HD=128, CHUNK=128, PART=132, TOPK=16, rank=256.
// Supports both single-stream and batched multi-stream (grid.z = streams) execution,
// causal (is_causal=true) and bidirectional (is_causal=false) block attention,
// split-vocab vectorized top-16, tap gathering, and HC 4-stream reduction.

#include <cstdint>
#include <cuda_bf16.h>
#include <math_constants.h>

#include "common/reduce.cuh"

namespace {
constexpr int QH = 16;
constexpr int KVH = 2;
constexpr int G = 8;
constexpr int HD = 128;
constexpr int CHUNK = 128;
constexpr int PART = 132;
constexpr int TOPK = 16;
constexpr int LAYERS = 5;

__device__ __forceinline__ float bf(uint16_t x) { return __uint_as_float((uint32_t)x << 16); }
__device__ __forceinline__ uint16_t rb(float x) { return __bfloat16_as_ushort(__float2bfloat16_rn(x)); }
using tf_common::warp_sum;

struct V4 { float x, y, z, w; };
__device__ __forceinline__ V4 load4(const uint16_t* p) {
  const uint2 raw = *reinterpret_cast<const uint2*>(p);
  return {bf((uint16_t)raw.x), bf((uint16_t)(raw.x >> 16)), bf((uint16_t)raw.y), bf((uint16_t)(raw.y >> 16))};
}
__device__ __forceinline__ void store4(uint16_t* p, V4 v) {
  uint2 raw = {(uint32_t)rb(v.x) | ((uint32_t)rb(v.y) << 16), (uint32_t)rb(v.z) | ((uint32_t)rb(v.w) << 16)};
  *reinterpret_cast<uint2*>(p) = raw;
}
__device__ __forceinline__ V4 fma4(V4 a, float b, V4 c) {
  return {__fmaf_rn(a.x, b, c.x), __fmaf_rn(a.y, b, c.y), __fmaf_rn(a.z, b, c.z), __fmaf_rn(a.w, b, c.w)};
}
__device__ __forceinline__ bool beats(float a, int ia, float b, int ib) { return a > b || (a == b && ia < ib); }

struct NormArgs { uint32_t rows, width; float eps; uint32_t add; };
struct ConvArgs { uint32_t rows, width, block, groups, side; };
struct CtxArgs { uint32_t rows, pos0, ring; float eps, theta; };
struct BlockQkvArgs { uint32_t rows, block, pos0; float eps, theta; };
struct AttendArgs { uint32_t rows, anchor, from, lo, retained, keys, window, ring, chunks, causal; float scale; };
struct TopkArgs { uint32_t rows, vocab, k, stride; };
struct TopkSplitArgs { uint32_t rows, vocab, k, stride, splits; };
struct WalkArgs { uint32_t slots, rank, top, vocab; float softcap; };

// ABI-matched descriptors (see zig/src/families/qwen4/dflash2_config.zig).
struct HoldStreamDesc {
  uint64_t k_ring[LAYERS];
  uint64_t v_ring[LAYERS];
  uint32_t anchor_pos;
  uint32_t from;
  uint32_t lo;
  uint32_t retained;
  uint32_t keys;
  uint32_t chunks;
  uint32_t anchor_tok;
  uint32_t pad;
};
static_assert(sizeof(HoldStreamDesc) == 112, "HoldStreamDesc ABI size mismatch");

struct CtxStreamDesc {
  uint64_t k_ring[LAYERS];
  uint64_t v_ring[LAYERS];
};
static_assert(sizeof(CtxStreamDesc) == 80, "CtxStreamDesc ABI size mismatch");

struct CtxRowDesc {
  uint32_t stream_idx;
  uint32_t pos;
};
static_assert(sizeof(CtxRowDesc) == 8, "CtxRowDesc ABI size mismatch");

struct CtxBatchArgs { uint32_t rows, layer, ring; float eps, theta; };
struct BlockQkvBatchArgs { uint32_t streams, block; float eps, theta; };
struct AttendBatchArgs { uint32_t streams, block, layer, window, ring, chunk_len, launch_chunks, causal; float scale; };

__device__ void head_norm_rope(const uint16_t* src, const uint16_t* weight, uint32_t pos, float eps, float theta,
                               uint16_t* dst, float* nrm) {
  const int lane = threadIdx.x;
  float v[4], sum = 0.f;
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    v[j] = bf(src[lane + 32 * j]);
    sum = __fmaf_rn(v[j], v[j], sum);
  }
  const float inv = rsqrtf(warp_sum(sum) / 128.f + eps);
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int d = lane + 32 * j;
    nrm[d] = bf(rb(bf(weight[d]) * bf(rb(v[j] * inv))));
  }
  __syncwarp();
#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const int d = lane + 32 * j, i = d % 64;
    const float angle = (float)pos / powf(theta, (float)(2 * i) / 128.f);
    const float c = bf(rb(cosf(angle))), s = bf(rb(sinf(angle)));
    const float rot = d < 64 ? -nrm[d + 64] : nrm[d - 64];
    dst[d] = rb(bf(rb(nrm[d] * c)) + bf(rb(rot * s)));
  }
}

// Order-preserving finite BF16 -> sortable uint32 key (canonicalizes -0.0 -> +0.0; sentinel 0 = -INF).
__device__ __forceinline__ uint32_t bf16_ord(uint16_t raw) {
  const uint32_t r = (raw == 0x8000u) ? 0u : (uint32_t)raw;
  return r ^ ((r & 0x8000u) ? 0xffffu : 0x8000u);
}
__device__ __forceinline__ float ord_to_f32(uint32_t ord) {
  if (ord == 0u) return -CUDART_INF_F;
  const uint16_t raw = (uint16_t)(ord ^ ((ord & 0x8000u) ? 0x8000u : 0xffffu));
  return bf(raw);
}
__device__ __forceinline__ uint64_t pack_key(uint32_t ord, uint32_t tok) {
  return ((uint64_t)ord << 32) | (uint64_t)(0xffffffffu - tok);
}

constexpr float LOG2E = 1.4426950408889634074f;
constexpr float LN2   = 0.6931471805599453094f;
constexpr uint32_t LMH_WARM_B = 128u;
constexpr uint32_t LMH_WARM_STRIDE = 15u;

__device__ __forceinline__ float fast_exp2(float x) {
  float y;
  asm volatile("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ void cp_async16(void* sdst, const void* gsrc, int bytes) {
  const uint32_t s = static_cast<uint32_t>(__cvta_generic_to_shared(sdst));
  asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(s), "l"(gsrc), "r"(bytes) : "memory");
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void cp_async_wait0() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
__device__ __forceinline__ void cp_async_wait1() { asm volatile("cp.async.wait_group 1;" ::: "memory"); }
__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const void* smem_ptr) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void ldmatrix_x4_trans(uint32_t (&r)[4], const void* smem_ptr) {
  const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [%4];"
               : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(addr));
}
__device__ __forceinline__ void mma_bf16(float (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mma_u8(int (&d)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.u8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
               : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t pack_bf2(float a, float b) {
  return (uint32_t)rb(a) | ((uint32_t)rb(b) << 16);
}
__device__ __forceinline__ float fq_h2f_bits(uint16_t h) {
  const uint32_t s = uint32_t(h >> 15) << 31, e = (h >> 10) & 31, m = h & 1023;
  if (e == 0) {
    if (m == 0) return __uint_as_float(s);
    const float v = float(m) * (1.0f / 16777216.0f);
    return s ? -v : v;
  }
  if (e == 31) return __uint_as_float(s | 0x7F800000u | (m << 13));
  return __uint_as_float(s | ((e + 112) << 23) | (m << 13));
}
__device__ __forceinline__ uint16_t fq_f2bf_bits(float f) {
  const uint32_t u = __float_as_uint(f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return uint16_t((u >> 16) | 0x40u);
  return uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
__device__ __forceinline__ int fq_bf_ucol(int ucol) { return ucol ^ ((ucol & 32) >> 3); }

struct FusedHeadArgs {
  uint32_t rows, vocab, kt, ldx, cand_cap;
  float g, c;
};

__device__ __forceinline__ uint32_t lmh_warm_blk(uint32_t idx, uint32_t nblocks, uint32_t warm_blocks) {
  return (warm_blocks == LMH_WARM_B && nblocks >= LMH_WARM_B * LMH_WARM_STRIDE) ? (idx * LMH_WARM_STRIDE) : idx;
}
__device__ __forceinline__ uint32_t lmh_main_blk(uint32_t idx, uint32_t nblocks, uint32_t warm_blocks) {
  if (warm_blocks == LMH_WARM_B && nblocks >= LMH_WARM_B * LMH_WARM_STRIDE) {
    const uint32_t strided_main = LMH_WARM_B * (LMH_WARM_STRIDE - 1u);
    if (idx < strided_main) {
      const uint32_t grp = idx / (LMH_WARM_STRIDE - 1u);
      const uint32_t rem = idx - grp * (LMH_WARM_STRIDE - 1u);
      return grp * LMH_WARM_STRIDE + 1u + rem;
    }
    return LMH_WARM_B * LMH_WARM_STRIDE + (idx - strided_main);
  }
  return warm_blocks + idx;
}
__device__ __forceinline__ float lmh_conservative_cut(uint32_t thr_ord, float mg) {
  if (thr_ord == 0u || !(mg > 0.f) || !isfinite(mg)) return -CUDART_INF_F;
  const uint32_t lo_ord = (thr_ord > 1u) ? (thr_ord - 1u) : 0u;
  if (lo_ord == 0u) return -CUDART_INF_F;
  const float f = ord_to_f32(lo_ord);
  const float u = f / mg;
  return (u >= 0.f) ? (u * 0.995f) : (u * 1.005f);
}
__device__ __forceinline__ void lmh_emit_cand_cold(
    int acc_val, float cx, float mg, float sc_val, uint32_t tok, uint32_t vocab,
    int row, uint64_t thr64, uint32_t cand_cap,
    uint32_t* __restrict__ d_cnt, uint32_t* __restrict__ d_nf, uint64_t* __restrict__ d_cand) {
  if (tok >= vocab) return;
  const float z = __fmul_rn(__fsub_rn(__int2float_rn(acc_val), cx), __fmul_rn(mg, sc_val));
  const uint16_t raw = fq_f2bf_bits(z);
  if ((raw & 0x7f80u) == 0x7f80u) { atomicExch(&d_nf[row], 1u); return; }
  const uint64_t key = pack_key(bf16_ord(raw), tok);
  if (key > thr64) {
    const uint32_t pos = atomicAdd(&d_cnt[row], 1u);
    if (pos < cand_cap) d_cand[(size_t)row * cand_cap + pos] = key;
  }
}

template <int NT_MAX>
__device__ void lmh_warm_small_body(
    const uint4* __restrict__ w, const int8_t* __restrict__ xq, const float* __restrict__ xamax,
    const int32_t* __restrict__ xsum, const uint16_t* __restrict__ srow, FusedHeadArgs a,
    uint16_t* __restrict__ warm_logits, uint32_t warm_blocks) {
  constexpr int MAX_R = NT_MAX * 8, A_BYTES = 8192, B_BYTES = MAX_R * 64, STAGE = A_BYTES + B_BYTES;
  __shared__ __align__(16) uint8_t smem[3 * STAGE];
  const uint32_t lblk = blockIdx.x;
  if (lblk >= warm_blocks) return;
  const uint32_t nblocks = (a.vocab + 127u) / 128u;
  const int blk = (int)lmh_warm_blk(lblk, nblocks, warm_blocks);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g_id = lane >> 2, t_id = lane & 3;
  const int rows = (int)a.rows;
  auto sA = [&](int st) { return reinterpret_cast<uint4*>(smem + st * STAGE); };
  auto sB = [&](int st) { return smem + st * STAGE + A_BYTES; };
  const uint4* atab = w + (size_t)blk * a.kt * 512;
  const int c16 = tid & 3, br = tid >> 2;
  const uint8_t* xq_u8 = reinterpret_cast<const uint8_t*>(xq) + 16 * c16;
  const bool b_valid = (br < rows);
  const uint8_t* gsrc_b = xq_u8 + (size_t)(b_valid ? br : 0) * a.ldx;
  auto stage = [&](int h, int st) {
    const uint4* ap = atab + (size_t)h * 512 + tid;
    uint4* dp = sA(st) + tid;
#pragma unroll
    for (int m = 0; m < 4; ++m) cp_async16(dp + m * 128, ap + m * 128, 16);
    if (br < MAX_R) cp_async16(sB(st) + br * 64 + 16 * c16, gsrc_b + 64 * h, b_valid ? 16 : 0);
  };
  int acc[2][NT_MAX][4];
#pragma unroll
  for (int i = 0; i < 2; ++i) for (int n = 0; n < NT_MAX; ++n) for (int r = 0; r < 4; ++r) acc[i][n][r] = 0;
#pragma unroll
  for (int i = 0; i < 2; ++i) { if (i < (int)a.kt) stage(i, i); cp_async_commit(); }
  int st = 0;
  for (int h = 0; h < (int)a.kt; ++h) {
    cp_async_wait1();
    __syncthreads();
    const int nf = h + 2, nxt = (st == 0) ? 2 : (st - 1);
    if (nf < (int)a.kt) stage(nf, nxt);
    cp_async_commit();
    const uint4* a4 = sA(st) + (4 * warp) * 32 + lane;
    const uint8_t* sb_c = sB(st) + g_id * 64 + 16 * t_id;
    uint4 bb[NT_MAX], u0[2], u1[2];
#pragma unroll
    for (int n = 0; n < NT_MAX; ++n) bb[n] = *reinterpret_cast<const uint4*>(sb_c + 8 * n * 64);
#pragma unroll
    for (int i = 0; i < 2; ++i) { u0[i] = a4[(2 * i) * 32]; u1[i] = a4[(2 * i + 1) * 32]; }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const uint32_t a0[4] = {u0[i].x, u1[i].x, u0[i].y, u1[i].y};
#pragma unroll
      for (int n = 0; n < NT_MAX; ++n) mma_u8(acc[i][n], a0, bb[n].x, bb[n].y);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const uint32_t a1[4] = {u0[i].z, u1[i].z, u0[i].w, u1[i].w};
#pragma unroll
      for (int n = 0; n < NT_MAX; ++n) mma_u8(acc[i][n], a1, bb[n].z, bb[n].w);
    }
    st = (st == 2) ? 0 : (st + 1);
  }
  cp_async_wait0();
  __syncthreads();
  float2* sTok = reinterpret_cast<float2*>(smem + MAX_R * 256);
  if (tid < MAX_R) {
    sTok[tid] = (tid < rows) ? make_float2(__fmul_rn(a.c, __int2float_rn(xsum[tid])), __fmul_rn(xamax[tid], a.g))
                             : make_float2(0.f, 0.f);
  }
  __syncthreads();
  const int r_base = blk * 128 + 16 * g_id + 4 * warp;
  const uint2 sv = (r_base < (int)a.vocab) ? *reinterpret_cast<const uint2*>(srow + r_base) : make_uint2(0u, 0u);
  const float sc[4] = {fq_h2f_bits(uint16_t(sv.x)), fq_h2f_bits(uint16_t(sv.x >> 16)),
                       fq_h2f_bits(uint16_t(sv.y)), fq_h2f_bits(uint16_t(sv.y >> 16))};
  uint32_t* sBF = reinterpret_cast<uint32_t*>(smem);
  const int ucol_b = 8 * g_id + 2 * warp;
  const int ucol[2] = {fq_bf_ucol(ucol_b), fq_bf_ucol(ucol_b + 1)};
#pragma unroll
  for (int n = 0; n < NT_MAX; ++n) {
    const int lt = 8 * n + 2 * t_id;
    if (lt < rows) {
      const float2 tk0 = sTok[lt];
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        const float z0 = __fmul_rn(__fsub_rn(__int2float_rn(acc[i][n][0]), tk0.x), __fmul_rn(tk0.y, sc[2 * i]));
        const float z1 = __fmul_rn(__fsub_rn(__int2float_rn(acc[i][n][2]), tk0.x), __fmul_rn(tk0.y, sc[2 * i + 1]));
        sBF[lt * 64 + ucol[i]] = (uint32_t)fq_f2bf_bits(z0) | ((uint32_t)fq_f2bf_bits(z1) << 16);
      }
      if (lt + 1 < rows) {
        const float2 tk1 = sTok[lt + 1];
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          const float z0 = __fmul_rn(__fsub_rn(__int2float_rn(acc[i][n][1]), tk1.x), __fmul_rn(tk1.y, sc[2 * i]));
          const float z1 = __fmul_rn(__fsub_rn(__int2float_rn(acc[i][n][3]), tk1.x), __fmul_rn(tk1.y, sc[2 * i + 1]));
          sBF[(lt + 1) * 64 + ucol[i]] = (uint32_t)fq_f2bf_bits(z0) | ((uint32_t)fq_f2bf_bits(z1) << 16);
        }
      }
    }
  }
  __syncthreads();
  const int lt0 = tid >> 4, c4 = tid & 15, sc4 = c4 ^ (c4 >> 3);
  const int out_col = (int)lblk * 128 + 8 * c4;
  const uint32_t ldo = warm_blocks * 128u;
  for (int it = 0; it < NT_MAX; ++it) {
    const int tok = lt0 + 8 * it;
    if (tok >= rows) break;
    *reinterpret_cast<uint4*>(warm_logits + (size_t)tok * ldo + out_col) = reinterpret_cast<const uint4*>(sBF + tok * 64)[sc4];
  }
}

template <int NT_MAX>
__device__ void lmh_regdirect_small_body(
    const uint4* __restrict__ w, const int8_t* __restrict__ xq, const float* __restrict__ xamax,
    const int32_t* __restrict__ xsum, const uint16_t* __restrict__ srow, FusedHeadArgs a,
    uint32_t warm_blocks, uint32_t main_blocks,
    const uint64_t* __restrict__ d_thr64, uint32_t* __restrict__ d_cnt, uint32_t* __restrict__ d_nf,
    uint64_t* __restrict__ d_cand) {
  constexpr int MAX_R = NT_MAX * 8, A_BYTES = 8192, B_BYTES = MAX_R * 64, STAGE = A_BYTES + B_BYTES;
  __shared__ __align__(16) uint8_t smem[3 * STAGE];
  const uint32_t idx = blockIdx.x;
  if (idx >= main_blocks) return;
  const uint32_t nblocks = (a.vocab + 127u) / 128u;
  const int blk = (int)lmh_main_blk(idx, nblocks, warm_blocks);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g_id = lane >> 2, t_id = lane & 3;
  const int rows = (int)a.rows;
  auto sA = [&](int st) { return reinterpret_cast<uint4*>(smem + st * STAGE); };
  auto sB = [&](int st) { return smem + st * STAGE + A_BYTES; };
  const uint4* atab = w + (size_t)blk * a.kt * 512;
  const int c16 = tid & 3, br = tid >> 2;
  const uint8_t* xq_u8 = reinterpret_cast<const uint8_t*>(xq) + 16 * c16;
  const bool b_valid = (br < rows);
  const uint8_t* gsrc_b = xq_u8 + (size_t)(b_valid ? br : 0) * a.ldx;
  auto stage = [&](int h, int st) {
    const uint4* ap = atab + (size_t)h * 512 + tid;
    uint4* dp = sA(st) + tid;
#pragma unroll
    for (int m = 0; m < 4; ++m) cp_async16(dp + m * 128, ap + m * 128, 16);
    if (br < MAX_R) cp_async16(sB(st) + br * 64 + 16 * c16, gsrc_b + 64 * h, b_valid ? 16 : 0);
  };
  int acc[2][NT_MAX][4];
#pragma unroll
  for (int i = 0; i < 2; ++i) for (int n = 0; n < NT_MAX; ++n) for (int r = 0; r < 4; ++r) acc[i][n][r] = 0;
#pragma unroll
  for (int i = 0; i < 2; ++i) { if (i < (int)a.kt) stage(i, i); cp_async_commit(); }
  int st = 0;
  for (int h = 0; h < (int)a.kt; ++h) {
    cp_async_wait1();
    __syncthreads();
    const int nf = h + 2, nxt = (st == 0) ? 2 : (st - 1);
    if (nf < (int)a.kt) stage(nf, nxt);
    cp_async_commit();
    const uint4* a4 = sA(st) + (4 * warp) * 32 + lane;
    const uint8_t* sb_c = sB(st) + g_id * 64 + 16 * t_id;
    uint4 bb[NT_MAX], u0[2], u1[2];
#pragma unroll
    for (int n = 0; n < NT_MAX; ++n) bb[n] = *reinterpret_cast<const uint4*>(sb_c + 8 * n * 64);
#pragma unroll
    for (int i = 0; i < 2; ++i) { u0[i] = a4[(2 * i) * 32]; u1[i] = a4[(2 * i + 1) * 32]; }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const uint32_t a0[4] = {u0[i].x, u1[i].x, u0[i].y, u1[i].y};
#pragma unroll
      for (int n = 0; n < NT_MAX; ++n) mma_u8(acc[i][n], a0, bb[n].x, bb[n].y);
    }
#pragma unroll
    for (int i = 0; i < 2; ++i) {
      const uint32_t a1[4] = {u0[i].z, u1[i].z, u0[i].w, u1[i].w};
#pragma unroll
      for (int n = 0; n < NT_MAX; ++n) mma_u8(acc[i][n], a1, bb[n].z, bb[n].w);
    }
    st = (st == 2) ? 0 : (st + 1);
  }
  cp_async_wait0();
  __syncthreads();

  struct RowMeta { uint64_t thr64; float cx, mg, cut_u; };
  RowMeta* sMeta = reinterpret_cast<RowMeta*>(smem);
  if (tid < MAX_R) {
    if (tid < rows) {
      const float cx = __fmul_rn(a.c, __int2float_rn(xsum[tid]));
      const float mg = __fmul_rn(xamax[tid], a.g);
      const uint64_t t64 = d_thr64[tid];
      sMeta[tid] = {t64, cx, mg, lmh_conservative_cut((uint32_t)(t64 >> 32), mg)};
    } else {
      sMeta[tid] = {~0ull, 0.f, 0.f, CUDART_INF_F};
    }
  }
  __syncthreads();
  const int r_base = blk * 128 + 16 * g_id + 4 * warp;
  const uint2 sv = (r_base < (int)a.vocab) ? *reinterpret_cast<const uint2*>(srow + r_base) : make_uint2(0u, 0u);
  const float sc[4] = {fq_h2f_bits(uint16_t(sv.x)), fq_h2f_bits(uint16_t(sv.x >> 16)),
                       fq_h2f_bits(uint16_t(sv.y)), fq_h2f_bits(uint16_t(sv.y >> 16))};
#pragma unroll
  for (int n = 0; n < NT_MAX; ++n) {
    const int lt0 = 8 * n + 2 * t_id;
    if (lt0 < rows) {
      const RowMeta m0 = sMeta[lt0];
      const float cx0 = m0.cx, cut0 = m0.cut_u;
      uint32_t hit0 = 0u;
#pragma unroll
      for (int i = 0; i < 2; ++i) {
        if (!(((float)acc[i][n][0] - cx0) * sc[2 * i] < cut0)) hit0 |= (1u << (2 * i));
        if (!(((float)acc[i][n][2] - cx0) * sc[2 * i + 1] < cut0)) hit0 |= (1u << (2 * i + 1));
      }
      if (__builtin_expect(hit0 != 0u, 0)) {
        for (int i = 0; i < 2; ++i) {
          if (hit0 & (1u << (2 * i))) lmh_emit_cand_cold(acc[i][n][0], cx0, m0.mg, sc[2 * i], (uint32_t)(r_base + 2 * i), a.vocab, lt0, m0.thr64, a.cand_cap, d_cnt, d_nf, d_cand);
          if (hit0 & (1u << (2 * i + 1))) lmh_emit_cand_cold(acc[i][n][2], cx0, m0.mg, sc[2 * i + 1], (uint32_t)(r_base + 2 * i + 1), a.vocab, lt0, m0.thr64, a.cand_cap, d_cnt, d_nf, d_cand);
        }
      }
      if (lt0 + 1 < rows) {
        const RowMeta m1 = sMeta[lt0 + 1];
        const float cx1 = m1.cx, cut1 = m1.cut_u;
        uint32_t hit1 = 0u;
#pragma unroll
        for (int i = 0; i < 2; ++i) {
          if (!(((float)acc[i][n][1] - cx1) * sc[2 * i] < cut1)) hit1 |= (1u << (2 * i));
          if (!(((float)acc[i][n][3] - cx1) * sc[2 * i + 1] < cut1)) hit1 |= (1u << (2 * i + 1));
        }
        if (__builtin_expect(hit1 != 0u, 0)) {
          for (int i = 0; i < 2; ++i) {
            if (hit1 & (1u << (2 * i))) lmh_emit_cand_cold(acc[i][n][1], cx1, m1.mg, sc[2 * i], (uint32_t)(r_base + 2 * i), a.vocab, lt0 + 1, m1.thr64, a.cand_cap, d_cnt, d_nf, d_cand);
            if (hit1 & (1u << (2 * i + 1))) lmh_emit_cand_cold(acc[i][n][3], cx1, m1.mg, sc[2 * i + 1], (uint32_t)(r_base + 2 * i + 1), a.vocab, lt0 + 1, m1.thr64, a.cand_cap, d_cnt, d_nf, d_cand);
          }
        }
      }
    }
  }
}
}  // namespace

// Widen BF16 [count] to FP32 [count].
extern "C" __global__ void __launch_bounds__(256) q4_df2_widen(
    const uint16_t* __restrict__ src, float* __restrict__ dst, uint32_t count) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count) dst[i] = bf(src[i]);
}

// Assemble per-stream [anchor_emb, mask_emb, ..., mask_emb] directly into FP32 residual.
// Grid: ((hidden + 255) / 256, block, streams).
extern "C" __global__ void __launch_bounds__(256) q4_df2_build_resid(
    const uint16_t* __restrict__ anc_emb, const uint16_t* __restrict__ mask_emb,
    float* __restrict__ resid, uint32_t streams, uint32_t block, uint32_t hidden) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t r = blockIdx.y;
  const uint32_t s = blockIdx.z;
  if (s >= streams || r >= block || c >= hidden) return;
  const uint16_t v = (r == 0) ? anc_emb[(size_t)s * hidden + c] : mask_emb[c];
  resid[((size_t)s * block + r) * hidden + c] = bf(v);
}

// Gather arbitrary device tap rows [rows] into contiguous [rows, row_elems] BF16.
extern "C" __global__ void __launch_bounds__(256) q4_df2_gather_taps(
    const uint64_t* __restrict__ src_ptrs, uint16_t* __restrict__ dst, uint32_t rows, uint32_t row_elems) {
  const uint32_t r = blockIdx.y;
  if (r >= rows) return;
  const uint64_t src_addr = src_ptrs[r];
  uint16_t* out_row = dst + (size_t)r * row_elems;
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (src_addr == 0u) {
    if ((((uint64_t)out_row) & 15u) == 0u && (row_elems & 7u) == 0u) {
      const uint32_t vecs = row_elems >> 3;
      if (tid < vecs) reinterpret_cast<uint4*>(out_row)[tid] = make_uint4(0u, 0u, 0u, 0u);
    } else {
      const uint32_t base = tid * 8;
      for (uint32_t j = 0; j < 8 && base + j < row_elems; ++j) out_row[base + j] = 0u;
    }
    return;
  }
  if (((src_addr | (uint64_t)out_row) & 15u) == 0u && (row_elems & 7u) == 0u) {
    const uint32_t vecs = row_elems >> 3;
    if (tid < vecs) {
      reinterpret_cast<uint4*>(out_row)[tid] = reinterpret_cast<const uint4*>(src_addr)[tid];
    }
  } else {
    const uint16_t* src_row = reinterpret_cast<const uint16_t*>(src_addr);
    const uint32_t base = tid * 8;
    for (uint32_t j = 0; j < 8 && base + j < row_elems; ++j) out_row[base + j] = src_row[base + j];
  }
}

// Copy tapped [rows, hidden] BF16 into [rows, taps_n, hidden] at slot tap_idx.
extern "C" __global__ void __launch_bounds__(256) q4_df2_tap_copy(
    const uint16_t* __restrict__ src, uint16_t* __restrict__ dst,
    uint32_t rows, uint32_t hidden, uint32_t taps_n, uint32_t tap_idx) {
  const uint32_t r = blockIdx.y;
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows || c >= hidden) return;
  dst[((size_t)r * taps_n + tap_idx) * hidden + c] = src[(size_t)r * hidden + c];
}

// Reduce 4-stream HC residual [rows, streams, hidden] BF16 into [rows, taps_n, hidden] at tap_idx.
// mode: 0 = stream 0, 1 = mean over streams, 2 = sum over streams.
extern "C" __global__ void __launch_bounds__(256) q4_df2_tap_hc_reduce(
    const uint16_t* __restrict__ src, uint16_t* __restrict__ dst,
    uint32_t rows, uint32_t hidden, uint32_t streams, uint32_t taps_n, uint32_t tap_idx, uint32_t mode) {
  const uint32_t r = blockIdx.y;
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows || c >= hidden) return;
  const size_t base = (size_t)r * streams * hidden;
  uint16_t out;
  if (mode == 0) {
    out = src[base + c];
  } else {
    float acc = 0.f;
    for (uint32_t s = 0; s < streams; ++s) acc += bf(src[base + (size_t)s * hidden + c]);
    if (mode == 1) acc /= (float)streams;
    out = rb(acc);
  }
  dst[((size_t)r * taps_n + tap_idx) * hidden + c] = out;
}

extern "C" __global__ void __launch_bounds__(256) q4_df2_norm16(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ weight, NormArgs a, uint16_t* __restrict__ out) {
  __shared__ float part[8];
  const int row = blockIdx.x, t = threadIdx.x;
  if (row >= a.rows) return;
  const uint16_t* xr = x + (size_t)row * a.width;
  float sum = 0.f;
  for (uint32_t i = t; i < a.width; i += 256) { const float v = bf(xr[i]); sum = __fmaf_rn(v, v, sum); }
  const float ws = warp_sum(sum);
  if ((t & 31) == 0) part[t >> 5] = ws;
  __syncthreads();
  float total = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) total += part[j];
  const float inv = rsqrtf(total / (float)a.width + a.eps);
  uint16_t* dst = out + (size_t)row * a.width;
  for (uint32_t i = t; i < a.width; i += 256) dst[i] = rb(bf(weight[i]) * bf(rb(bf(xr[i]) * inv)));
}

extern "C" __global__ void __launch_bounds__(256) q4_df2_norm(
    float* __restrict__ residual, const uint16_t* __restrict__ x, const uint16_t* __restrict__ weight,
    NormArgs a, uint16_t* __restrict__ out) {
  __shared__ float part[8];
  const int row = blockIdx.x, t = threadIdx.x;
  if (row >= a.rows) return;
  float* r = residual + (size_t)row * a.width;
  const uint16_t* xr = x + (size_t)row * a.width;
  float sum = 0.f;
  for (uint32_t i = t; i < a.width; i += 256) {
    float v = r[i];
    if (a.add) { v = bf(rb(v + bf(xr[i]))); r[i] = v; }
    sum = __fmaf_rn(v, v, sum);
  }
  const float ws = warp_sum(sum);
  if ((t & 31) == 0) part[t >> 5] = ws;
  __syncthreads();
  float total = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) total += part[j];
  const float inv = rsqrtf(total / (float)a.width + a.eps);
  uint16_t* dst = out + (size_t)row * a.width;
  for (uint32_t i = t; i < a.width; i += 256) dst[i] = rb(bf(weight[i]) * bf(rb(r[i] * inv)));
}

// Fused final residual add + RMSNorm packing only draft rows 1..(block-1) for all streams
// contiguously into out_draft [streams * (block - 1), width]. Grid: (block - 1, streams).
extern "C" __global__ void __launch_bounds__(256) q4_df2_final_norm_draft(
    float* __restrict__ residual, const uint16_t* __restrict__ x, const uint16_t* __restrict__ weight,
    uint32_t streams, uint32_t block, uint32_t width, float eps, uint16_t* __restrict__ out_draft) {
  __shared__ float part[8];
  const uint32_t slot = blockIdx.x, s = blockIdx.y, t = threadIdx.x;
  const uint32_t slots = block - 1;
  if (s >= streams || slot >= slots) return;
  const uint32_t src_row = s * block + (slot + 1);
  const uint32_t dst_row = s * slots + slot;
  float* r = residual + (size_t)src_row * width;
  const uint16_t* xr = x + (size_t)src_row * width;
  float sum = 0.f;
  for (uint32_t i = t; i < width; i += 256) {
    const float v = bf(rb(r[i] + bf(xr[i])));
    r[i] = v;
    sum = __fmaf_rn(v, v, sum);
  }
  const float ws = warp_sum(sum);
  if ((t & 31) == 0) part[t >> 5] = ws;
  __syncthreads();
  float total = 0.f;
#pragma unroll
  for (int j = 0; j < 8; ++j) total += part[j];
  const float inv = rsqrtf(total / (float)width + eps);
  uint16_t* dst = out_draft + (size_t)dst_row * width;
  for (uint32_t i = t; i < width; i += 256) dst[i] = rb(bf(weight[i]) * bf(rb(r[i] * inv)));
}

extern "C" __global__ void __launch_bounds__(256) q4_df2_conv(
    const uint16_t* __restrict__ x, const uint16_t* __restrict__ dyn, const uint16_t* __restrict__ base,
    ConvArgs a, uint16_t* __restrict__ out) {
  const int r = blockIdx.y, ch = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= a.rows || ch >= a.width) return;
  const uint32_t group = ch / (a.width / a.groups);
  const uint16_t* d = dyn + (size_t)r * 4 * a.groups + a.side * 2 * a.groups;
  const float c0 = bf(rb(bf(base[a.side * 2 * a.width + ch]) + bf(d[group])));
  const float c1 = bf(rb(bf(base[(a.side * 2 + 1) * a.width + ch]) + bf(d[a.groups + group])));
  float y = bf(rb(c0 * bf(x[(size_t)r * a.width + ch])));
  if (r % a.block >= 1) y = bf(rb(y + bf(rb(c1 * bf(x[(size_t)(r - 1) * a.width + ch])))));
  out[(size_t)r * a.width + ch] = rb(y);
}

// Fused ctx_kv input layout: each row has [K (KVH*HD) | V (KVH*HD)].
extern "C" __global__ void __launch_bounds__(32) q4_df2_ctx_kv(
    const uint16_t* __restrict__ ckv, const uint16_t* __restrict__ kw,
    CtxArgs a, uint16_t* __restrict__ k_ring, uint16_t* __restrict__ v_ring) {
  __shared__ float nrm[128];
  const int head = blockIdx.x, row = blockIdx.y;
  if (head >= KVH || row >= a.rows) return;
  const uint32_t pos = a.pos0 + row, slot = pos % a.ring;
  const size_t row_base = (size_t)row * (2 * KVH * HD);
  const uint16_t* kr = ckv + row_base + (size_t)head * HD;
  const uint16_t* vr = ckv + row_base + (size_t)(KVH + head) * HD;
  head_norm_rope(kr, kw, pos, a.eps, a.theta, k_ring + ((size_t)slot * KVH + head) * HD, nrm);
  uint16_t* vd = v_ring + ((size_t)slot * KVH + head) * HD;
#pragma unroll
  for (int j = 0; j < 4; ++j) vd[threadIdx.x + 32 * j] = vr[threadIdx.x + 32 * j];
}

// Batched multi-stream ctx_kv: scatters normalized+RoPE K and raw V into per-stream KV rings.
extern "C" __global__ void __launch_bounds__(32) q4_df2_ctx_kv_batched(
    const uint16_t* __restrict__ ckv, const uint16_t* __restrict__ kw,
    const CtxStreamDesc* __restrict__ streams, const CtxRowDesc* __restrict__ rdesc, CtxBatchArgs a) {
  __shared__ float nrm[128];
  const int head = blockIdx.x, row = blockIdx.y;
  if (head >= KVH || row >= (int)a.rows) return;
  const CtxRowDesc rd = rdesc[row];
  if (rd.stream_idx == 0xffffffffu) return;
  const uint32_t pos = rd.pos, slot = pos % a.ring;
  const CtxStreamDesc sd = streams[rd.stream_idx];
  uint16_t* k_ring = reinterpret_cast<uint16_t*>(sd.k_ring[a.layer]);
  uint16_t* v_ring = reinterpret_cast<uint16_t*>(sd.v_ring[a.layer]);
  const size_t row_base = (size_t)row * (2 * KVH * HD);
  const uint16_t* kr = ckv + row_base + (size_t)head * HD;
  const uint16_t* vr = ckv + row_base + (size_t)(KVH + head) * HD;
  head_norm_rope(kr, kw, pos, a.eps, a.theta, k_ring + ((size_t)slot * KVH + head) * HD, nrm);
  uint16_t* vd = v_ring + ((size_t)slot * KVH + head) * HD;
#pragma unroll
  for (int j = 0; j < 4; ++j) vd[threadIdx.x + 32 * j] = vr[threadIdx.x + 32 * j];
}

// Fused block qkv input layout: each row has [Q (QH*HD) | K (KVH*HD) | V (KVH*HD)].
extern "C" __global__ void __launch_bounds__(32) q4_df2_block_qkv(
    const uint16_t* __restrict__ qkv, const uint16_t* __restrict__ qw, const uint16_t* __restrict__ kw,
    BlockQkvArgs a, uint16_t* __restrict__ q, uint16_t* __restrict__ kb, uint16_t* __restrict__ vb) {
  __shared__ float nrm[128];
  const int unit = blockIdx.x, row = blockIdx.y;
  if (unit >= QH + KVH || row >= a.rows) return;
  const uint32_t pos = a.pos0 + row % a.block;
  const size_t row_base = (size_t)row * ((QH + 2 * KVH) * HD);
  if (unit < QH) {
    const uint16_t* qr = qkv + row_base + (size_t)unit * HD;
    head_norm_rope(qr, qw, pos, a.eps, a.theta, q + ((size_t)row * QH + unit) * HD, nrm);
    return;
  }
  const int head = unit - QH;
  const uint16_t* kr = qkv + row_base + (size_t)(QH + head) * HD;
  const uint16_t* vr = qkv + row_base + (size_t)(QH + KVH + head) * HD;
  const size_t off = ((size_t)row * KVH + head) * HD;
  head_norm_rope(kr, kw, pos, a.eps, a.theta, kb + off, nrm);
#pragma unroll
  for (int j = 0; j < 4; ++j) vb[off + threadIdx.x + 32 * j] = vr[threadIdx.x + 32 * j];
}

// Batched multi-stream block QKV norm + RoPE. Grid: (QH + KVH, block, streams).
extern "C" __global__ void __launch_bounds__(32) q4_df2_block_qkv_batched(
    const uint16_t* __restrict__ qkv, const uint16_t* __restrict__ qw, const uint16_t* __restrict__ kw,
    const HoldStreamDesc* __restrict__ descs, BlockQkvBatchArgs a,
    uint16_t* __restrict__ q, uint16_t* __restrict__ kb, uint16_t* __restrict__ vb) {
  __shared__ float nrm[128];
  const int unit = blockIdx.x, r = blockIdx.y, s = blockIdx.z;
  if (unit >= QH + KVH || r >= (int)a.block || s >= (int)a.streams) return;
  const uint32_t row = (uint32_t)s * a.block + (uint32_t)r;
  const uint32_t pos = descs[s].anchor_pos + (uint32_t)r;
  const size_t row_base = (size_t)row * ((QH + 2 * KVH) * HD);
  if (unit < QH) {
    const uint16_t* qr = qkv + row_base + (size_t)unit * HD;
    head_norm_rope(qr, qw, pos, a.eps, a.theta, q + ((size_t)row * QH + unit) * HD, nrm);
    return;
  }
  const int head = unit - QH;
  const uint16_t* kr = qkv + row_base + (size_t)(QH + head) * HD;
  const uint16_t* vr = qkv + row_base + (size_t)(QH + KVH + head) * HD;
  const size_t off = ((size_t)row * KVH + head) * HD;
  head_norm_rope(kr, kw, pos, a.eps, a.theta, kb + off, nrm);
#pragma unroll
  for (int j = 0; j < 4; ++j) vb[off + threadIdx.x + 32 * j] = vr[threadIdx.x + 32 * j];
}

extern "C" __global__ void __launch_bounds__(32) q4_df2_attend(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ kb, const uint16_t* __restrict__ vb,
    const uint16_t* __restrict__ k_ring, const uint16_t* __restrict__ v_ring, AttendArgs a, float* __restrict__ part) {
  const int kh = blockIdx.x, row = blockIdx.y, chunk = blockIdx.z, lane = threadIdx.x;
  if (kh >= KVH || row >= a.rows || chunk * CHUNK >= a.keys) return;
  const uint32_t reach = a.anchor + row + 1;
  const uint32_t row_lo = max(a.from, reach > a.window ? reach - a.window : 0u);
  const uint16_t* qr = q + ((size_t)row * QH + kh * G) * HD;
  V4 out[G];
  float maximum[G], total[G];
#pragma unroll
  for (int g = 0; g < G; ++g) { maximum[g] = -CUDART_INF_F; total[g] = 0.f; out[g] = {0.f, 0.f, 0.f, 0.f}; }
  const uint32_t first = chunk * CHUNK, last = min(a.keys, first + CHUNK);
  for (uint32_t base = first; base < last; base += 32) {
    const uint32_t key = base + lane;
    const bool in_range = key < last, is_ctx = key < a.retained;
    const bool blk_ok = !a.causal || (key - a.retained <= (uint32_t)row);
    const bool live = in_range && (is_ctx ? (a.lo + key >= row_lo) : blk_ok);
    float dot[G];
#pragma unroll
    for (int g = 0; g < G; ++g) dot[g] = 0.f;
    uint32_t row_off = 0;
    if (in_range) {
      const uint32_t krow = is_ctx ? (a.lo + key) % a.ring : key - a.retained;
      row_off = (krow * KVH + kh) * HD;
      const uint16_t* kp = (is_ctx ? k_ring : kb) + row_off;
#pragma unroll
      for (int d = 0; d < 32; ++d) {
        const V4 kv = load4(kp + d * 4);
#pragma unroll
        for (int g = 0; g < G; ++g) {
          const V4 qv = load4(qr + (g * 32 + d) * 4);
          dot[g] = __fmaf_rn(qv.w, kv.w, __fmaf_rn(qv.z, kv.z, __fmaf_rn(qv.y, kv.y, __fmaf_rn(qv.x, kv.x, dot[g]))));
        }
      }
    }
    float p[G];
#pragma unroll
    for (int g = 0; g < G; ++g) {
      float score = live ? dot[g] * a.scale : -CUDART_INF_F;
      bool nan = isnan(maximum[g]) || __any_sync(0xffffffffu, isnan(score));
      float mx = score;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const float other = __shfl_xor_sync(0xffffffffu, mx, o);
        mx = fmaxf(mx, other);
      }
      const float next = nan ? CUDART_NAN_F : fmaxf(maximum[g], mx);
      const float old_w = maximum[g] == -CUDART_INF_F ? 0.f : expf(maximum[g] - next);
      p[g] = live ? expf(score - next) : 0.f;
      total[g] = __fmaf_rn(total[g], old_w, warp_sum(p[g]));
      out[g].x *= old_w; out[g].y *= old_w; out[g].z *= old_w; out[g].w *= old_w;
      maximum[g] = next;
    }
    const uint32_t count = min(32u, last - base);
    for (uint32_t j = 0; j < count; ++j) {
      const bool seen = __shfl_sync(0xffffffffu, (int)live, j) != 0;
      const uint32_t off = __shfl_sync(0xffffffffu, row_off, j);
      const uint16_t* vp = (base + j < a.retained ? v_ring : vb) + off;
      const V4 x = seen ? load4(vp + lane * 4) : V4{0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int g = 0; g < G; ++g) {
        const float weight = __shfl_sync(0xffffffffu, p[g], j);
        out[g] = {__fmaf_rn(weight, x.x, out[g].x), __fmaf_rn(weight, x.y, out[g].y),
                  __fmaf_rn(weight, x.z, out[g].z), __fmaf_rn(weight, x.w, out[g].w)};
      }
    }
  }
  const size_t base_p = (((size_t)row * KVH + kh) * a.chunks + chunk) * G * PART;
#pragma unroll
  for (int g = 0; g < G; ++g) {
    float* dst = part + base_p + (size_t)g * PART;
    *reinterpret_cast<float4*>(dst + lane * 4) = make_float4(out[g].x, out[g].y, out[g].z, out[g].w);
    if (lane == 0) { dst[HD] = maximum[g]; dst[HD + 1] = total[g]; }
  }
}

extern "C" __global__ void __launch_bounds__(32) q4_df2_attend_merge(
    const float* __restrict__ part, AttendArgs a, uint16_t* __restrict__ out) {
  const int head = blockIdx.x, row = blockIdx.y, lane = threadIdx.x;
  if (head >= QH || row >= a.rows) return;
  const int kh = head / G, g = head % G;
  const float* first = part + (((size_t)row * KVH + kh) * a.chunks * G + g) * PART;
  const size_t step = G * PART;
  float maximum = -CUDART_INF_F;
  for (uint32_t c = 0; c < a.chunks; ++c) {
    const float v = first[c * step + HD];
    maximum = (isnan(v) || isnan(maximum)) ? CUDART_NAN_F : fmaxf(maximum, v);
  }
  V4 acc = {0.f, 0.f, 0.f, 0.f};
  float total = 0.f;
  for (uint32_t c = 0; c < a.chunks; ++c) {
    const float* p = first + c * step;
    if (p[HD] == -CUDART_INF_F) continue;
    const float w = expf(p[HD] - maximum);
    total = __fmaf_rn(p[HD + 1], w, total);
    const float4 v = *reinterpret_cast<const float4*>(p + lane * 4);
    acc = fma4({v.x, v.y, v.z, v.w}, w, acc);
  }
  const size_t qi = ((size_t)row * QH + head) * HD + lane * 4;
  if (total == 0.f) store4(out + qi, {0.f, 0.f, 0.f, 0.f});
  else store4(out + qi, {acc.x / total, acc.y / total, acc.z / total, acc.w / total});
}

// Batched multi-stream cross + block attention (8x-Less-KV 2-Term BF16 WMMA FlashDecoding):
// 128 threads (4 warps), 32 KiB static SMEM (double-buffered cp.async KV tiles, BN=32, XOR swizzle, 0 spills).
// ONE CTA processes ALL block=8 rows x G=8 GQA heads (64 Q-vectors) against each loaded KV tile,
// cutting drafter KV HBM reads by 8x while preserving exact causal/sliding-window mask (< 2e-6 max FP32 err).
// Grid: (KVH * launch_chunks, 1, streams), block: 128.
extern "C" __global__ void __launch_bounds__(128, 2) q4_df2_attend_batched(
    const uint16_t* __restrict__ q, const uint16_t* __restrict__ kb, const uint16_t* __restrict__ vb,
    const HoldStreamDesc* __restrict__ descs, AttendBatchArgs a, float* __restrict__ part) {
  __shared__ uint4 sm_kv[2][2][32][16];  // 2 stages x (K, V) x 32 keys x 128 BF16 = 32,768 B

  const int kh = blockIdx.x % KVH;
  const int chunk = blockIdx.x / KVH;
  const int s = blockIdx.z;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int g_id = lane >> 2;
  const int t_id = lane & 3;

  if (chunk >= (int)a.launch_chunks || s >= (int)a.streams) return;
  const HoldStreamDesc& d = descs[s];
  const uint32_t first = (uint32_t)chunk * a.chunk_len;
  if (first >= d.keys) return;
  const uint32_t last = min(d.keys, first + a.chunk_len);

  const uint16_t* k_ring = reinterpret_cast<const uint16_t*>(d.k_ring[a.layer]);
  const uint16_t* v_ring = reinterpret_cast<const uint16_t*>(d.v_ring[a.layer]);
  const uint16_t* kb_s = kb + (size_t)s * a.block * KVH * HD;
  const uint16_t* vb_s = vb + (size_t)s * a.block * KVH * HD;

  // Stage all 64 Q rows (block=8 x G=8) into sm_kv[0][0..1] (16 KiB) with coalesced uint4 loads.
  {
    const int c16 = tid & 15;
    const int r_lane = tid >> 4;
#pragma unroll
    for (int it = 0; it < 8; ++it) {
      const int qm = it * 8 + r_lane;
      const int br = qm >> 3;
      const int gh = qm & 7;
      const int half = qm >> 5;
      const int sub = qm & 31;
      uint4 v = make_uint4(0u, 0u, 0u, 0u);
      if (br < (int)a.block) {
        const size_t global_row = (size_t)s * a.block + (size_t)br;
        v = reinterpret_cast<const uint4*>(q + (global_row * QH + (size_t)kh * G + gh) * HD)[c16];
      }
      sm_kv[0][half][sub][c16 ^ (sub & 7)] = v;
    }
  }
  __syncthreads();

  // Each warp loads its 16 Q rows (2 block rows x 8 GQA heads) into registers via ldmatrix.x4.
  uint32_t q_frag[8][4];
  {
    const int half = warp >> 1;
    const int sub_base = (warp & 1) * 16;
    const int q_row = sub_base + (lane & 7) + ((lane & 8) ? 8 : 0);
    const int q_c_off = (lane >> 4);
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const int c16 = 2 * ks + q_c_off;
      ldmatrix_x4(q_frag[ks], &sm_kv[0][half][q_row][c16 ^ (q_row & 7)]);
    }
  }
  __syncthreads();

  const uint32_t r0 = (uint32_t)(2 * warp);
  const uint32_t r1 = r0 + 1u;
  const uint32_t reach0 = d.anchor_pos + r0 + 1u;
  const uint32_t reach1 = d.anchor_pos + r1 + 1u;
  const uint32_t row_lo0 = max(d.from, reach0 > a.window ? reach0 - a.window : 0u);
  const uint32_t row_lo1 = max(d.from, reach1 > a.window ? reach1 - a.window : 0u);
  const float scale_log2 = a.scale * LOG2E;

  float o_acc[16][4];
#pragma unroll
  for (int di = 0; di < 16; ++di) {
    o_acc[di][0] = 0.f; o_acc[di][1] = 0.f; o_acc[di][2] = 0.f; o_acc[di][3] = 0.f;
  }
  float m0 = -CUDART_INF_F, m1 = -CUDART_INF_F;
  float total0 = 0.f, total1 = 0.f;

  auto stage_kv = [&](uint32_t tile_base, int st) {
    const int c16 = tid & 15;
    const int r_lane = tid >> 4;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
      const int kl = it * 8 + r_lane;
      const int sc16 = c16 ^ (kl & 7);
      const uint32_t key = tile_base + (uint32_t)kl;
      if (key < last) {
        const bool is_ctx = key < d.retained;
        const uint32_t krow = is_ctx ? ((d.lo + key) % a.ring) : (key - d.retained);
        const size_t row_off = ((size_t)krow * KVH + kh) * HD + (size_t)c16 * 8;
        cp_async16(&sm_kv[st][0][kl][sc16], (is_ctx ? k_ring : kb_s) + row_off, 16);
        cp_async16(&sm_kv[st][1][kl][sc16], (is_ctx ? v_ring : vb_s) + row_off, 16);
      } else {
        cp_async16(&sm_kv[st][0][kl][sc16], kb_s, 0);
        cp_async16(&sm_kv[st][1][kl][sc16], vb_s, 0);
      }
    }
    cp_async_commit();
  };

  const int k_row_lo = (lane & 7) + ((lane & 16) ? 8 : 0);
  const int k_c_off = (lane >> 3) & 1;
  const int v_row_in16 = (lane & 15);
  const int v_c_off = (lane >> 4);
  const uint32_t n_tiles = (last - first + 31u) >> 5;
  stage_kv(first, 0);
  if (n_tiles > 1u) stage_kv(first + 32u, 1);

  int st = 0;
  for (uint32_t ti = 0; ti < n_tiles; ++ti) {
    if (ti + 1u < n_tiles) cp_async_wait1();
    else cp_async_wait0();
    __syncthreads();
    const uint32_t tile_base = first + ti * 32u;

    float S[4][4];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) { S[ni][0] = 0.f; S[ni][1] = 0.f; S[ni][2] = 0.f; S[ni][3] = 0.f; }
#pragma unroll
    for (int ks = 0; ks < 8; ++ks) {
      const int c16 = 2 * ks + k_c_off;
      uint32_t kb0[4], kb1[4];
      ldmatrix_x4(kb0, &sm_kv[st][0][k_row_lo][c16 ^ (k_row_lo & 7)]);
      ldmatrix_x4(kb1, &sm_kv[st][0][k_row_lo + 16][c16 ^ (k_row_lo & 7)]);
      mma_bf16(S[0], q_frag[ks], kb0[0], kb0[1]);
      mma_bf16(S[1], q_frag[ks], kb0[2], kb0[3]);
      mma_bf16(S[2], q_frag[ks], kb1[0], kb1[1]);
      mma_bf16(S[3], q_frag[ks], kb1[2], kb1[3]);
    }

    const bool full_live = (tile_base + 32u <= d.retained) && (tile_base + 32u <= last) && (d.lo + tile_base >= row_lo1);
    float tmax0 = -CUDART_INF_F, tmax1 = -CUDART_INF_F;
    bool nan0 = isnan(m0), nan1 = isnan(m1);
    if (full_live) {
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        S[ni][0] *= scale_log2; S[ni][1] *= scale_log2; S[ni][2] *= scale_log2; S[ni][3] *= scale_log2;
        nan0 = nan0 || isnan(S[ni][0]) || isnan(S[ni][1]);
        nan1 = nan1 || isnan(S[ni][2]) || isnan(S[ni][3]);
        tmax0 = fmaxf(tmax0, fmaxf(S[ni][0], S[ni][1]));
        tmax1 = fmaxf(tmax1, fmaxf(S[ni][2], S[ni][3]));
      }
    } else {
      auto is_live = [&](uint32_t k, uint32_t r, uint32_t rlo) -> bool {
        if (k >= last) return false;
        if (k < d.retained) return (d.lo + k) >= rlo;
        return (!a.causal) || (k - d.retained <= r);
      };
#pragma unroll
      for (int ni = 0; ni < 4; ++ni) {
        const uint32_t k0 = tile_base + (uint32_t)(8 * ni + 2 * t_id), k1 = k0 + 1u;
        S[ni][0] = is_live(k0, r0, row_lo0) ? (S[ni][0] * scale_log2) : -CUDART_INF_F;
        S[ni][1] = is_live(k1, r0, row_lo0) ? (S[ni][1] * scale_log2) : -CUDART_INF_F;
        S[ni][2] = is_live(k0, r1, row_lo1) ? (S[ni][2] * scale_log2) : -CUDART_INF_F;
        S[ni][3] = is_live(k1, r1, row_lo1) ? (S[ni][3] * scale_log2) : -CUDART_INF_F;
        nan0 = nan0 || isnan(S[ni][0]) || isnan(S[ni][1]);
        nan1 = nan1 || isnan(S[ni][2]) || isnan(S[ni][3]);
        tmax0 = fmaxf(tmax0, fmaxf(S[ni][0], S[ni][1]));
        tmax1 = fmaxf(tmax1, fmaxf(S[ni][2], S[ni][3]));
      }
    }
    {
      const float o0a = __shfl_xor_sync(0xffffffffu, tmax0, 1);
      const float o1a = __shfl_xor_sync(0xffffffffu, tmax1, 1);
      nan0 = nan0 || (__shfl_xor_sync(0xffffffffu, (int)nan0, 1) != 0);
      nan1 = nan1 || (__shfl_xor_sync(0xffffffffu, (int)nan1, 1) != 0);
      tmax0 = fmaxf(tmax0, o0a); tmax1 = fmaxf(tmax1, o1a);
      const float o0b = __shfl_xor_sync(0xffffffffu, tmax0, 2);
      const float o1b = __shfl_xor_sync(0xffffffffu, tmax1, 2);
      nan0 = nan0 || (__shfl_xor_sync(0xffffffffu, (int)nan0, 2) != 0);
      nan1 = nan1 || (__shfl_xor_sync(0xffffffffu, (int)nan1, 2) != 0);
      tmax0 = fmaxf(tmax0, o0b); tmax1 = fmaxf(tmax1, o1b);
    }

    const float next0 = nan0 ? CUDART_NAN_F : fmaxf(m0, tmax0);
    const float next1 = nan1 ? CUDART_NAN_F : fmaxf(m1, tmax1);
    const float old_w0 = (m0 == -CUDART_INF_F) ? 0.f : ((tmax0 == -CUDART_INF_F && !nan0) ? 1.f : fast_exp2(m0 - next0));
    const float old_w1 = (m1 == -CUDART_INF_F) ? 0.f : ((tmax1 == -CUDART_INF_F && !nan1) ? 1.f : fast_exp2(m1 - next1));

#pragma unroll
    for (int di = 0; di < 16; ++di) {
      o_acc[di][0] *= old_w0; o_acc[di][1] *= old_w0;
      o_acc[di][2] *= old_w1; o_acc[di][3] *= old_w1;
    }

    float psum0 = 0.f, psum1 = 0.f;
    uint32_t p_lo[4], p_hi[4], p_lo_res[4], p_hi_res[4];
#pragma unroll
    for (int ni = 0; ni < 4; ++ni) {
      const float p00 = (S[ni][0] == -CUDART_INF_F) ? 0.f : fast_exp2(S[ni][0] - next0);
      const float p01 = (S[ni][1] == -CUDART_INF_F) ? 0.f : fast_exp2(S[ni][1] - next0);
      const float p10 = (S[ni][2] == -CUDART_INF_F) ? 0.f : fast_exp2(S[ni][2] - next1);
      const float p11 = (S[ni][3] == -CUDART_INF_F) ? 0.f : fast_exp2(S[ni][3] - next1);
      psum0 += p00 + p01; psum1 += p10 + p11;
      p_lo[ni] = pack_bf2(p00, p01);
      p_hi[ni] = pack_bf2(p10, p11);
      p_lo_res[ni] = pack_bf2(p00 - bf((uint16_t)(p_lo[ni] & 0xffffu)), p01 - bf((uint16_t)(p_lo[ni] >> 16)));
      p_hi_res[ni] = pack_bf2(p10 - bf((uint16_t)(p_hi[ni] & 0xffffu)), p11 - bf((uint16_t)(p_hi[ni] >> 16)));
    }
    psum0 += __shfl_xor_sync(0xffffffffu, psum0, 1); psum0 += __shfl_xor_sync(0xffffffffu, psum0, 2);
    psum1 += __shfl_xor_sync(0xffffffffu, psum1, 1); psum1 += __shfl_xor_sync(0xffffffffu, psum1, 2);
    total0 = __fmaf_rn(total0, old_w0, psum0);
    total1 = __fmaf_rn(total1, old_w1, psum1);
    m0 = next0; m1 = next1;

    const uint32_t pa0[4] = {p_lo[0], p_hi[0], p_lo[1], p_hi[1]};
    const uint32_t pa1[4] = {p_lo[2], p_hi[2], p_lo[3], p_hi[3]};
    const uint32_t par0[4] = {p_lo_res[0], p_hi_res[0], p_lo_res[1], p_hi_res[1]};
    const uint32_t par1[4] = {p_lo_res[2], p_hi_res[2], p_lo_res[3], p_hi_res[3]};

#pragma unroll
    for (int dp = 0; dp < 8; ++dp) {
      const int c16 = 2 * dp + v_c_off;
      uint32_t vb0[4], vb1[4];
      ldmatrix_x4_trans(vb0, &sm_kv[st][1][v_row_in16][c16 ^ (v_row_in16 & 7)]);
      ldmatrix_x4_trans(vb1, &sm_kv[st][1][v_row_in16 + 16][c16 ^ (v_row_in16 & 7)]);
      mma_bf16(o_acc[2 * dp],     pa0,  vb0[0], vb0[1]);
      mma_bf16(o_acc[2 * dp + 1], pa0,  vb0[2], vb0[3]);
      mma_bf16(o_acc[2 * dp],     pa1,  vb1[0], vb1[1]);
      mma_bf16(o_acc[2 * dp + 1], pa1,  vb1[2], vb1[3]);
      mma_bf16(o_acc[2 * dp],     par0, vb0[0], vb0[1]);
      mma_bf16(o_acc[2 * dp + 1], par0, vb0[2], vb0[3]);
      mma_bf16(o_acc[2 * dp],     par1, vb1[0], vb1[1]);
      mma_bf16(o_acc[2 * dp + 1], par1, vb1[2], vb1[3]);
    }
    if (ti + 2u < n_tiles) {
      __syncthreads();
      stage_kv(first + (ti + 2u) * 32u, st);
    }
    st ^= 1;
  }

  const float m0_ln = (m0 == -CUDART_INF_F) ? -CUDART_INF_F : (m0 * LN2);
  const float m1_ln = (m1 == -CUDART_INF_F) ? -CUDART_INF_F : (m1 * LN2);

  // Coalesced 128-byte float4 epilogue via sm_kv (4 warps x 16 rows x 128 floats = 32 KiB).
  __syncthreads();
  float* sm_o = reinterpret_cast<float*>(sm_kv) + (size_t)warp * 16 * HD;
#pragma unroll
  for (int di = 0; di < 16; ++di) {
    *reinterpret_cast<float2*>(sm_o + g_id * HD + 8 * di + 2 * t_id) = make_float2(o_acc[di][0], o_acc[di][1]);
    *reinterpret_cast<float2*>(sm_o + (g_id + 8) * HD + 8 * di + 2 * t_id) = make_float2(o_acc[di][2], o_acc[di][3]);
  }
  __syncwarp();
  if (r0 < a.block) {
    const size_t global_row = (size_t)s * a.block + r0;
    const size_t base_p = ((global_row * KVH + kh) * a.launch_chunks + chunk) * G * PART;
#pragma unroll
    for (int g = 0; g < G; ++g) {
      float* dst = part + base_p + (size_t)g * PART;
      *reinterpret_cast<float4*>(dst + lane * 4) = *reinterpret_cast<const float4*>(sm_o + g * HD + lane * 4);
      const float mg = __shfl_sync(0xffffffffu, m0_ln, g * 4);
      const float tg = __shfl_sync(0xffffffffu, total0, g * 4);
      if (lane == 0) { dst[HD] = mg; dst[HD + 1] = tg; }
    }
  }
  if (r1 < a.block) {
    const size_t global_row = (size_t)s * a.block + r1;
    const size_t base_p = ((global_row * KVH + kh) * a.launch_chunks + chunk) * G * PART;
#pragma unroll
    for (int g = 0; g < G; ++g) {
      float* dst = part + base_p + (size_t)g * PART;
      *reinterpret_cast<float4*>(dst + lane * 4) = *reinterpret_cast<const float4*>(sm_o + (g + 8) * HD + lane * 4);
      const float mg = __shfl_sync(0xffffffffu, m1_ln, g * 4);
      const float tg = __shfl_sync(0xffffffffu, total1, g * 4);
      if (lane == 0) { dst[HD] = mg; dst[HD + 1] = tg; }
    }
  }
}

// Batched multi-stream attention merge. Grid: (QH, block, streams), block: 32.
extern "C" __global__ void __launch_bounds__(32) q4_df2_attend_merge_batched(
    const float* __restrict__ part, const HoldStreamDesc* __restrict__ descs,
    AttendBatchArgs a, uint16_t* __restrict__ out) {
  const int head = blockIdx.x, r = blockIdx.y, s = blockIdx.z, lane = threadIdx.x;
  if (head >= QH || r >= (int)a.block || s >= (int)a.streams) return;
  const uint32_t chunks = descs[s].chunks;
  const uint32_t global_row = (uint32_t)s * a.block + (uint32_t)r;
  const int kh = head / G, g = head % G;
  const float* first = part + (((size_t)global_row * KVH + kh) * a.launch_chunks * G + g) * PART;
  const size_t step = G * PART;
  float maximum = -CUDART_INF_F;
  for (uint32_t c = 0; c < chunks; ++c) {
    const float v = first[c * step + HD];
    maximum = (isnan(v) || isnan(maximum)) ? CUDART_NAN_F : fmaxf(maximum, v);
  }
  V4 acc = {0.f, 0.f, 0.f, 0.f};
  float total = 0.f;
  for (uint32_t c = 0; c < chunks; ++c) {
    const float* p = first + c * step;
    if (p[HD] == -CUDART_INF_F) continue;
    const float w = expf(p[HD] - maximum);
    total = __fmaf_rn(p[HD + 1], w, total);
    const float4 v = *reinterpret_cast<const float4*>(p + lane * 4);
    acc = fma4({v.x, v.y, v.z, v.w}, w, acc);
  }
  const size_t qi = ((size_t)global_row * QH + head) * HD + lane * 4;
  if (total == 0.f) store4(out + qi, {0.f, 0.f, 0.f, 0.f});
  else store4(out + qi, {acc.x / total, acc.y / total, acc.z / total, acc.w / total});
}

// Fused gu input layout: each row has [gate (inter) | up (inter)].
extern "C" __global__ void __launch_bounds__(256) q4_df2_silu_mul_gu(
    const uint16_t* __restrict__ gu, uint16_t* __restrict__ out, uint32_t rows, uint32_t inter) {
  const uint32_t r = blockIdx.y;
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (r >= rows || c >= inter) return;
  const uint16_t* row_gu = gu + (size_t)r * (2 * inter);
  const float g = bf(row_gu[c]), e = expf(-fabsf(g)), y = 1.f / (1.f + e);
  const float s = g < 0.f ? e * y : y;
  out[(size_t)r * inter + c] = rb(bf(rb(g * s)) * bf(row_gu[inter + c]));
}

// Legacy single-block-per-row top-16 (retained for compatibility).
extern "C" __global__ void __launch_bounds__(256) q4_df2_topk16(
    const uint16_t* __restrict__ logits, TopkArgs a, float* __restrict__ vals, uint32_t* __restrict__ ids) {
  __shared__ float hv[256];
  __shared__ int hi[256], ht[256], nonfinite;
  const int row = blockIdx.x, t = threadIdx.x;
  if (row >= a.rows) return;
  const uint16_t* x = logits + (size_t)row * a.stride;
  if (t == 0) nonfinite = 0;
  __syncthreads();
  float v[TOPK];
  int id[TOPK];
#pragma unroll
  for (int k = 0; k < TOPK; ++k) { v[k] = -CUDART_INF_F; id[k] = 0x7fffffff; }
  for (uint32_t tok = t; tok < a.vocab; tok += 256) {
    const uint16_t raw = x[tok];
    if ((raw & 0x7f80u) == 0x7f80u) { nonfinite = 1; continue; }
    const float score = bf(raw);
    if (!beats(score, tok, v[TOPK - 1], id[TOPK - 1])) continue;
    int k = TOPK - 1;
    while (k > 0 && beats(score, tok, v[k - 1], id[k - 1])) { v[k] = v[k - 1]; id[k] = id[k - 1]; --k; }
    v[k] = score; id[k] = tok;
  }
  __syncthreads();
  if (nonfinite) {
    if (t < a.k) { vals[(size_t)row * a.k + t] = -CUDART_INF_F; ids[(size_t)row * a.k + t] = 0xffffffffu; }
    return;
  }
  int ptr = 0;
  for (int pick = 0; pick < TOPK; ++pick) {
    hv[t] = ptr < TOPK ? v[ptr] : -CUDART_INF_F;
    hi[t] = ptr < TOPK ? id[ptr] : 0x7fffffff;
    ht[t] = t;
    __syncthreads();
#pragma unroll
    for (int o = 128; o > 0; o >>= 1) {
      if (t < o && beats(hv[t + o], hi[t + o], hv[t], hi[t])) { hv[t] = hv[t + o]; hi[t] = hi[t + o]; ht[t] = ht[t + o]; }
      __syncthreads();
    }
    if (t == 0 && pick < a.k) {
      vals[(size_t)row * a.k + pick] = hv[0];
      ids[(size_t)row * a.k + pick] = (uint32_t)hi[0];
    }
    const int won = ht[0];
    __syncthreads();
    if (t == won) ++ptr;
  }
}

// Fast 2-stage split-vocab vectorized top-16 (Stage 1):
// 2-Pass Exact T16 Threshold Filter (100% HBM bandwidth bound, ~28 regs, 0 spills, 100% occupancy!):
//   Pass 1: each of 256 threads tracks ONLY its single max_ord (+ nonfinite flag) via uint4 8xBF16 loads.
//   T16:    16th-largest of the 256 thread maxima (mathematically guaranteed <= true 16th-largest in block!).
//   Pass 2: ONLY threads with max_ord >= T16 (~16-24 of 256!) re-scan from L1/L2 to collect candidates >= T16.
//   Overflow fallback (>256 candidates, e.g. all-equal logits): exact 16-pass block-max with ceiling.
// Grid: (splits, rows, 1), block: 256.
extern "C" __global__ void __launch_bounds__(256) q4_df2_topk16_part(
    const uint16_t* __restrict__ logits, TopkSplitArgs a, float* __restrict__ part_vals, uint32_t* __restrict__ part_ids) {
  __shared__ uint32_t wmax[8];
  __shared__ uint32_t widx[8];
  __shared__ uint64_t cand[256];
  __shared__ uint64_t wkey[8];
  __shared__ uint32_t win_idx;
  __shared__ uint64_t win_key;
  __shared__ uint32_t cand_cnt;
  __shared__ uint32_t t16_ord;

  const uint32_t split = blockIdx.x, row = blockIdx.y, t = threadIdx.x;
  if (split >= a.splits || row >= a.rows) return;
  const uint16_t* x = logits + (size_t)row * a.stride;
  const int warp = (int)(t >> 5), lane = (int)(t & 31);

  const uint32_t total_v8 = a.vocab >> 3;
  const uint32_t v8_per = (total_v8 + a.splits - 1) / a.splits;
  const uint32_t v8_lo = split * v8_per;
  const uint32_t v8_hi = min(total_v8, v8_lo + v8_per);
  const bool aligned = ((((uintptr_t)x) & 15u) == 0u && (a.stride & 7u) == 0u);
  const uint32_t tok_per = (a.vocab + a.splits - 1) / a.splits;
  const uint32_t tok_lo = split * tok_per;
  const uint32_t tok_hi = min(a.vocab, tok_lo + tok_per);

  // Pass 1: Pure HBM-bandwidth scan tracking ONLY each thread's single max_ord + non-finite flag.
  uint32_t max_ord = 0u;
  int nf = 0;
  auto scan_elem = [&](uint16_t raw) {
    if ((raw & 0x7f80u) == 0x7f80u) { nf = 1; return; }
    const uint32_t ord = bf16_ord(raw);
    if (ord > max_ord) max_ord = ord;
  };
  if (aligned) {
    const uint4* xv = reinterpret_cast<const uint4*>(x);
    for (uint32_t v8 = v8_lo + t; v8 < v8_hi; v8 += 256) {
      const uint4 pack = xv[v8];
      scan_elem((uint16_t)(pack.x & 0xffffu));
      scan_elem((uint16_t)(pack.x >> 16));
      scan_elem((uint16_t)(pack.y & 0xffffu));
      scan_elem((uint16_t)(pack.y >> 16));
      scan_elem((uint16_t)(pack.z & 0xffffu));
      scan_elem((uint16_t)(pack.z >> 16));
      scan_elem((uint16_t)(pack.w & 0xffffu));
      scan_elem((uint16_t)(pack.w >> 16));
    }
    if (split + 1 == a.splits) {
      const uint32_t tail_lo = total_v8 << 3;
      for (uint32_t tok = tail_lo + t; tok < a.vocab; tok += 256) scan_elem(x[tok]);
    }
  } else {
    for (uint32_t tok = tok_lo + t; tok < tok_hi; tok += 256) scan_elem(x[tok]);
  }

  const size_t out_base = ((size_t)row * a.splits + split) * a.k;
  if (__syncthreads_or(nf)) {
    if (t < a.k) { part_vals[out_base + t] = -CUDART_INF_F; part_ids[out_base + t] = 0xffffffffu; }
    return;
  }

  if (t == 0) { cand_cnt = 0u; t16_ord = 0u; }
  uint32_t my_m = max_ord;
  for (int pick = 0; pick < TOPK; ++pick) {
    uint32_t bm = my_m;
    uint32_t bi = t;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const uint32_t om = __shfl_xor_sync(0xffffffffu, bm, o);
      const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (om > bm || (om == bm && oi < bi)) { bm = om; bi = oi; }
    }
    if (lane == 0) { wmax[warp] = bm; widx[warp] = bi; }
    __syncthreads();
    if (t < 32) {
      uint32_t tm = (t < 8) ? wmax[t] : 0u;
      uint32_t ti = (t < 8) ? widx[t] : 0xffffffffu;
#pragma unroll
      for (int o = 4; o > 0; o >>= 1) {
        const uint32_t om = __shfl_xor_sync(0xffffffffu, tm, o);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, ti, o);
        if (om > tm || (om == tm && oi < ti)) { tm = om; ti = oi; }
      }
      if (t == 0) {
        win_idx = ti;
        if (pick == TOPK - 1) t16_ord = tm;
      }
    }
    __syncthreads();
    if (t == win_idx) my_m = 0u;
    __syncthreads();
  }

  const uint32_t thr = t16_ord;
  auto collect_elem = [&](uint16_t raw, uint32_t tok) {
    const uint32_t ord = bf16_ord(raw);
    if (ord >= thr) {
      const uint32_t pos = atomicAdd(&cand_cnt, 1u);
      if (pos < 256u) cand[pos] = pack_key(ord, tok);
    }
  };
  // Pass 2: ONLY the ~16-24 threads with max_ord >= thr re-scan from L1/L2 cache!
  if (max_ord >= thr) {
    if (aligned) {
      const uint4* xv = reinterpret_cast<const uint4*>(x);
      for (uint32_t v8 = v8_lo + t; v8 < v8_hi; v8 += 256) {
        const uint4 pack = xv[v8];
        const uint32_t base_tok = v8 << 3;
        collect_elem((uint16_t)(pack.x & 0xffffu), base_tok + 0u);
        collect_elem((uint16_t)(pack.x >> 16),     base_tok + 1u);
        collect_elem((uint16_t)(pack.y & 0xffffu), base_tok + 2u);
        collect_elem((uint16_t)(pack.y >> 16),     base_tok + 3u);
        collect_elem((uint16_t)(pack.z & 0xffffu), base_tok + 4u);
        collect_elem((uint16_t)(pack.z >> 16),     base_tok + 5u);
        collect_elem((uint16_t)(pack.w & 0xffffu), base_tok + 6u);
        collect_elem((uint16_t)(pack.w >> 16),     base_tok + 7u);
      }
      if (split + 1 == a.splits) {
        const uint32_t tail_lo = total_v8 << 3;
        for (uint32_t tok = tail_lo + t; tok < a.vocab; tok += 256) collect_elem(x[tok], tok);
      }
    } else {
      for (uint32_t tok = tok_lo + t; tok < tok_hi; tok += 256) collect_elem(x[tok], tok);
    }
  }
  __syncthreads();

  const uint32_t ncand = cand_cnt;
  if (ncand <= 256u) {
    uint64_t my_k = (t < ncand) ? cand[t] : 0ull;
    for (uint32_t pick = 0; pick < a.k; ++pick) {
      uint64_t bk = my_k;
      uint32_t bi = t;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const uint64_t ok = __shfl_xor_sync(0xffffffffu, bk, o);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ok > bk) { bk = ok; bi = oi; }
      }
      if (lane == 0) { wkey[warp] = bk; widx[warp] = bi; }
      __syncthreads();
      if (t < 32) {
        uint64_t tk = (t < 8) ? wkey[t] : 0ull;
        uint32_t ti = (t < 8) ? widx[t] : 0xffffffffu;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
          const uint64_t ok = __shfl_xor_sync(0xffffffffu, tk, o);
          const uint32_t oi = __shfl_xor_sync(0xffffffffu, ti, o);
          if (ok > tk) { tk = ok; ti = oi; }
        }
        if (t == 0) {
          win_idx = ti;
          part_vals[out_base + pick] = ord_to_f32((uint32_t)(tk >> 32));
          part_ids[out_base + pick] = (tk == 0ull) ? 0x7fffffffu : (0xffffffffu - (uint32_t)tk);
        }
      }
      __syncthreads();
      if (t == win_idx) my_k = 0ull;
      __syncthreads();
    }
    return;
  }

  // Exact overflow fallback when >256 elements tie at or above thr.
  uint64_t ceiling = ~0ull;
  for (uint32_t pick = 0; pick < a.k; ++pick) {
    uint64_t best = 0ull;
    auto check_fb = [&](uint16_t raw, uint32_t tok) {
      const uint32_t ord = bf16_ord(raw);
      if (ord < thr) return;
      const uint64_t k = pack_key(ord, tok);
      if (k < ceiling && k > best) best = k;
    };
    if (max_ord >= thr) {
      if (aligned) {
        const uint4* xv = reinterpret_cast<const uint4*>(x);
        for (uint32_t v8 = v8_lo + t; v8 < v8_hi; v8 += 256) {
          const uint4 pack = xv[v8];
          const uint32_t base_tok = v8 << 3;
          check_fb((uint16_t)(pack.x & 0xffffu), base_tok + 0u);
          check_fb((uint16_t)(pack.x >> 16),     base_tok + 1u);
          check_fb((uint16_t)(pack.y & 0xffffu), base_tok + 2u);
          check_fb((uint16_t)(pack.y >> 16),     base_tok + 3u);
          check_fb((uint16_t)(pack.z & 0xffffu), base_tok + 4u);
          check_fb((uint16_t)(pack.z >> 16),     base_tok + 5u);
          check_fb((uint16_t)(pack.w & 0xffffu), base_tok + 6u);
          check_fb((uint16_t)(pack.w >> 16),     base_tok + 7u);
        }
        if (split + 1 == a.splits) {
          const uint32_t tail_lo = total_v8 << 3;
          for (uint32_t tok = tail_lo + t; tok < a.vocab; tok += 256) check_fb(x[tok], tok);
        }
      } else {
        for (uint32_t tok = tok_lo + t; tok < tok_hi; tok += 256) check_fb(x[tok], tok);
      }
    }
    uint64_t bk = best;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const uint64_t ok = __shfl_xor_sync(0xffffffffu, bk, o);
      if (ok > bk) bk = ok;
    }
    if (lane == 0) wkey[warp] = bk;
    __syncthreads();
    if (t < 32) {
      uint64_t tk = (t < 8) ? wkey[t] : 0ull;
#pragma unroll
      for (int o = 4; o > 0; o >>= 1) {
        const uint64_t ok = __shfl_xor_sync(0xffffffffu, tk, o);
        if (ok > tk) tk = ok;
      }
      if (t == 0) {
        win_key = tk;
        part_vals[out_base + pick] = ord_to_f32((uint32_t)(tk >> 32));
        part_ids[out_base + pick] = (tk == 0ull) ? 0x7fffffffu : (0xffffffffu - (uint32_t)tk);
      }
    }
    __syncthreads();
    ceiling = win_key;
    __syncthreads();
    if (ceiling == 0ull) {
      for (uint32_t rem = pick + 1; rem < a.k; ++rem) {
        if (t == 0) { part_vals[out_base + rem] = -CUDART_INF_F; part_ids[out_base + rem] = 0x7fffffffu; }
      }
      break;
    }
  }
}

// Fast 2-stage split-vocab vectorized top-16 (Stage 2):
// Grid: (rows, 1, 1), block: 32. Merges up to 32 partial top-16 lists per row via full-warp shuffles.
extern "C" __global__ void __launch_bounds__(32) q4_df2_topk16_merge(
    const float* __restrict__ part_vals, const uint32_t* __restrict__ part_ids,
    TopkSplitArgs a, float* __restrict__ vals, uint32_t* __restrict__ ids) {
  const uint32_t row = blockIdx.x, lane = threadIdx.x;
  if (row >= a.rows) return;
  const bool my_nf = (lane < a.splits) && (part_ids[((size_t)row * a.splits + lane) * a.k] == 0xffffffffu);
  if (__any_sync(0xffffffffu, my_nf)) {
    if (lane < a.k) {
      vals[(size_t)row * a.k + lane] = -CUDART_INF_F;
      ids[(size_t)row * a.k + lane] = 0xffffffffu;
    }
    return;
  }
  int ptr = 0;
  for (uint32_t pick = 0; pick < a.k; ++pick) {
    const bool valid = (lane < a.splits) && (ptr < (int)a.k);
    const size_t p_idx = ((size_t)row * a.splits + lane) * a.k + ptr;
    float bv = valid ? part_vals[p_idx] : -CUDART_INF_F;
    int bi = valid ? (int)part_ids[p_idx] : 0x7fffffff;
    int bl = (int)lane;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const float ov = __shfl_xor_sync(0xffffffffu, bv, o);
      const int oi = __shfl_xor_sync(0xffffffffu, bi, o);
      const int ol = __shfl_xor_sync(0xffffffffu, bl, o);
      if (beats(ov, oi, bv, bi)) { bv = ov; bi = oi; bl = ol; }
    }
    if (lane == 0) {
      vals[(size_t)row * a.k + pick] = bv;
      ids[(size_t)row * a.k + pick] = (uint32_t)bi;
    }
    if ((int)lane == bl) ++ptr;
  }
}

extern "C" __global__ void __launch_bounds__(256) q4_df2_walk(
    const float* __restrict__ uv, const uint32_t* __restrict__ ui, const uint16_t* __restrict__ h,
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ B, WalkArgs a, uint32_t* __restrict__ seq) {
  __shared__ float part[8][TOPK];
  __shared__ uint32_t prev;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  if (t == 0) prev = seq[0];
  __syncthreads();
  for (uint32_t e = 0; e < a.slots; ++e) {
    if (prev >= a.vocab) {
      if (t == 0) seq[1 + e] = 0xffffffffu;
      continue;
    }
    const float ah = bf(rb(bf(A[(size_t)prev * a.rank + t]) * bf(h[(size_t)e * a.rank + t])));
    for (uint32_t c = 0; c < a.top; ++c) {
      const uint32_t cand = ui[e * a.top + c];
      const float bv = cand < a.vocab ? bf(B[(size_t)cand * a.rank + t]) : 0.f;
      const float s = warp_sum(ah * bv);
      if (lane == 0) part[warp][c] = s;
    }
    __syncthreads();
    if (t == 0) {
      float best = -CUDART_INF_F;
      uint32_t best_id = 0xffffffffu;
      for (uint32_t c = 0; c < a.top; ++c) {
        const uint32_t cand = ui[e * a.top + c];
        if (cand >= a.vocab) continue;
        float s = uv[e * a.top + c];
        for (uint32_t k = 0; k < a.rank / 32; ++k) s += part[k][c];
        if (a.softcap > 0.f) s = a.softcap * tanhf(s / a.softcap);
        if (isfinite(s) && s > best) { best = s; best_id = cand; }
      }
      prev = best_id;
      seq[1 + e] = prev;
    }
    __syncthreads();
  }
}

// Batched multi-stream candidate selector bilinear path walk with 16-way softmax confidence emission.
// Grid: (streams, 1, 1), block: 256. Reads anchor_tok from HoldStreamDesc, writes seq_out[s, e] and
// optional probs_out[s, e] = softmax_16(scores)[chosen] (exact 16-way probability of the chosen draft token).
extern "C" __global__ void __launch_bounds__(256) q4_df2_walk_batched(
    const float* __restrict__ uv, const uint32_t* __restrict__ ui, const uint16_t* __restrict__ h,
    const uint16_t* __restrict__ A, const uint16_t* __restrict__ B,
    const HoldStreamDesc* __restrict__ descs, WalkArgs a, uint32_t streams,
    uint32_t* __restrict__ seq_out, float* __restrict__ probs_out) {
  __shared__ float part[8][TOPK];
  __shared__ uint32_t prev;
  const uint32_t s = blockIdx.x;
  if (s >= streams) return;
  const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
  if (t == 0) prev = descs[s].anchor_tok;
  __syncthreads();
  const float* uv_s = uv + (size_t)s * a.slots * a.top;
  const uint32_t* ui_s = ui + (size_t)s * a.slots * a.top;
  const uint16_t* h_s = h + (size_t)s * a.slots * a.rank;
  uint32_t* out_s = seq_out + (size_t)s * a.slots;
  float* prob_s = (probs_out != nullptr) ? (probs_out + (size_t)s * a.slots) : nullptr;
  for (uint32_t e = 0; e < a.slots; ++e) {
    if (prev >= a.vocab) {
      if (t == 0) {
        out_s[e] = 0xffffffffu;
        if (prob_s != nullptr) prob_s[e] = 0.f;
      }
      continue;
    }
    const float ah = bf(rb(bf(A[(size_t)prev * a.rank + t]) * bf(h_s[(size_t)e * a.rank + t])));
    for (uint32_t c = 0; c < a.top; ++c) {
      const uint32_t cand = ui_s[e * a.top + c];
      const float bv = cand < a.vocab ? bf(B[(size_t)cand * a.rank + t]) : 0.f;
      const float ws = warp_sum(ah * bv);
      if (lane == 0) part[warp][c] = ws;
    }
    __syncthreads();
    if (t == 0) {
      float scores[TOPK];
      float best = -CUDART_INF_F;
      uint32_t best_id = 0xffffffffu;
      for (uint32_t c = 0; c < a.top; ++c) {
        const uint32_t cand = ui_s[e * a.top + c];
        if (cand >= a.vocab) {
          scores[c] = -CUDART_INF_F;
          continue;
        }
        float score = uv_s[e * a.top + c];
        for (uint32_t k = 0; k < a.rank / 32; ++k) score += part[k][c];
        if (a.softcap > 0.f) score = a.softcap * tanhf(score / a.softcap);
        scores[c] = isfinite(score) ? score : -CUDART_INF_F;
        if (isfinite(score) && score > best) { best = score; best_id = cand; }
      }
      float p_hat = 0.f;
      if (best_id < a.vocab && isfinite(best)) {
        float denom = 0.f;
        for (uint32_t c = 0; c < a.top; ++c) {
          if (isfinite(scores[c])) denom += expf(scores[c] - best);
        }
        p_hat = (denom > 0.f && isfinite(denom)) ? (1.f / denom) : 0.f;
      }
      prev = best_id;
      out_s[e] = prev;
      if (prob_s != nullptr) prob_s[e] = p_hat;
    }
    __syncthreads();
  }
}

// =========================================================================
// Fused plain8 drafter lm_head -> exact top-16 (eliminates 111 MB logit HBM round-trip & ~45 MB VRAM)
// Step 1: Strided warmup GEMM on 128 blocks (16,384 tokens -> <=3.67 MB L2-resident buffer)
// Step 2: Seed exact top-16 + 64-bit threshold `d_thr64[row]` from warmup slice
// Step 3: Register-direct pruned plain8 GEMM on remaining blocks (ZERO logit HBM writes, ~250 cands/row!)
// Step 4: Final L2-resident candidate reduce -> exact bit-identical `uv`, `ui`
// =========================================================================
extern "C" __global__ void __launch_bounds__(128, 3) q4_df2_lmhead_warm_m8(
    const uint4* __restrict__ w, const int8_t* __restrict__ xq, const float* __restrict__ xamax,
    const int32_t* __restrict__ xsum, const uint16_t* __restrict__ srow, FusedHeadArgs a,
    uint16_t* __restrict__ warm_logits, uint32_t warm_blocks) {
  lmh_warm_small_body<1>(w, xq, xamax, xsum, srow, a, warm_logits, warm_blocks);
}
extern "C" __global__ void __launch_bounds__(128, 3) q4_df2_lmhead_warm_m16(
    const uint4* __restrict__ w, const int8_t* __restrict__ xq, const float* __restrict__ xamax,
    const int32_t* __restrict__ xsum, const uint16_t* __restrict__ srow, FusedHeadArgs a,
    uint16_t* __restrict__ warm_logits, uint32_t warm_blocks) {
  lmh_warm_small_body<2>(w, xq, xamax, xsum, srow, a, warm_logits, warm_blocks);
}
extern "C" __global__ void __launch_bounds__(128, 3) q4_df2_lmhead_warm_m32(
    const uint4* __restrict__ w, const int8_t* __restrict__ xq, const float* __restrict__ xamax,
    const int32_t* __restrict__ xsum, const uint16_t* __restrict__ srow, FusedHeadArgs a,
    uint16_t* __restrict__ warm_logits, uint32_t warm_blocks) {
  lmh_warm_small_body<4>(w, xq, xamax, xsum, srow, a, warm_logits, warm_blocks);
}

extern "C" __global__ void __launch_bounds__(256, 2) q4_df2_lmhead_warm_m112(
    const uint4* __restrict__ w, const int8_t* __restrict__ xq, const float* __restrict__ xamax,
    const int32_t* __restrict__ xsum, const uint16_t* __restrict__ srow, FusedHeadArgs a,
    uint16_t* __restrict__ warm_logits, uint32_t warm_blocks) {
  constexpr int A_BYTES = 8192, B_BYTES = 128 * 64, STAGE = A_BYTES + B_BYTES;
  __shared__ __align__(16) uint8_t smem[3 * STAGE];  // 49,152 B
  const uint32_t lblk = blockIdx.x;
  if (lblk >= warm_blocks) return;
  const uint32_t nblocks = (a.vocab + 127u) / 128u;
  const int blk = (int)lmh_warm_blk(lblk, nblocks, warm_blocks);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g_id = lane >> 2, t_id = lane & 3;
  const int wr = warp & 1, wc = warp >> 1, rows = (int)a.rows;
  const bool wact = 32 * wc < rows;
  auto sA = [&](int st) { return reinterpret_cast<uint4*>(smem + st * STAGE); };
  auto sB = [&](int st) { return smem + st * STAGE + A_BYTES; };
  const uint4* atab = w + (size_t)blk * a.kt * 512;
  const int r0 = tid >> 2, c16 = tid & 3;
  const uint8_t* xq_u8 = reinterpret_cast<const uint8_t*>(xq) + 16 * c16;
  const bool rv0 = (r0 < rows), rv1 = (r0 + 64 < rows);
  const uint8_t* gsrc0 = xq_u8 + (size_t)(rv0 ? r0 : 0) * a.ldx;
  const uint8_t* gsrc1 = xq_u8 + (size_t)(rv1 ? r0 + 64 : 0) * a.ldx;
  auto stage = [&](int h, int st) {
    const uint4* ap = atab + (size_t)h * 512 + tid;
    uint4* dp = sA(st) + tid;
    cp_async16(dp, ap, 16); cp_async16(dp + 256, ap + 256, 16);
    uint8_t* bp = sB(st) + r0 * 64 + 16 * c16;
    cp_async16(bp, gsrc0 + 64 * h, rv0 ? 16 : 0);
    cp_async16(bp + 64 * 64, gsrc1 + 64 * h, rv1 ? 16 : 0);
  };
  int acc[4][4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) for (int n = 0; n < 4; ++n) for (int r = 0; r < 4; ++r) acc[i][n][r] = 0;
#pragma unroll
  for (int i = 0; i < 2; ++i) { if (i < (int)a.kt) stage(i, i); cp_async_commit(); }
  int st = 0;
  for (int h = 0; h < (int)a.kt; ++h) {
    cp_async_wait1();
    __syncthreads();
    const int nf = h + 2, nxt = (st == 0) ? 2 : (st - 1);
    if (nf < (int)a.kt) stage(nf, nxt);
    cp_async_commit();
    if (wact) {
      const uint4* a4 = sA(st) + (8 * wr) * 32 + lane;
      const uint8_t* sb_c = sB(st) + (32 * wc + g_id) * 64 + 16 * t_id;
      uint4 bb[4], u0[4], u1[4];
#pragma unroll
      for (int n = 0; n < 4; ++n) bb[n] = *reinterpret_cast<const uint4*>(sb_c + 8 * n * 64);
#pragma unroll
      for (int i = 0; i < 4; ++i) { u0[i] = a4[(2 * i) * 32]; u1[i] = a4[(2 * i + 1) * 32]; }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t a0[4] = {u0[i].x, u1[i].x, u0[i].y, u1[i].y};
#pragma unroll
        for (int n = 0; n < 4; ++n) mma_u8(acc[i][n], a0, bb[n].x, bb[n].y);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t a1[4] = {u0[i].z, u1[i].z, u0[i].w, u1[i].w};
#pragma unroll
        for (int n = 0; n < 4; ++n) mma_u8(acc[i][n], a1, bb[n].z, bb[n].w);
      }
    }
    st = (st == 2) ? 0 : (st + 1);
  }
  cp_async_wait0();
  __syncthreads();
  float2* sTok = reinterpret_cast<float2*>(smem + 32768);
  if (tid < 128) {
    sTok[tid] = (tid < rows) ? make_float2(__fmul_rn(a.c, __int2float_rn(xsum[tid])), __fmul_rn(xamax[tid], a.g))
                             : make_float2(0.f, 0.f);
  }
  __syncthreads();
  const int r_base = blk * 128 + 16 * g_id + 8 * wr;
  const uint2 sv0 = (r_base < (int)a.vocab) ? *reinterpret_cast<const uint2*>(srow + r_base) : make_uint2(0u, 0u);
  const uint2 sv1 = (r_base + 4 < (int)a.vocab) ? *reinterpret_cast<const uint2*>(srow + r_base + 4) : make_uint2(0u, 0u);
  const float sc[8] = {
      fq_h2f_bits(uint16_t(sv0.x)), fq_h2f_bits(uint16_t(sv0.x >> 16)),
      fq_h2f_bits(uint16_t(sv0.y)), fq_h2f_bits(uint16_t(sv0.y >> 16)),
      fq_h2f_bits(uint16_t(sv1.x)), fq_h2f_bits(uint16_t(sv1.x >> 16)),
      fq_h2f_bits(uint16_t(sv1.y)), fq_h2f_bits(uint16_t(sv1.y >> 16)),
  };
  uint32_t* sBF = reinterpret_cast<uint32_t*>(smem);
  const int ucol_b = 8 * g_id + 4 * wr;
  const int ucol[4] = {fq_bf_ucol(ucol_b), fq_bf_ucol(ucol_b + 1), fq_bf_ucol(ucol_b + 2), fq_bf_ucol(ucol_b + 3)};
  if (wact) {
#pragma unroll
    for (int n = 0; n < 4; ++n) {
      const int lt = 32 * wc + 8 * n + 2 * t_id;
      if (lt < rows) {
        const float2 tk0 = sTok[lt];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const float z0 = __fmul_rn(__fsub_rn(__int2float_rn(acc[i][n][0]), tk0.x), __fmul_rn(tk0.y, sc[2 * i]));
          const float z1 = __fmul_rn(__fsub_rn(__int2float_rn(acc[i][n][2]), tk0.x), __fmul_rn(tk0.y, sc[2 * i + 1]));
          sBF[lt * 64 + ucol[i]] = (uint32_t)fq_f2bf_bits(z0) | ((uint32_t)fq_f2bf_bits(z1) << 16);
        }
        if (lt + 1 < rows) {
          const float2 tk1 = sTok[lt + 1];
#pragma unroll
          for (int i = 0; i < 4; ++i) {
            const float z0 = __fmul_rn(__fsub_rn(__int2float_rn(acc[i][n][1]), tk1.x), __fmul_rn(tk1.y, sc[2 * i]));
            const float z1 = __fmul_rn(__fsub_rn(__int2float_rn(acc[i][n][3]), tk1.x), __fmul_rn(tk1.y, sc[2 * i + 1]));
            sBF[(lt + 1) * 64 + ucol[i]] = (uint32_t)fq_f2bf_bits(z0) | ((uint32_t)fq_f2bf_bits(z1) << 16);
          }
        }
      }
    }
  }
  __syncthreads();
  const int lt0 = tid >> 4, c4 = tid & 15, sc4 = c4 ^ (c4 >> 3);
  const int out_col = (int)lblk * 128 + 8 * c4;
  const uint32_t ldo = warm_blocks * 128u;
  for (int it = 0; it < 8; ++it) {
    const int tok = lt0 + 16 * it;
    if (tok >= rows) break;
    *reinterpret_cast<uint4*>(warm_logits + (size_t)tok * ldo + out_col) = reinterpret_cast<const uint4*>(sBF + tok * 64)[sc4];
  }
}

extern "C" __global__ void __launch_bounds__(256) q4_df2_lmhead_seed_thr(
    const uint16_t* __restrict__ warm_logits, uint32_t rows, uint32_t warm_blocks, uint32_t vocab, uint32_t cand_cap,
    uint64_t* __restrict__ d_thr64, uint32_t* __restrict__ d_cnt, uint32_t* __restrict__ d_nf,
    uint64_t* __restrict__ d_cand) {
  __shared__ uint32_t wmax[8], widx[8], win_idx, cand_cnt, t16_ord;
  __shared__ uint64_t cand[256], wkey[8], win_key;
  const uint32_t row = blockIdx.x, t = threadIdx.x;
  if (row >= rows) return;
  const int warp = (int)(t >> 5), lane = (int)(t & 31);
  const uint32_t nblocks = (vocab + 127u) / 128u;
  const uint32_t warm_vocab = warm_blocks * 128u;
  const uint4* xv = reinterpret_cast<const uint4*>(warm_logits + (size_t)row * warm_vocab);
  const uint32_t total_v8 = warm_vocab >> 3;
  uint32_t max_ord = 0u;
  int nf = 0;
  auto real_tok = [&](uint32_t ltok) -> uint32_t {
    return lmh_warm_blk(ltok >> 7, nblocks, warm_blocks) * 128u + (ltok & 127u);
  };
  auto scan = [&](uint16_t raw, uint32_t ltok) {
    if (real_tok(ltok) >= vocab) return;
    if ((raw & 0x7f80u) == 0x7f80u) { nf = 1; return; }
    const uint32_t o = bf16_ord(raw);
    if (o > max_ord) max_ord = o;
  };
  for (uint32_t v8 = t; v8 < total_v8; v8 += 256) {
    const uint4 p = xv[v8];
    const uint32_t bt = v8 << 3;
    scan(p.x & 0xffffu, bt + 0u); scan(p.x >> 16, bt + 1u);
    scan(p.y & 0xffffu, bt + 2u); scan(p.y >> 16, bt + 3u);
    scan(p.z & 0xffffu, bt + 4u); scan(p.z >> 16, bt + 5u);
    scan(p.w & 0xffffu, bt + 6u); scan(p.w >> 16, bt + 7u);
  }
  if (__syncthreads_or(nf)) {
    if (t == 0) { d_nf[row] = 1u; d_thr64[row] = ~0ull; d_cnt[row] = 0u; }
    return;
  }
  if (t == 0) { cand_cnt = 0u; t16_ord = 0u; d_nf[row] = 0u; }
  uint32_t my_m = max_ord;
  for (int pick = 0; pick < TOPK; ++pick) {
    uint32_t bm = my_m, bi = t;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const uint32_t om = __shfl_xor_sync(0xffffffffu, bm, o);
      const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
      if (om > bm || (om == bm && oi < bi)) { bm = om; bi = oi; }
    }
    if (lane == 0) { wmax[warp] = bm; widx[warp] = bi; }
    __syncthreads();
    if (t < 32) {
      uint32_t tm = (t < 8) ? wmax[t] : 0u;
      uint32_t ti = (t < 8) ? widx[t] : 0xffffffffu;
#pragma unroll
      for (int o = 4; o > 0; o >>= 1) {
        const uint32_t om = __shfl_xor_sync(0xffffffffu, tm, o);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, ti, o);
        if (om > tm || (om == tm && oi < ti)) { tm = om; ti = oi; }
      }
      if (t == 0) { win_idx = ti; if (pick == TOPK - 1) t16_ord = tm; }
    }
    __syncthreads();
    if (t == win_idx) my_m = 0u;
    __syncthreads();
  }
  const uint32_t thr = t16_ord;
  auto collect = [&](uint16_t raw, uint32_t ltok) {
    const uint32_t rt = real_tok(ltok);
    if (rt >= vocab) return;
    const uint32_t o = bf16_ord(raw);
    if (o >= thr) {
      const uint32_t pos = atomicAdd(&cand_cnt, 1u);
      if (pos < 256u) cand[pos] = pack_key(o, rt);
    }
  };
  if (max_ord >= thr) {
    for (uint32_t v8 = t; v8 < total_v8; v8 += 256) {
      const uint4 p = xv[v8];
      const uint32_t bt = v8 << 3;
      collect(p.x & 0xffffu, bt + 0u); collect(p.x >> 16, bt + 1u);
      collect(p.y & 0xffffu, bt + 2u); collect(p.y >> 16, bt + 3u);
      collect(p.z & 0xffffu, bt + 4u); collect(p.z >> 16, bt + 5u);
      collect(p.w & 0xffffu, bt + 6u); collect(p.w >> 16, bt + 7u);
    }
  }
  __syncthreads();
  uint64_t* dst = d_cand + (size_t)row * cand_cap;
  const uint32_t ncand = cand_cnt;
  if (ncand <= 256u) {
    uint64_t my_k = (t < ncand) ? cand[t] : 0ull;
    for (int pick = 0; pick < TOPK; ++pick) {
      uint64_t bk = my_k;
      uint32_t bi = t;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) {
        const uint64_t ok = __shfl_xor_sync(0xffffffffu, bk, o);
        const uint32_t oi = __shfl_xor_sync(0xffffffffu, bi, o);
        if (ok > bk) { bk = ok; bi = oi; }
      }
      if (lane == 0) { wkey[warp] = bk; widx[warp] = bi; }
      __syncthreads();
      if (t < 32) {
        uint64_t tk = (t < 8) ? wkey[t] : 0ull;
        uint32_t ti = (t < 8) ? widx[t] : 0xffffffffu;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) {
          const uint64_t ok = __shfl_xor_sync(0xffffffffu, tk, o);
          const uint32_t oi = __shfl_xor_sync(0xffffffffu, ti, o);
          if (ok > tk) { tk = ok; ti = oi; }
        }
        if (t == 0) {
          win_idx = ti;
          dst[pick] = tk;
          if (pick == TOPK - 1) { d_thr64[row] = tk; d_cnt[row] = TOPK; }
        }
      }
      __syncthreads();
      if (t == win_idx) my_k = 0ull;
      __syncthreads();
    }
    return;
  }
  uint64_t ceiling = ~0ull;
  for (int pick = 0; pick < TOPK; ++pick) {
    uint64_t best = 0ull;
    auto chk = [&](uint16_t raw, uint32_t ltok) {
      const uint32_t rt = real_tok(ltok);
      if (rt >= vocab) return;
      const uint32_t o = bf16_ord(raw);
      if (o < thr) return;
      const uint64_t k = pack_key(o, rt);
      if (k < ceiling && k > best) best = k;
    };
    if (max_ord >= thr) {
      for (uint32_t v8 = t; v8 < total_v8; v8 += 256) {
        const uint4 p = xv[v8];
        const uint32_t bt = v8 << 3;
        chk(p.x & 0xffffu, bt + 0u); chk(p.x >> 16, bt + 1u);
        chk(p.y & 0xffffu, bt + 2u); chk(p.y >> 16, bt + 3u);
        chk(p.z & 0xffffu, bt + 4u); chk(p.z >> 16, bt + 5u);
        chk(p.w & 0xffffu, bt + 6u); chk(p.w >> 16, bt + 7u);
      }
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const uint64_t ok = __shfl_xor_sync(0xffffffffu, best, o);
      if (ok > best) best = ok;
    }
    if (lane == 0) wkey[warp] = best;
    __syncthreads();
    if (t < 32) {
      uint64_t tk = (t < 8) ? wkey[t] : 0ull;
#pragma unroll
      for (int o = 4; o > 0; o >>= 1) {
        const uint64_t ok = __shfl_xor_sync(0xffffffffu, tk, o);
        if (ok > tk) tk = ok;
      }
      if (t == 0) {
        win_key = tk;
        dst[pick] = tk;
        if (pick == TOPK - 1) { d_thr64[row] = tk; d_cnt[row] = TOPK; }
      }
    }
    __syncthreads();
    ceiling = win_key;
    __syncthreads();
  }
}

extern "C" __global__ void __launch_bounds__(128, 3) q4_df2_lmhead_regdirect_m8(
    const uint4* __restrict__ w, const int8_t* __restrict__ xq, const float* __restrict__ xamax,
    const int32_t* __restrict__ xsum, const uint16_t* __restrict__ srow, FusedHeadArgs a,
    uint32_t warm_blocks, uint32_t main_blocks,
    const uint64_t* __restrict__ d_thr64, uint32_t* __restrict__ d_cnt, uint32_t* __restrict__ d_nf,
    uint64_t* __restrict__ d_cand) {
  lmh_regdirect_small_body<1>(w, xq, xamax, xsum, srow, a, warm_blocks, main_blocks, d_thr64, d_cnt, d_nf, d_cand);
}
extern "C" __global__ void __launch_bounds__(128, 3) q4_df2_lmhead_regdirect_m16(
    const uint4* __restrict__ w, const int8_t* __restrict__ xq, const float* __restrict__ xamax,
    const int32_t* __restrict__ xsum, const uint16_t* __restrict__ srow, FusedHeadArgs a,
    uint32_t warm_blocks, uint32_t main_blocks,
    const uint64_t* __restrict__ d_thr64, uint32_t* __restrict__ d_cnt, uint32_t* __restrict__ d_nf,
    uint64_t* __restrict__ d_cand) {
  lmh_regdirect_small_body<2>(w, xq, xamax, xsum, srow, a, warm_blocks, main_blocks, d_thr64, d_cnt, d_nf, d_cand);
}
extern "C" __global__ void __launch_bounds__(128, 3) q4_df2_lmhead_regdirect_m32(
    const uint4* __restrict__ w, const int8_t* __restrict__ xq, const float* __restrict__ xamax,
    const int32_t* __restrict__ xsum, const uint16_t* __restrict__ srow, FusedHeadArgs a,
    uint32_t warm_blocks, uint32_t main_blocks,
    const uint64_t* __restrict__ d_thr64, uint32_t* __restrict__ d_cnt, uint32_t* __restrict__ d_nf,
    uint64_t* __restrict__ d_cand) {
  lmh_regdirect_small_body<4>(w, xq, xamax, xsum, srow, a, warm_blocks, main_blocks, d_thr64, d_cnt, d_nf, d_cand);
}

extern "C" __global__ void __launch_bounds__(256, 2) q4_df2_lmhead_regdirect_m112(
    const uint4* __restrict__ w, const int8_t* __restrict__ xq, const float* __restrict__ xamax,
    const int32_t* __restrict__ xsum, const uint16_t* __restrict__ srow, FusedHeadArgs a,
    uint32_t warm_blocks, uint32_t main_blocks,
    const uint64_t* __restrict__ d_thr64, uint32_t* __restrict__ d_cnt, uint32_t* __restrict__ d_nf,
    uint64_t* __restrict__ d_cand) {
  constexpr int A_BYTES = 8192, B_BYTES = 128 * 64, STAGE = A_BYTES + B_BYTES;
  __shared__ __align__(16) uint8_t smem[3 * STAGE];  // 49,152 B
  const uint32_t idx = blockIdx.x;
  if (idx >= main_blocks) return;
  const uint32_t nblocks = (a.vocab + 127u) / 128u;
  const int blk = (int)lmh_main_blk(idx, nblocks, warm_blocks);
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5, g_id = lane >> 2, t_id = lane & 3;
  const int wr = warp & 1, wc = warp >> 1, rows = (int)a.rows;
  const bool wact = 32 * wc < rows;
  auto sA = [&](int st) { return reinterpret_cast<uint4*>(smem + st * STAGE); };
  auto sB = [&](int st) { return smem + st * STAGE + A_BYTES; };
  const uint4* atab = w + (size_t)blk * a.kt * 512;
  const int r0 = tid >> 2, c16 = tid & 3;
  const uint8_t* xq_u8 = reinterpret_cast<const uint8_t*>(xq) + 16 * c16;
  const bool rv0 = (r0 < rows), rv1 = (r0 + 64 < rows);
  const uint8_t* gsrc0 = xq_u8 + (size_t)(rv0 ? r0 : 0) * a.ldx;
  const uint8_t* gsrc1 = xq_u8 + (size_t)(rv1 ? r0 + 64 : 0) * a.ldx;
  auto stage = [&](int h, int st) {
    const uint4* ap = atab + (size_t)h * 512 + tid;
    uint4* dp = sA(st) + tid;
    cp_async16(dp, ap, 16); cp_async16(dp + 256, ap + 256, 16);
    uint8_t* bp = sB(st) + r0 * 64 + 16 * c16;
    cp_async16(bp, gsrc0 + 64 * h, rv0 ? 16 : 0);
    cp_async16(bp + 64 * 64, gsrc1 + 64 * h, rv1 ? 16 : 0);
  };
  int acc[4][4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) for (int n = 0; n < 4; ++n) for (int r = 0; r < 4; ++r) acc[i][n][r] = 0;
#pragma unroll
  for (int i = 0; i < 2; ++i) { if (i < (int)a.kt) stage(i, i); cp_async_commit(); }
  int st = 0;
  for (int h = 0; h < (int)a.kt; ++h) {
    cp_async_wait1();
    __syncthreads();
    const int nf = h + 2, nxt = (st == 0) ? 2 : (st - 1);
    if (nf < (int)a.kt) stage(nf, nxt);
    cp_async_commit();
    if (wact) {
      const uint4* a4 = sA(st) + (8 * wr) * 32 + lane;
      const uint8_t* sb_c = sB(st) + (32 * wc + g_id) * 64 + 16 * t_id;
      uint4 bb[4], u0[4], u1[4];
#pragma unroll
      for (int n = 0; n < 4; ++n) bb[n] = *reinterpret_cast<const uint4*>(sb_c + 8 * n * 64);
#pragma unroll
      for (int i = 0; i < 4; ++i) { u0[i] = a4[(2 * i) * 32]; u1[i] = a4[(2 * i + 1) * 32]; }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t a0[4] = {u0[i].x, u1[i].x, u0[i].y, u1[i].y};
#pragma unroll
        for (int n = 0; n < 4; ++n) mma_u8(acc[i][n], a0, bb[n].x, bb[n].y);
      }
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t a1[4] = {u0[i].z, u1[i].z, u0[i].w, u1[i].w};
#pragma unroll
        for (int n = 0; n < 4; ++n) mma_u8(acc[i][n], a1, bb[n].z, bb[n].w);
      }
    }
    st = (st == 2) ? 0 : (st + 1);
  }
  cp_async_wait0();
  __syncthreads();

  struct RowMeta { uint64_t thr64; float cx, mg, cut_u; };
  RowMeta* sMeta = reinterpret_cast<RowMeta*>(smem);
  if (tid < 128) {
    if (tid < rows) {
      const float cx = __fmul_rn(a.c, __int2float_rn(xsum[tid]));
      const float mg = __fmul_rn(xamax[tid], a.g);
      const uint64_t t64 = d_thr64[tid];
      sMeta[tid] = {t64, cx, mg, lmh_conservative_cut((uint32_t)(t64 >> 32), mg)};
    } else {
      sMeta[tid] = {~0ull, 0.f, 0.f, CUDART_INF_F};
    }
  }
  __syncthreads();
  if (!wact) return;

  const int r_base = blk * 128 + 16 * g_id + 8 * wr;
  const uint2 sv0 = (r_base < (int)a.vocab) ? *reinterpret_cast<const uint2*>(srow + r_base) : make_uint2(0u, 0u);
  const uint2 sv1 = (r_base + 4 < (int)a.vocab) ? *reinterpret_cast<const uint2*>(srow + r_base + 4) : make_uint2(0u, 0u);
  const float sc[8] = {
      fq_h2f_bits(uint16_t(sv0.x)), fq_h2f_bits(uint16_t(sv0.x >> 16)),
      fq_h2f_bits(uint16_t(sv0.y)), fq_h2f_bits(uint16_t(sv0.y >> 16)),
      fq_h2f_bits(uint16_t(sv1.x)), fq_h2f_bits(uint16_t(sv1.x >> 16)),
      fq_h2f_bits(uint16_t(sv1.y)), fq_h2f_bits(uint16_t(sv1.y >> 16)),
  };

#pragma unroll
  for (int n = 0; n < 4; ++n) {
    const int lt0 = 32 * wc + 8 * n + 2 * t_id;
    if (lt0 < rows) {
      const RowMeta m0 = sMeta[lt0];
      const float cx0 = m0.cx, cut0 = m0.cut_u;
      uint32_t hit0 = 0u;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        if (!(((float)acc[i][n][0] - cx0) * sc[2 * i] < cut0)) hit0 |= (1u << (2 * i));
        if (!(((float)acc[i][n][2] - cx0) * sc[2 * i + 1] < cut0)) hit0 |= (1u << (2 * i + 1));
      }
      if (__builtin_expect(hit0 != 0u, 0)) {
        for (int i = 0; i < 4; ++i) {
          if (hit0 & (1u << (2 * i))) lmh_emit_cand_cold(acc[i][n][0], cx0, m0.mg, sc[2 * i], (uint32_t)(r_base + 2 * i), a.vocab, lt0, m0.thr64, a.cand_cap, d_cnt, d_nf, d_cand);
          if (hit0 & (1u << (2 * i + 1))) lmh_emit_cand_cold(acc[i][n][2], cx0, m0.mg, sc[2 * i + 1], (uint32_t)(r_base + 2 * i + 1), a.vocab, lt0, m0.thr64, a.cand_cap, d_cnt, d_nf, d_cand);
        }
      }
      if (lt0 + 1 < rows) {
        const RowMeta m1 = sMeta[lt0 + 1];
        const float cx1 = m1.cx, cut1 = m1.cut_u;
        uint32_t hit1 = 0u;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          if (!(((float)acc[i][n][1] - cx1) * sc[2 * i] < cut1)) hit1 |= (1u << (2 * i));
          if (!(((float)acc[i][n][3] - cx1) * sc[2 * i + 1] < cut1)) hit1 |= (1u << (2 * i + 1));
        }
        if (__builtin_expect(hit1 != 0u, 0)) {
          for (int i = 0; i < 4; ++i) {
            if (hit1 & (1u << (2 * i))) lmh_emit_cand_cold(acc[i][n][1], cx1, m1.mg, sc[2 * i], (uint32_t)(r_base + 2 * i), a.vocab, lt0 + 1, m1.thr64, a.cand_cap, d_cnt, d_nf, d_cand);
            if (hit1 & (1u << (2 * i + 1))) lmh_emit_cand_cold(acc[i][n][3], cx1, m1.mg, sc[2 * i + 1], (uint32_t)(r_base + 2 * i + 1), a.vocab, lt0 + 1, m1.thr64, a.cand_cap, d_cnt, d_nf, d_cand);
          }
        }
      }
    }
  }
}

extern "C" __global__ void __launch_bounds__(256) q4_df2_lmhead_reduce(
    const uint64_t* __restrict__ d_cand, const uint64_t* __restrict__ d_thr64,
    const uint32_t* __restrict__ d_cnt, const uint32_t* __restrict__ d_nf,
    uint32_t rows, uint32_t cand_cap, float* __restrict__ vals, uint32_t* __restrict__ ids) {
  __shared__ uint64_t wkey[8];
  __shared__ uint64_t win_key;
  const uint32_t row = blockIdx.x, t = threadIdx.x;
  if (row >= rows) return;
  const int warp = (int)(t >> 5), lane = (int)(t & 31);
  if (d_nf[row] != 0u) {
    if (t < TOPK) { vals[(size_t)row * TOPK + t] = -CUDART_INF_F; ids[(size_t)row * TOPK + t] = 0xffffffffu; }
    return;
  }
  const uint32_t cnt = min(d_cnt[row], cand_cap);
  const uint64_t thr64 = d_thr64[row];
  const uint64_t* src = d_cand + (size_t)row * cand_cap;
  uint64_t ceiling = ~0ull;
  for (int pick = 0; pick < TOPK; ++pick) {
    uint64_t best = 0ull;
    for (uint32_t i = t; i < cnt; i += 256) {
      const uint64_t k = src[i];
      if (k >= thr64 && k < ceiling && k > best) best = k;
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
      const uint64_t ok = __shfl_xor_sync(0xffffffffu, best, o);
      if (ok > best) best = ok;
    }
    if (lane == 0) wkey[warp] = best;
    __syncthreads();
    if (t < 32) {
      uint64_t tk = (t < 8) ? wkey[t] : 0ull;
#pragma unroll
      for (int o = 4; o > 0; o >>= 1) {
        const uint64_t ok = __shfl_xor_sync(0xffffffffu, tk, o);
        if (ok > tk) tk = ok;
      }
      if (t == 0) {
        win_key = tk;
        vals[(size_t)row * TOPK + pick] = ord_to_f32((uint32_t)(tk >> 32));
        ids[(size_t)row * TOPK + pick] = (tk == 0ull) ? 0x7fffffffu : (0xffffffffu - (uint32_t)tk);
      }
    }
    __syncthreads();
    ceiling = win_key;
    __syncthreads();
  }
}
