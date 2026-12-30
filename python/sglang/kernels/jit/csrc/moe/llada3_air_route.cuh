// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <sgl_kernel/tensor.h>  // TensorMatcher, SymbolicSize, SymbolicDevice

#include <sgl_kernel/utils.cuh>  // LaunchKernel, SGL_DEVICE

#include <algorithm>
#include <cooperative_groups.h>
#include <math_constants.h>

namespace sglang::llada3_air {
constexpr unsigned ALL = 0xffffffffu;
constexpr int E = 512, K = 8;

// Match the Air BF16 gate's FP32 FMA order and both butterfly reductions.
using BF = uint16_t;

SGL_DEVICE void load8(const BF* ptr, float (&x)[8]) {
  const uint4 v = *reinterpret_cast<const uint4*>(ptr);
  const uint32_t a[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    x[2 * i] = __uint_as_float(a[i] << 16);
    x[2 * i + 1] = __uint_as_float(a[i] & 0xffff0000u);
  }
}

template <int R, int E, bool Tail>
SGL_DEVICE void step(const BF* x, const BF* w, float (&s)[R][E]) {
  float b[E][8];
#pragma unroll
  for (int j = 0; j < E; ++j)
    load8(w + j * 2560, b[j]);
#pragma unroll
  for (int i = 0; i < R; ++i) {
    float a[8];
    load8(x + i * 2560, a);
#pragma unroll
    for (int j = 0; j < E; ++j) {
      float v;
      if constexpr (!Tail) {
        v = __fmul_rn(b[j][1], a[1]);
        v = __fmaf_rn(b[j][0], a[0], v);
      } else {
        v = __fmaf_rn(b[j][0], a[0], s[i][j]);
        v = __fmaf_rn(b[j][1], a[1], v);
      }
#pragma unroll
      for (int q = 2; q < 8; ++q)
        v = __fmaf_rn(b[j][q], a[q], v);
      s[i][j] = v;
    }
  }
}

// Save both the raw logit and unbiased score. Bias only affects selection.
SGL_DEVICE float gate_sigmoid(float v) {
  float y, z;
  asm("ex2.approx.f32 %0,%1;" : "=f"(y) : "f"(-v * __uint_as_float(0x3fb8aa3b)));
  asm("div.full.f32 %0,%1,%2;" : "=f"(z) : "f"(1.f), "f"(1.f + y));
  return z;
}

template <int R, int E>
__global__ __launch_bounds__(256) void air_gate_kernel(
    const BF* __restrict__ x, const BF* __restrict__ w, float* __restrict__ out, int reverse) {
  static_assert((R * E) % 4 == 0);
  int row = (reverse ? blockIdx.y : blockIdx.x) * R;
  int col = (reverse ? blockIdx.x : blockIdx.y) * E;
  const int tid = threadIdx.x;
  x += row * 2560 + tid * 8;
  w += col * 2560 + tid * 8;
  float s[R][E];
  step<R, E, false>(x, w, s);
  if (tid < 64) {
    step<R, E, true>(x + 2048, w + 2048, s);
  } else {
// Match the signed zero produced by the padded +0 terms.
#pragma unroll
    for (int i = 0; i < R; ++i)
#pragma unroll
      for (int j = 0; j < E; ++j)
        s[i][j] = __fadd_rn(s[i][j], 0.f);
  }
  __shared__ float partial[R * E * 8];
#pragma unroll
  for (int i = 0; i < R; ++i) {
#pragma unroll
    for (int j = 0; j < E; ++j) {
      float v = s[i][j];
#pragma unroll
      for (int d = 16; d; d >>= 1)
        v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, d));
      if ((tid & 31) == 0) partial[(i * E + j) * 8 + tid / 32] = v;
    }
  }
  __syncthreads();
#pragma unroll
  for (int k = tid; k < R * E * 8; k += 256) {
    float v = partial[k];
#pragma unroll
    for (int d = 4; d; d >>= 1)
      v = __fadd_rn(v, __shfl_xor_sync(0xffffffffu, v, d));
    int id = k / 8;
    if ((k & 7) == 0) {
      const int idx = (row + id / E) * 512 + col + id % E;
      out[idx] = v;
      const int rows = R * (reverse ? gridDim.y : gridDim.x);
      out[rows * 512 + idx] = gate_sigmoid(v);
    }
  }
}

SGL_DEVICE float divide(float x, float y) {
  float z;
  asm("div.full.f32 %0,%1,%2;" : "=f"(z) : "f"(x), "f"(y));
  return z;
}

SGL_DEVICE unsigned key(float x) {
  unsigned u = __float_as_uint(x == 0.f ? 0.f : x);
  // Reserve zero for masked and previously selected experts, even for
  // a negative NaN with all payload bits set. Picks must remain unique.
  return max(1u, (u >> 31) ? ~u : (u ^ 0x80000000u));
}

SGL_DEVICE unsigned before(int lane) {
  return (1u << lane) - 1u;
}

template <int M>
SGL_DEVICE void init_layout(unsigned* owners, int* sorted) {
  for (int i = threadIdx.x; i < E; i += blockDim.x)
    owners[i] = 0;
  if (sorted && threadIdx.x < M * 32) {
    constexpr int P = M * K;
    reinterpret_cast<int4*>(sorted)[threadIdx.x] = make_int4(P, P, P, P);
  }
}

template <int M>
SGL_DEVICE void write_compact(int lane, unsigned* owners, int* ids, int* sorted, int* experts, int* post) {
  int count = 0;
#pragma unroll
  for (int i = 0; i < M * K; i += 32) {
    int pair = i + lane, e = ids[pair];
    unsigned bits = owners[e];
    bool first = ((__ffs(int(bits)) - 1) / 4) == pair / K;
    unsigned mask = __ballot_sync(ALL, first);
    if (first) {
      int pos = count + __popc(mask & before(lane));
      sorted[pos] = e;
      experts[pos] = int(bits);
    }
    count += __popc(mask);
  }
  if (lane == 0) *post = count;
}

// One ownership bit per token. An expert occurs at most once per row, so
// active experts need exactly one 16-row tile, even for W16.
template <int M, bool Compact>
SGL_DEVICE void align(int id, unsigned* owners, int* ids, int* sorted, int* experts, int* post) {
  int lane = threadIdx.x % 32, row = threadIdx.x / 32;
  if (row < M && lane < K) {
    unsigned mark = Compact ? (unsigned(lane + 1) << (row * 4)) : (1u << row);
    atomicOr(owners + id, mark);
  }
  __syncthreads();
  if (Compact) {
    // Same table format as _pack_routes: first appearance in token order,
    // four bits per row storing the one-based slot.
    if (row == 0) {
      write_compact<M>(lane, owners, ids, sorted, experts, post);
    }
    return;
  }
  if (row >= M) return;
  int dst = 0, count = 0;
#pragma unroll
  for (int i = 0; i < E; i += 32) {
    bool live = owners[i + lane] != 0;
    unsigned bits = __ballot_sync(ALL, live);
    if (row == 0 && live) experts[count + __popc(bits & before(lane))] = i + lane;
    if ((id & ~31) == i) dst = count + __popc(bits & before(id & 31));
    count += __popc(bits);
  }
  if (threadIdx.x == 0) *post = count * 16;
  if (lane < K) sorted[dst * 16 + __popc(owners[id] & before(row))] = row * K + lane;
}

template <int M>
__global__ void
draft(const float* x, const float* bias, float* weights, int* ids, int* sorted, int* experts, int* post) {
  __shared__ unsigned heaps[2][E / 2], owners[E];
  __shared__ int sizes[16], allowed[16];
  int e = threadIdx.x, lane = e % 32, row = e / 32;
  if constexpr (M == 8) {
    // Every B8 block has a separate expert shortlist. Pack all blocks
    // together in the next launch, after each request has selected IDs.
    x += blockIdx.x * M * E;
    weights += blockIdx.x * M * K;
    ids += blockIdx.x * M * K;
  } else {
    init_layout<M>(owners, sorted);
  }
  float peak = -CUDART_INF_F;
  float b = bias[e];
  bool bad = !isfinite(b);
#pragma unroll
  for (int i = 0; i < M; ++i) {
    bad |= !isfinite(x[i * E + e - int(gridDim.x) * M * E]);
    peak = fmaxf(peak, x[i * E + e] + b);
  }
  const bool invalid = __syncthreads_or(bad);
  unsigned score = key(__fmaf_rn(-3.e-7f, float(e), peak));
  // Each warp sorts 32 local keys. In four subsequent merges discard
  // everything below local rank 16: we need only the global threshold.
  unsigned v = score;
#pragma unroll
  for (int size = 2; size <= 32; size *= 2) {
#pragma unroll
    for (int d = size / 2; d; d /= 2) {
      unsigned other = __shfl_xor_sync(ALL, v, d);
      bool descending = ((lane & size) == 0) == ((lane & d) == 0);
      v = descending ? max(v, other) : min(v, other);
    }
  }
  if (lane < 16) heaps[0][row * 16 + lane] = v;
  __syncthreads();
#pragma unroll
  for (int stage = 0; stage < 4; ++stage) {
    // Keep warp zero active in full on the final 16-key merge.
    if (e < (128 >> stage) || row == 0) {
      int offset = stage == 3 ? 0 : (e >> 4) * 32;
      unsigned left = heaps[stage & 1][offset + (e & 15)];
      unsigned right = heaps[stage & 1][offset + 31 - (e & 15)];
      unsigned best = max(left, right);
#pragma unroll
      for (int d = 8; d; d /= 2) {
        unsigned other = __shfl_xor_sync(ALL, best, d);
        best = (lane & d) ? min(best, other) : max(best, other);
      }
      heaps[1 - (stage & 1)][e] = best;
    }
    __syncthreads();
  }
  unsigned cutoff = heaps[0][15];

  // Clip the qualifying mask in expert order, including ties at rank 16.
  unsigned hit = __ballot_sync(ALL, score >= cutoff);
  if (lane == 0) sizes[row] = __popc(hit);
  __syncthreads();
  int base = lane < row ? sizes[lane] : 0;
  int pos = __reduce_add_sync(ALL, base) + __popc(hit & before(lane));
  if (score >= cutoff && pos < 16) allowed[pos] = e;
  __syncthreads();

  int id = 0;
  if (row < M) {
    int c = allowed[lane & 15];
    float raw = x[row * E + c];
    float value = __fmaf_rn(-3.e-7f, float(c), raw + bias[c]);
    int rank = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i)
      rank += __shfl_sync(ALL, value, i) > value;
    unsigned choices = __ballot_sync(ALL, lane < 16 && rank < K);
    // -10000 - 3e-7*e rounds to -10000 for all 512 disallowed experts.
    // If the cutoff reaches this sentinel, the first eight eligible
    // indices must fit in the first 24 experts (at most 16 exclusions).
    bool sentinel = __popc(__ballot_sync(ALL, lane < 16 && value > -10000.f)) < K;
    if (sentinel) {
      unsigned excluded = lane < 16 && c < 32 && value < -10000.f ? (1u << c) : 0;
      choices = ~__reduce_or_sync(ALL, excluded);
    }
#pragma unroll
    for (int i = 0; i < K; ++i) {
      if (lane == i) id = __ffs(int(choices)) - 1;
      choices &= choices - 1;
    }
    if (!sentinel) id = allowed[id];
    float s = lane < K ? x[row * E + id] : 0.f;
    float mx = s;
#pragma unroll
    for (int d = 4; d; d >>= 1)
      mx = fmaxf(mx, __shfl_xor_sync(ALL, mx, d));
    float inv = divide(1.f, mx > 1.e-30f ? mx : 1.f);
    float scaled = __fmul_rn(s, inv);
    // Match the first FMA and binary reduction of _token_topk_kernel.
    float sum = __fmaf_rn(s, inv, __shfl_xor_sync(ALL, scaled, 4));
    sum = __fadd_rn(sum, __shfl_xor_sync(ALL, sum, 2));
    sum = __fadd_rn(sum, __shfl_xor_sync(ALL, sum, 1));
    if (lane < K) {
      ids[row * K + lane] = id;
      weights[row * K + lane] = invalid ? CUDART_NAN_F : mx > 1.e-30f ? divide(scaled, sum) : .125f;
    }
  }
  if constexpr (M == 16) align<M, false>(id, owners, ids, sorted, experts, post);
}

// A warp owns eight groups of 64 experts. Select groups by the sum of
// their two best scores. Emit strict winners in ID order, then cutoff ties.
SGL_DEVICE int verify_row(const float* x, const float* bias, float* weights, int* ids, int row, int* picked) {
  int lane = threadIdx.x % 32, group = lane / 4;
  unsigned vals[16];
  float hi = -CUDART_INF_F, lo = -CUDART_INF_F;
#pragma unroll
  for (int i = 0; i < 16; ++i) {
    int c = group * 64 + i * 4 + (lane & 3);
    float v = x[row * E + c] + bias[c];
    vals[i] = key(v);
    lo = fmaxf(lo, fminf(hi, v));
    hi = fmaxf(hi, v);
  }
#pragma unroll
  for (int d = 1; d <= 2; d *= 2) {
    float a = __shfl_xor_sync(ALL, hi, d);
    float b = __shfl_xor_sync(ALL, lo, d);
    lo = fmaxf(fminf(hi, a), fmaxf(lo, b));
    hi = fmaxf(hi, a);
  }
  float score = hi + lo;
  int above = 0;
#pragma unroll
  for (int g = 0; g < 8; ++g) {
    float other = __shfl_sync(ALL, score, g * 4);
    above += other > score || (other == score && g < group);
  }
#pragma unroll
  for (int i = 0; i < 16; ++i)
    if (above >= 4) vals[i] = 0;
  unsigned chosen = 0, cutoff = 0;
  int expert = 0;
#pragma unroll 1
  for (int rank = 0; rank < K; ++rank) {
    unsigned local = 0;
#pragma unroll
    for (int i = 0; i < 16; ++i)
      local = max(local, vals[i]);
    cutoff = __reduce_max_sync(ALL, local);
    int index = E;
#pragma unroll
    for (int i = 15; i >= 0; --i)
      if (vals[i] == cutoff) index = group * 64 + i * 4 + (lane & 3);
    int winner = __reduce_min_sync(ALL, index);
    if (lane == rank) {
      expert = winner;
      chosen = cutoff;
    }
#pragma unroll
    for (int i = 0; i < 16; ++i)
      if (group * 64 + i * 4 + (lane & 3) == winner) vals[i] = 0;
  }
  // Preserve slot order through the final BF16 expert reduction.
  int order = expert + (chosen == cutoff ? E : 0), slot = 0;
#pragma unroll
  for (int i = 0; i < K; ++i)
    slot += __shfl_sync(ALL, order, i) < order;
  int local = (threadIdx.x / 32) * K;
  if (lane < K) picked[local + slot] = expert;
  __syncwarp();
  int id = picked[local + lane % K];
  float raw = x[row * E + id];
  float sum = raw;
#pragma unroll
  for (int d = 4; d; d >>= 1)
    sum = __fadd_rn(sum, __shfl_xor_sync(ALL, sum, d));
  if (lane < K) {
    weights[row * K + lane] = divide(raw, sum);
    ids[row * K + lane] = id;
  }
  return id;
}

__global__ void
verify_w4(const float* x, const float* bias, float* weights, int* ids, int* sorted, int* experts, int* post) {
  __shared__ unsigned owners[E];
  __shared__ int picked[4 * K];
  init_layout<4>(owners, nullptr);
  __syncthreads();
  int id = verify_row(x, bias, weights, ids, threadIdx.x / 32, picked);
  align<4, true>(id, owners, ids, sorted, experts, post);
}

__global__ void verify_w16(const float* x, const float* bias, float* weights, int* ids) {
  __shared__ int picked[K];
  verify_row(x, bias, weights, ids, blockIdx.x, picked);
}

// Single-request W8 compact. Launch exactly one SM90 cluster.
__global__ void __cluster_dims__(4, 1, 1) verify_w8_cluster(
    const float* x, const float* bias, float* weights, int* ids, int* sorted, int* experts, int* post) {
  constexpr int M = 8;
  auto cluster = cooperative_groups::this_cluster();
  const int rank = cluster.block_rank();
  int lane = threadIdx.x % 32, row = rank * 2 + threadIdx.x / 32;
  __shared__ int picked[2 * K];
  __shared__ int ordered[M * K];
  __shared__ unsigned owners[E];
  if (rank == 0) init_layout<M>(owners, nullptr);
  int id = verify_row(x, bias, weights, ids, row, picked);

  // All blocks are live and rank zero has cleared the shared owner masks.
  cluster.sync();
  if (lane < K) {
    int* all_ids = cluster.map_shared_rank(ordered, 0);
    unsigned* all_bits = cluster.map_shared_rank(owners, 0);
    all_ids[row * K + lane] = id;
    atomicOr(all_bits + id, unsigned(lane + 1) << (row * 4));
  }
  // Complete every remote write before any CTA exits. Only rank zero
  // accesses its own memory from here on.
  cluster.sync();
  if (row == 0) {
    write_compact<M>(lane, owners, ordered, sorted, experts, post);
  }
}
// A single CTA is compute-bound at W16. Distribute grouped top-k across
// independent SMs, then consume IDs on the same stream without a host sync.
__global__ void pack_w16(int* ids, int* sorted, int* experts, int* post) {
  constexpr int M = 16;
  __shared__ unsigned owners[E];
  init_layout<M>(owners, sorted);
  __syncthreads();
  int id = ids[(threadIdx.x / 32) * K + threadIdx.x % K];
  align<M, false>(id, owners, ids, sorted, experts, post);
}

// One bit per (expert, token), up to 256 tokens. Both selectors emit unique
// experts within each row. A repeated expert can require several M-row tiles.
template <int Words>
__global__ void pack_batch(int pairs, const int* ids, int* sorted, int* experts, int* post) {
  constexpr int Tile = 16;
  __shared__ unsigned owners[Words][E];
  __shared__ int totals[E / 32], starts[E];
  int t = threadIdx.x, warp = t / 32, lane = t % 32;
#pragma unroll
  for (int word = 0; word < Words; ++word)
    owners[word][t] = 0;
  // Fill padding. Both bounds are multiples of 4 for B8/W8.
  int capacity = min(pairs * Tile, pairs + E * (Tile - 1));
  for (int i = t; i < capacity / 4; i += E)
    reinterpret_cast<int4*>(sorted)[i] = make_int4(pairs, pairs, pairs, pairs);
  __syncthreads();
  for (int p = t; p < pairs; p += E) {
    int row = p / K;
    atomicOr(&owners[row / 32][ids[p]], 1u << (row % 32));
  }
  __syncthreads();

  int size = 0;
#pragma unroll
  for (int word = 0; word < Words; ++word)
    size += __popc(owners[word][t]);
  int tiles = (size + Tile - 1) / Tile;
  int end = tiles;
#pragma unroll
  for (int d = 1; d < 32; d *= 2) {
    int prev = __shfl_up_sync(ALL, end, d);
    if (lane >= d) end += prev;
  }
  if (lane == 31) totals[warp] = end;
  __syncthreads();
  int previous = lane < warp ? totals[lane] : 0;
  end += __reduce_add_sync(ALL, previous);
  starts[t] = (end - tiles) * Tile;
  for (int i = end - tiles; i < end; ++i)
    experts[i] = t;
  if (t == E - 1) *post = end * Tile;
  __syncthreads();
  for (int p = t; p < pairs; p += E) {
    int row = p / K, e = ids[p];
    int dst = starts[e];
#pragma unroll
    for (int word = 0; word < Words; ++word) {
      unsigned mask = word < row / 32 ? ALL : word == row / 32 ? before(row % 32) : 0;
      dst += __popc(owners[word][e] & mask);
    }
    sorted[dst] = p;
  }
}

void run(
    tvm::ffi::TensorView x,
    tvm::ffi::TensorView gate,
    tvm::ffi::TensorView bias,
    tvm::ffi::TensorView scratch,
    tvm::ffi::TensorView weights,
    tvm::ffi::TensorView ids,
    tvm::ffi::TensorView layout,
    bool preview,
    bool batched) {
  using namespace host;
  SymbolicSize rows{"width"};
  SymbolicDevice dev;
  dev.set_options<kDLCUDA>();
  TensorMatcher({rows, 2560}).with_dtype<bf16_t>().with_device<kDLCUDA>(dev).verify(x);
  TensorMatcher({E, 2560}).with_dtype<bf16_t>().with_device<kDLCUDA>(dev).verify(gate);
  TensorMatcher({E}).with_dtype<float>().with_device<kDLCUDA>(dev).verify(bias);
  TensorMatcher({2, rows, E}).with_dtype<float>().with_device<kDLCUDA>(dev).verify(scratch);
  TensorMatcher({rows, K}).with_dtype<float>().with_device<kDLCUDA>(dev).verify(weights);
  TensorMatcher({rows, K}).with_dtype<int32_t>().with_device<kDLCUDA>(dev).verify(ids);
  const int64_t n = rows.unwrap();
  CHECK_HOST(batched ? (n >= 16 && n <= 256 && n % 8 == 0) : (n == 16 || (!preview && (n == 4 || n == 8))))
      << "Unsupported Air route width";
  const int64_t pairs = n * K;
  const int64_t capacity = batched ? std::min(16 * pairs, pairs + E * 15) : (n == 16 ? 16 * pairs : pairs);
  const int64_t groups = batched ? capacity / 16 : pairs;
  TensorMatcher({capacity + groups + 1}).with_dtype<int32_t>().with_device<kDLCUDA>(dev).verify(layout);
  CHECK_HOST(((uintptr_t(x.data_ptr()) | uintptr_t(gate.data_ptr()) | uintptr_t(layout.data_ptr())) & 15) == 0)
      << "Air routing requires 16-byte aligned vectors";

  auto device = dev.unwrap();
  auto a = static_cast<const BF*>(x.data_ptr());
  auto w = static_cast<const BF*>(gate.data_ptr());
  auto logits = static_cast<float*>(scratch.data_ptr());
  auto scores = logits + n * E;
  auto b = static_cast<const float*>(bias.data_ptr());
  auto out = static_cast<float*>(weights.data_ptr());
  auto index = static_cast<int*>(ids.data_ptr());
  auto sorted = static_cast<int*>(layout.data_ptr());
  auto experts = sorted + capacity;
  auto post = experts + groups;
  if (batched) {
    LaunchKernel(dim3(128, n / 4), 256, device)(air_gate_kernel<4, 4>, a, w, logits, 1);
    if (preview) {
      LaunchKernel(n / 8, E, device)(draft<8>, scores, b, out, index, sorted, experts, post);
    } else {
      LaunchKernel(n, 32, device)(verify_w16, scores, b, out, index);
    }
    if (n <= 128) {
      LaunchKernel(1, E, device)(pack_batch<4>, int(pairs), index, sorted, experts, post);
    } else {
      LaunchKernel(1, E, device)(pack_batch<8>, int(pairs), index, sorted, experts, post);
    }
  } else if (n == 4) {
    LaunchKernel(dim3(2, 256), 256, device)(air_gate_kernel<2, 2>, a, w, logits, 0);
    LaunchKernel(1, 128, device)(verify_w4, scores, b, out, index, sorted, experts, post);
  } else if (n == 8) {
    LaunchKernel(dim3(128, 2), 256, device)(air_gate_kernel<4, 4>, a, w, logits, 1);
    LaunchKernel(4, 64, device)(verify_w8_cluster, scores, b, out, index, sorted, experts, post);
  } else {
    LaunchKernel(dim3(4, 128), 256, device)(air_gate_kernel<4, 4>, a, w, logits, 0);
    if (preview) {
      LaunchKernel(1, 512, device)(draft<16>, scores, b, out, index, sorted, experts, post);
    } else {
      LaunchKernel(16, 32, device)(verify_w16, scores, b, out, index);
      LaunchKernel(1, 512, device)(pack_w16, index, sorted, experts, post);
    }
  }
}
}  // namespace sglang::llada3_air
