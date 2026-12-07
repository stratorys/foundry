struct MatmulOperand {
  uint offset;
  uint row_stride;
  uint col_stride;
  uint batch_strides[MAX_RANK];
};

struct MatmulArgs {
  uint m;
  uint n;
  uint k;
  uint batch_ndim;
  uint batch_dims[MAX_RANK];
  MatmulOperand lhs;
  MatmulOperand rhs;
};

inline uint matmul_base(uint batch, constant MatmulArgs &args,
                        constant MatmulOperand &operand) {
  uint index = operand.offset;
  for (uint dim = args.batch_ndim; dim > 0; --dim) {
    uint size = args.batch_dims[dim - 1];
    index += (batch % size) * operand.batch_strides[dim - 1];
    batch /= size;
  }
  return index;
}

template <typename T>
kernel void matmul_tiled(device const T *lhs [[buffer(0)]],
                         device const T *rhs [[buffer(1)]],
                         device T *output [[buffer(2)]],
                         constant MatmulArgs &args [[buffer(3)]],
                         uint3 group [[threadgroup_position_in_grid]],
                         uint3 tid [[thread_position_in_threadgroup]]) {
  threadgroup float lhs_tile[MATMUL_TILE][MATMUL_TILE];
  threadgroup float rhs_tile[MATMUL_TILE][MATMUL_TILE];
  uint row = group.y * MATMUL_TILE + tid.y;
  uint col = group.x * MATMUL_TILE + tid.x;
  uint lhs_base = matmul_base(group.z, args, args.lhs);
  uint rhs_base = matmul_base(group.z, args, args.rhs);
  float acc = 0.0f;
  for (uint k_start = 0; k_start < args.k; k_start += MATMUL_TILE) {
    uint lhs_k = k_start + tid.x;
    uint rhs_k = k_start + tid.y;
    lhs_tile[tid.y][tid.x] =
        (row < args.m && lhs_k < args.k)
            ? to_float(lhs[lhs_base + row * args.lhs.row_stride +
                           lhs_k * args.lhs.col_stride])
            : 0.0f;
    rhs_tile[tid.y][tid.x] =
        (rhs_k < args.k && col < args.n)
            ? to_float(rhs[rhs_base + rhs_k * args.rhs.row_stride +
                           col * args.rhs.col_stride])
            : 0.0f;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint inner = 0; inner < MATMUL_TILE; ++inner) {
      acc += lhs_tile[tid.y][inner] * rhs_tile[inner][tid.x];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  if (row < args.m && col < args.n) {
    output[(group.z * args.m + row) * args.n + col] = from_float<T>(acc);
  }
}

#define INSTANTIATE_MATMUL(name, T)                                            \
  template [[host_name(name)]] kernel void matmul_tiled<T>(                    \
      device const T *, device const T *, device T *, constant MatmulArgs &,   \
      uint3, uint3);

INSTANTIATE_MATMUL("matmul_f32", float)
INSTANTIATE_MATMUL("matmul_bf16", bf16_t)

// Loads GEMV_VECTOR (8) consecutive elements. The host checks that every
// address passed here is a multiple of 8 elements, so the vector loads are
// aligned.
inline void load_vector(device const float *values, thread float *out) {
  device const float4 *vectors = (device const float4 *)values;
  float4 low = vectors[0];
  float4 high = vectors[1];
  out[0] = low.x;
  out[1] = low.y;
  out[2] = low.z;
  out[3] = low.w;
  out[4] = high.x;
  out[5] = high.y;
  out[6] = high.z;
  out[7] = high.w;
}

// Each 32-bit word holds two bf16 values, the lower address in the low half.
inline void load_vector(device const bf16_t *values, thread float *out) {
  uint4 words = *((device const uint4 *)values);
  for (uint word = 0; word < 4; ++word) {
    out[2 * word] = as_type<float>(words[word] << 16);
    out[2 * word + 1] = as_type<float>(words[word] & 0xFFFF0000u);
  }
}

// Single-row matmul for decode: output[col] = sum_k lhs[k] * rhs[k, col], with
// rhs contiguous along k. Each simdgroup computes GEMV_COLS outputs; its lanes
// read consecutive runs of GEMV_VECTOR elements of k, then a simd_sum reduces
// the partial sums. Accumulation is in f32.
template <typename T>
kernel void matmul_gemv(device const T *lhs [[buffer(0)]],
                        device const T *rhs [[buffer(1)]],
                        device T *output [[buffer(2)]],
                        constant MatmulArgs &args [[buffer(3)]],
                        uint3 group [[threadgroup_position_in_grid]],
                        uint simdgroup [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  uint lhs_base = matmul_base(group.z, args, args.lhs);
  uint rhs_base = matmul_base(group.z, args, args.rhs);
  uint first_col = (group.x * GEMV_SIMDGROUPS + simdgroup) * GEMV_COLS;
  float acc[GEMV_COLS];
  for (uint col = 0; col < GEMV_COLS; ++col) {
    acc[col] = 0.0f;
  }
  for (uint k = lane * GEMV_VECTOR; k < args.k;
       k += GEMV_SIMD_WIDTH * GEMV_VECTOR) {
    float x[GEMV_VECTOR];
    load_vector(lhs + lhs_base + k, x);
    for (uint col = 0; col < GEMV_COLS; ++col) {
      uint n = first_col + col;
      if (n < args.n) {
        float w[GEMV_VECTOR];
        load_vector(rhs + rhs_base + n * args.rhs.col_stride + k, w);
        for (uint i = 0; i < GEMV_VECTOR; ++i) {
          acc[col] += x[i] * w[i];
        }
      }
    }
  }
  for (uint col = 0; col < GEMV_COLS; ++col) {
    float sum = simd_sum(acc[col]);
    uint n = first_col + col;
    if (lane == 0 && n < args.n) {
      output[group.z * args.n + n] = from_float<T>(sum);
    }
  }
}

#define INSTANTIATE_GEMV(name, T)                                              \
  template [[host_name(name)]] kernel void matmul_gemv<T>(                     \
      device const T *, device const T *, device T *, constant MatmulArgs &,   \
      uint3, uint, uint);

INSTANTIATE_GEMV("matmul_gemv_f32", float)
INSTANTIATE_GEMV("matmul_gemv_bf16", bf16_t)

// Fully unrolled loops keep the arrays of simdgroup matrices in registers.
#define UNROLL _Pragma("clang loop unroll(full)")

// Multi-row matmul: each threadgroup computes a GEMM_BM x GEMM_BN output tile
// with four simdgroups of (GEMM_BM / 2) x (GEMM_BN / 2). Each step of GEMM_BK
// along k stages both operand tiles in threadgroup memory as f32, contiguous
// along k, with zeros outside the matrices; 8 x 8 simdgroup matrices multiply
// them, the rhs tile loaded transposed. With VECTOR, the host checked that both
// operands are contiguous along k and aligned to GEMV_VECTOR elements, so each
// thread loads runs of GEMV_VECTOR elements; otherwise operands are read
// element by element through their strides.
template <typename T, bool VECTOR>
inline void gemm_load_tile(device const T *matrix, uint base, uint outer_stride,
                           uint k_stride, uint outer0, uint outer_count,
                           uint k0, uint k_count, threadgroup float *tile,
                           uint tid) {
  if (VECTOR) {
    for (uint run = tid; run < GEMM_TILE * GEMM_BK / GEMV_VECTOR;
         run += GEMM_THREADS) {
      uint outer = run / (GEMM_BK / GEMV_VECTOR);
      uint k = (run % (GEMM_BK / GEMV_VECTOR)) * GEMV_VECTOR;
      float values[GEMV_VECTOR];
      if (outer0 + outer < outer_count && k0 + k < k_count) {
        load_vector(matrix + base + (outer0 + outer) * outer_stride + k0 + k,
                    values);
      } else {
        for (uint i = 0; i < GEMV_VECTOR; ++i) {
          values[i] = 0.0f;
        }
      }
      threadgroup float4 *out =
          (threadgroup float4 *)(tile + outer * GEMM_BK + k);
      out[0] = float4(values[0], values[1], values[2], values[3]);
      out[1] = float4(values[4], values[5], values[6], values[7]);
    }
  } else {
    for (uint i = tid; i < GEMM_TILE * GEMM_BK; i += GEMM_THREADS) {
      uint outer = outer0 + i / GEMM_BK;
      uint k = k0 + i % GEMM_BK;
      tile[i] =
          (outer < outer_count && k < k_count)
              ? to_float(matrix[base + outer * outer_stride + k * k_stride])
              : 0.0f;
    }
  }
}

template <typename T, bool VECTOR>
kernel void matmul_gemm(device const T *lhs [[buffer(0)]],
                        device const T *rhs [[buffer(1)]],
                        device T *output [[buffer(2)]],
                        constant MatmulArgs &args [[buffer(3)]],
                        uint3 group [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]],
                        uint simdgroup [[simdgroup_index_in_threadgroup]],
                        uint lane [[thread_index_in_simdgroup]]) {
  constexpr uint SUB = GEMM_TILE / 2;
  constexpr uint FRAGS = SUB / 8;
  threadgroup float lhs_tile[GEMM_TILE * GEMM_BK];
  threadgroup float rhs_tile[GEMM_TILE * GEMM_BK];
  uint lhs_base = matmul_base(group.z, args, args.lhs);
  uint rhs_base = matmul_base(group.z, args, args.rhs);
  uint row0 = group.y * GEMM_TILE;
  uint col0 = group.x * GEMM_TILE;
  uint sub_row = (simdgroup / 2) * SUB;
  uint sub_col = (simdgroup % 2) * SUB;
  simdgroup_float8x8 acc[FRAGS][FRAGS];
  UNROLL
  for (uint i = 0; i < FRAGS; ++i) {
    UNROLL
    for (uint j = 0; j < FRAGS; ++j) {
      acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }
  }
  for (uint k0 = 0; k0 < args.k; k0 += GEMM_BK) {
    gemm_load_tile<T, VECTOR>(lhs, lhs_base, args.lhs.row_stride,
                              args.lhs.col_stride, row0, args.m, k0, args.k,
                              lhs_tile, tid);
    gemm_load_tile<T, VECTOR>(rhs, rhs_base, args.rhs.col_stride,
                              args.rhs.row_stride, col0, args.n, k0, args.k,
                              rhs_tile, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    UNROLL
    for (uint kk = 0; kk < GEMM_BK; kk += 8) {
      simdgroup_float8x8 a[FRAGS];
      simdgroup_float8x8 b[FRAGS];
      UNROLL
      for (uint i = 0; i < FRAGS; ++i) {
        simdgroup_load(a[i], lhs_tile + (sub_row + i * 8) * GEMM_BK + kk,
                       GEMM_BK);
        simdgroup_load(b[i], rhs_tile + (sub_col + i * 8) * GEMM_BK + kk,
                       GEMM_BK, ulong2(0, 0), true);
      }
      UNROLL
      for (uint i = 0; i < FRAGS; ++i) {
        UNROLL
        for (uint j = 0; j < FRAGS; ++j) {
          simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
      }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
  }
  // Each lane holds two consecutive columns of one row of every 8 x 8
  // fragment; this is the layout of simdgroup matrices on Apple GPUs.
  uint quad = lane / 4;
  uint frag_row = (quad & 4) + (lane / 2) % 4;
  uint frag_col = (quad & 2) * 2 + (lane % 2) * 2;
  UNROLL
  for (uint i = 0; i < FRAGS; ++i) {
    uint row = row0 + sub_row + i * 8 + frag_row;
    UNROLL
    for (uint j = 0; j < FRAGS; ++j) {
      uint col = col0 + sub_col + j * 8 + frag_col;
      auto values = acc[i][j].thread_elements();
      UNROLL
      for (uint e = 0; e < 2; ++e) {
        if (row < args.m && col + e < args.n) {
          output[(group.z * args.m + row) * args.n + col + e] =
              from_float<T>(values[e]);
        }
      }
    }
  }
}

#define INSTANTIATE_GEMM(name, T, VECTOR)                                      \
  template [[host_name(name)]] kernel void matmul_gemm<T, VECTOR>(             \
      device const T *, device const T *, device T *, constant MatmulArgs &,   \
      uint3, uint, uint, uint);

INSTANTIATE_GEMM("matmul_gemm_f32", float, false)
INSTANTIATE_GEMM("matmul_gemm_bf16", bf16_t, false)
INSTANTIATE_GEMM("matmul_gemm_vector_f32", float, true)
INSTANTIATE_GEMM("matmul_gemm_vector_bf16", bf16_t, true)
