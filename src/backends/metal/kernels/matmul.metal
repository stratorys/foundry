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
