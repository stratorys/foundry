template <typename T>
kernel void
slice_scatter_strided(device const T *input [[buffer(0)]],
                      device T *output [[buffer(1)]],
                      constant StridedArgs &input_args [[buffer(2)]],
                      constant StridedArgs &output_args [[buffer(3)]],
                      uint gid [[thread_position_in_grid]]) {
  if (gid >= input_args.count) {
    return;
  }
  output[strided_index(gid, output_args)] =
      input[strided_index(gid, input_args)];
}

#define INSTANTIATE_SLICE_SCATTER(name, T)                                     \
  template [[host_name(name)]] kernel void slice_scatter_strided<T>(           \
      device const T *, device T *, constant StridedArgs &,                    \
      constant StridedArgs &, uint);

INSTANTIATE_SLICE_SCATTER("slice_scatter_f32", float)
INSTANTIATE_SLICE_SCATTER("slice_scatter_bf16", bf16_t)

struct SliceScatterArgs {
  StridedArgs window;
  uint dim_stride;
  uint last_position;
  uint position_offset;
};

// The position is read on the device; past the last position where the
// source fits, nothing is written.
template <typename T>
kernel void slice_scatter_at(device const T *input [[buffer(0)]],
                             device const uint *position [[buffer(1)]],
                             device T *output [[buffer(2)]],
                             constant StridedArgs &input_args [[buffer(3)]],
                             constant SliceScatterArgs &args [[buffer(4)]],
                             uint gid [[thread_position_in_grid]]) {
  uint start = position[args.position_offset];
  if (gid >= input_args.count || start > args.last_position) {
    return;
  }
  output[strided_index(gid, args.window) + start * args.dim_stride] =
      input[strided_index(gid, input_args)];
}

#define INSTANTIATE_SLICE_SCATTER_AT(name, T)                                  \
  template [[host_name(name)]] kernel void slice_scatter_at<T>(                \
      device const T *, device const uint *, device T *,                       \
      constant StridedArgs &, constant SliceScatterArgs &, uint);

INSTANTIATE_SLICE_SCATTER_AT("slice_scatter_at_f32", float)
INSTANTIATE_SLICE_SCATTER_AT("slice_scatter_at_bf16", bf16_t)
