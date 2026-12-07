use std::array;

use objc2_metal::MTLSize;
use tracing::error;

use crate::backends::metal::error::{
    MetalError,
    invalid_operation,
};
use crate::nn::primitive::{
    Op,
    ReduceOp,
};
use crate::nn::{
    Layout,
    MAX_RANK,
    Shape,
};

pub const MATMUL_TILE: usize = 16;
// Single-row matmul: each threadgroup holds GEMV_SIMDGROUPS simdgroups of
// GEMV_SIMD_WIDTH lanes, each simdgroup computes GEMV_COLS outputs, and each
// lane loads GEMV_VECTOR consecutive elements at a time.
pub const GEMV_SIMD_WIDTH: usize = 32;
pub const GEMV_SIMDGROUPS: usize = 8;
pub const GEMV_COLS: usize = 4;
pub const GEMV_VECTOR: usize = 8;
// Multi-row matmul: each threadgroup of GEMM_THREADS threads (four simdgroups)
// computes a GEMM_TILE x GEMM_TILE output tile, GEMM_BK elements of k at a
// time. Below GEMM_MIN_ROWS rows, most of each tile would be padding.
pub const GEMM_TILE: usize = 64;
pub const GEMM_BK: usize = 16;
pub const GEMM_THREADS: usize = 128;
pub const GEMM_MIN_ROWS: usize = 16;

#[repr(C)]
pub struct StridedArgs {
    count: u32,
    ndim: u32,
    dims: [u32; MAX_RANK],
    strides: [u32; MAX_RANK],
    offset: u32,
}

#[repr(C)]
pub struct SliceScatterArgs {
    window: StridedArgs,
    dim_stride: u32,
    last_position: u32,
    position_offset: u32,
}

#[repr(C)]
pub struct ReduceArgs {
    rows: StridedArgs,
    dim_size: u32,
    dim_stride: u32,
}

#[repr(C)]
struct MatmulOperand {
    offset: u32,
    row_stride: u32,
    col_stride: u32,
    batch_strides: [u32; MAX_RANK],
}

#[repr(C)]
pub struct MatmulArgs {
    m: u32,
    n: u32,
    k: u32,
    batch_ndim: u32,
    batch_dims: [u32; MAX_RANK],
    lhs: MatmulOperand,
    rhs: MatmulOperand,
}

pub struct MatmulDispatch {
    pub args: MatmulArgs,
    pub grid: MTLSize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatrixLayout {
    offset: usize,
    row_stride: usize,
    col_stride: usize,
    batch_strides: [usize; MAX_RANK],
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatmulGeometry {
    batch: Shape,
    pub m: usize,
    pub k: usize,
    pub n: usize,
    pub lhs: MatrixLayout,
    pub rhs: MatrixLayout,
}

#[repr(C)]
pub struct IndexSelectArgs {
    count: u32,
    rows: u32,
    cols: u32,
    table_offset: u32,
    table_row_stride: u32,
    table_col_stride: u32,
    indices: StridedArgs,
}

impl StridedArgs {
    pub fn new(layout: &Layout) -> Result<Self, MetalError> {
        Self::with_shape(layout, layout.shape())
    }

    fn with_shape(
        layout: &Layout,
        shape: &Shape,
    ) -> Result<Self, MetalError> {
        Ok(Self {
            count: index_u32(shape.numel())?,
            ndim: index_u32(shape.ndim())?,
            dims: padded_u32(shape.dims())?,
            strides: padded_u32(layout.strides())?,
            offset: index_u32(layout.storage_offset())?,
        })
    }

    pub fn window(
        target: &Layout,
        shape: &Shape,
        offset: usize,
    ) -> Result<Self, MetalError> {
        Ok(Self {
            offset: index_u32(offset)?,
            ..Self::with_shape(target, shape)?
        })
    }
}

impl SliceScatterArgs {
    // The window starts at position zero of `dim`; the kernel adds the
    // position read on the device times the stride of `dim`.
    pub fn new(
        target: &Layout,
        src: &Shape,
        dim: usize,
        position: &Layout,
    ) -> Result<Self, MetalError> {
        let op = Op::SliceScatter {
            dim,
        };
        let dim_stride = *target
            .strides()
            .get(dim)
            .ok_or_else(|| invalid_operation(op))?;
        let last_position = target
            .shape()
            .dims()
            .get(dim)
            .zip(src.dims().get(dim))
            .and_then(|(target_size, src_size)| target_size.checked_sub(*src_size))
            .ok_or_else(|| invalid_operation(op))?;
        Ok(Self {
            window: StridedArgs::window(target, src, target.storage_offset())?,
            dim_stride: index_u32(dim_stride)?,
            last_position: index_u32(last_position)?,
            position_offset: index_u32(position.storage_offset())?,
        })
    }
}

impl IndexSelectArgs {
    pub fn new(
        table: &Layout,
        indices: &Layout,
        output: &Shape,
    ) -> Result<Self, MetalError> {
        let (&[rows, cols], &[row_stride, col_stride]) = (table.shape().dims(), table.strides())
        else {
            return Err(invalid_operation(Op::IndexSelect {
                dim: 0,
            }));
        };
        Ok(Self {
            count: index_u32(output.numel())?,
            rows: index_u32(rows)?,
            cols: index_u32(cols)?,
            table_offset: index_u32(table.storage_offset())?,
            table_row_stride: index_u32(row_stride)?,
            table_col_stride: index_u32(col_stride)?,
            indices: StridedArgs::new(indices)?,
        })
    }
}

impl ReduceArgs {
    pub fn new(
        input: &Layout,
        output: &Shape,
        dim: usize,
    ) -> Result<Self, MetalError> {
        let (Some(&dim_size), Some(&dim_stride)) =
            (input.shape().dims().get(dim), input.strides().get(dim))
        else {
            return Err(invalid_operation(Op::Reduce {
                op: ReduceOp::Sum,
                dim,
            }));
        };
        Ok(Self {
            rows: StridedArgs::with_shape(input, output)?,
            dim_size: index_u32(dim_size)?,
            dim_stride: index_u32(dim_stride)?,
        })
    }
}

impl MatrixLayout {
    fn of(layout: &Layout) -> Option<Self> {
        let (batch_strides, [row_stride, col_stride]) = layout.strides().split_last_chunk::<2>()?;
        Some(Self {
            offset: layout.storage_offset(),
            row_stride: *row_stride,
            col_stride: *col_stride,
            batch_strides: padded(batch_strides),
        })
    }
}

impl MatmulGeometry {
    pub fn of(
        lhs: &Layout,
        rhs: &Layout,
    ) -> Option<Self> {
        let (batch, &[m, k]) = lhs.shape().dims().split_last_chunk::<2>()?;
        let &[_, n] = rhs.shape().dims().split_last_chunk::<2>()?.1;
        Some(Self {
            batch: Shape::try_from(batch).ok()?,
            m,
            k,
            n,
            lhs: MatrixLayout::of(lhs)?,
            rhs: MatrixLayout::of(rhs)?,
        })
    }

    pub fn profile_key(&self) -> String {
        format!(
            "matmul b{} m{} k{} n{}",
            self.batch.numel(),
            self.m,
            self.k,
            self.n
        )
    }
}

impl MatmulOperand {
    fn new(matrix: &MatrixLayout) -> Result<Self, MetalError> {
        Ok(Self {
            offset: index_u32(matrix.offset)?,
            row_stride: index_u32(matrix.row_stride)?,
            col_stride: index_u32(matrix.col_stride)?,
            batch_strides: padded_u32(&matrix.batch_strides)?,
        })
    }
}

impl MatmulDispatch {
    pub fn new(geometry: &MatmulGeometry) -> Result<Self, MetalError> {
        let batch_dims = geometry.batch.dims();
        let args = MatmulArgs {
            m: index_u32(geometry.m)?,
            n: index_u32(geometry.n)?,
            k: index_u32(geometry.k)?,
            batch_ndim: index_u32(batch_dims.len())?,
            batch_dims: padded_u32(batch_dims)?,
            lhs: MatmulOperand::new(&geometry.lhs)?,
            rhs: MatmulOperand::new(&geometry.rhs)?,
        };
        let grid = MTLSize {
            width: geometry.n.div_ceil(MATMUL_TILE),
            height: geometry.m.div_ceil(MATMUL_TILE),
            depth: geometry.batch.numel(),
        };
        Ok(Self {
            args,
            grid,
        })
    }

    pub fn gemm(geometry: &MatmulGeometry) -> Result<Self, MetalError> {
        Ok(Self {
            grid: MTLSize {
                width: geometry.n.div_ceil(GEMM_TILE),
                height: geometry.m.div_ceil(GEMM_TILE),
                depth: geometry.batch.numel(),
            },
            ..Self::new(geometry)?
        })
    }

    pub fn gemv(geometry: &MatmulGeometry) -> Result<Self, MetalError> {
        Ok(Self {
            grid: MTLSize {
                width: geometry
                    .n
                    .div_ceil(GEMV_SIMDGROUPS.saturating_mul(GEMV_COLS)),
                height: 1,
                depth: geometry.batch.numel(),
            },
            ..Self::new(geometry)?
        })
    }
}

/// The GEMV kernel reads one row of `lhs` and each column of `rhs` as runs of
/// `GEMV_VECTOR` consecutive elements, so both must be contiguous along `k`
/// and every run must start at a multiple of `GEMV_VECTOR` elements.
pub fn is_gemv_ready(geometry: &MatmulGeometry) -> bool {
    geometry.m == 1 && is_k_vector_ready(geometry)
}

/// Both operands can be read as aligned runs of `GEMV_VECTOR` consecutive
/// elements along `k`, in every row of `lhs` and every column of `rhs`.
pub fn is_k_vector_ready(geometry: &MatmulGeometry) -> bool {
    let is_aligned = |value: usize| value.is_multiple_of(GEMV_VECTOR);
    let lhs = &geometry.lhs;
    let rhs = &geometry.rhs;
    geometry.k > 0
        && is_aligned(geometry.k)
        && (geometry.m == 1 || is_aligned(lhs.row_stride))
        && lhs.col_stride == 1
        && rhs.row_stride == 1
        && is_aligned(lhs.offset)
        && is_aligned(rhs.offset)
        && is_aligned(rhs.col_stride)
        && lhs.batch_strides.iter().copied().all(is_aligned)
        && rhs.batch_strides.iter().copied().all(is_aligned)
}

/// The GEMM kernel reads operands through their strides, so only the row
/// count matters.
pub fn is_gemm_ready(geometry: &MatmulGeometry) -> bool { geometry.m >= GEMM_MIN_ROWS }

pub fn is_matmul_ready(
    matrix: &MatrixLayout,
    rows: usize,
    cols: usize,
) -> bool {
    let is_row_major = matrix.col_stride == 1 || cols == 1;
    let is_transposed = matrix.row_stride == 1 || rows == 1;
    is_row_major || is_transposed
}

pub fn slice_offset(
    layout: &Layout,
    dim: usize,
    start: Option<usize>,
) -> Option<usize> {
    start?
        .checked_mul(*layout.strides().get(dim)?)?
        .checked_add(layout.storage_offset())
}

fn padded(values: &[usize]) -> [usize; MAX_RANK] {
    array::from_fn(|index| values.get(index).copied().unwrap_or(0))
}

fn index_u32(value: usize) -> Result<u32, MetalError> {
    u32::try_from(value).map_err(|_| {
        error!(
            message = "Value does not fit in a 32-bit kernel index.",
            value
        );
        MetalError::KernelIndexTooLarge
    })
}

fn padded_u32(values: &[usize]) -> Result<[u32; MAX_RANK], MetalError> {
    values
        .iter()
        .zip(0..MAX_RANK)
        .try_fold([0_u32; MAX_RANK], |mut padded, (&value, dim)| {
            if let Some(slot) = padded.get_mut(dim) {
                *slot = index_u32(value)?;
            }
            Ok(padded)
        })
}

#[cfg(test)]
mod tests {
    use crate::backends::metal::args::{
        MatmulGeometry,
        MatrixLayout,
        is_gemm_ready,
        is_gemv_ready,
        slice_offset,
    };
    use crate::nn::{
        Layout,
        Shape,
    };

    #[test]
    fn matmul_profile_key_names_batch_and_matrix_dims() {
        assert_eq!(
            [
                (vec![1, 3072], vec![3072, 8192]),
                (vec![1, 1, 3072], vec![1, 3072, 128_256]),
            ]
            .map(|(lhs, rhs)| {
                MatmulGeometry::of(
                    &Layout::contiguous(Shape::try_from(lhs.as_slice()).expect("valid shape")),
                    &Layout::contiguous(Shape::try_from(rhs.as_slice()).expect("valid shape")),
                )
                .map(|geometry| geometry.profile_key())
            }),
            [
                Some("matmul b1 m1 k3072 n8192".to_owned()),
                Some("matmul b1 m1 k3072 n128256".to_owned()),
            ],
            "a 2D matmul has one batch"
        );
        assert_eq!(
            MatmulGeometry::of(
                &Layout::contiguous(Shape::try_from([8, 3, 1, 128]).expect("valid shape")),
                &Layout::contiguous(Shape::try_from([8, 3, 128, 512]).expect("valid shape")),
            )
            .map(|geometry| geometry.profile_key()),
            Some("matmul b24 m1 k128 n512".to_owned()),
            "batch dims are multiplied"
        );
    }

    #[test]
    fn gemm_needs_at_least_sixteen_rows() {
        assert_eq!(
            [1, 15, 16, 512].map(|m| {
                MatmulGeometry::of(
                    &Layout::contiguous(Shape::try_from([m, 3]).expect("valid shape")),
                    &Layout::contiguous(Shape::try_from([3, 5]).expect("valid shape")),
                )
                .map(|geometry| is_gemm_ready(&geometry))
            }),
            [Some(false), Some(false), Some(true), Some(true)],
            "1 and 15 rows use another kernel, 16 and 512 rows the GEMM"
        );
    }

    #[test]
    fn gemv_needs_one_row_and_aligned_runs_contiguous_along_k() {
        let layout =
            |dims: &[usize]| Layout::contiguous(Shape::try_from(dims).expect("valid shape"));
        let transposed = |dims: &[usize]| layout(dims).permute(&[1, 0]).expect("valid permutation");
        struct LhsRhsExpectedCase {
            name: &'static str,
            lhs: Layout,
            rhs: Layout,
            expected: bool,
        }
        [
            LhsRhsExpectedCase {
                name: "x . W^T with k a multiple of 8",
                lhs: layout(&[1, 16]),
                rhs: transposed(&[5, 16]),
                expected: true,
            },
            LhsRhsExpectedCase {
                name: "two rows",
                lhs: layout(&[2, 16]),
                rhs: transposed(&[5, 16]),
                expected: false,
            },
            LhsRhsExpectedCase {
                name: "k not a multiple of 8",
                lhs: layout(&[1, 12]),
                rhs: transposed(&[5, 12]),
                expected: false,
            },
            LhsRhsExpectedCase {
                name: "row-major rhs, strided along k",
                lhs: layout(&[1, 16]),
                rhs: layout(&[16, 5]),
                expected: false,
            },
            LhsRhsExpectedCase {
                name: "lhs starting off a multiple of 8",
                lhs: layout(&[1, 20]).narrow(1, 4, 16).expect("valid narrow"),
                rhs: transposed(&[5, 16]),
                expected: false,
            },
            LhsRhsExpectedCase {
                name: "rhs columns narrowed along k",
                lhs: layout(&[1, 16]),
                rhs: transposed(&[5, 24]).narrow(0, 0, 16).expect("valid narrow"),
                expected: true,
            },
            LhsRhsExpectedCase {
                name: "lhs strided along k",
                lhs: layout(&[16, 2])
                    .narrow(1, 0, 1)
                    .and_then(|column| column.permute(&[1, 0]))
                    .expect("valid views"),
                rhs: transposed(&[5, 16]),
                expected: false,
            },
        ]
        .into_iter()
        .for_each(
            |LhsRhsExpectedCase {
                 name,
                 lhs,
                 rhs,
                 expected,
             }| {
                assert_eq!(
                    MatmulGeometry::of(&lhs, &rhs).map(|geometry| is_gemv_ready(&geometry)),
                    Some(expected),
                    "{name}"
                );
            },
        );
    }

    #[test]
    fn matmul_geometry_reads_dims_and_operand_strides() {
        let geometry = MatmulGeometry::of(
            &Layout::contiguous(Shape::try_from([5, 2, 3]).expect("valid shape")),
            &Layout::contiguous(Shape::try_from([5, 3, 4]).expect("valid shape")),
        );
        assert_eq!(
            geometry,
            Some(MatmulGeometry {
                batch: Shape::try_from([5]).expect("valid shape"),
                m: 2,
                k: 3,
                n: 4,
                lhs: MatrixLayout {
                    offset: 0,
                    row_stride: 3,
                    col_stride: 1,
                    batch_strides: [6, 0, 0, 0],
                },
                rhs: MatrixLayout {
                    offset: 0,
                    row_stride: 4,
                    col_stride: 1,
                    batch_strides: [12, 0, 0, 0],
                },
            }),
            "batch, matrix dims and operand strides"
        );
    }

    #[test]
    fn matmul_geometry_reads_transposed_operand_strides() {
        let rhs = Layout::contiguous(Shape::try_from([4, 3]).expect("valid shape"))
            .permute(&[1, 0])
            .expect("valid permutation");
        assert_eq!(
            MatmulGeometry::of(
                &Layout::contiguous(Shape::try_from([2, 3]).expect("valid shape")),
                &rhs,
            )
            .map(|geometry| geometry.rhs),
            Some(MatrixLayout {
                offset: 0,
                row_stride: 1,
                col_stride: 3,
                batch_strides: [0, 0, 0, 0],
            }),
            "the transposed rhs walks rows with stride 1"
        );
    }

    #[test]
    fn slice_offset_adds_start_times_stride_to_the_layout_offset() {
        let target = Layout::contiguous(Shape::try_from([2, 8, 4]).expect("valid shape"))
            .narrow(0, 1, 1)
            .expect("valid narrow");
        let cat_output = Layout::contiguous(Shape::try_from([2, 8, 4]).expect("valid shape"));
        assert_eq!(
            [
                slice_offset(&target, 1, Some(3)),
                slice_offset(&cat_output, 1, Some(3)),
                slice_offset(&target, 3, Some(0)),
                slice_offset(&target, 1, Some(usize::MAX)),
            ],
            [Some(44), Some(12), None, None],
            "offset 32 plus 3 times 4, then 3 times 4, then a missing dim, then an overflow"
        );
    }
}
