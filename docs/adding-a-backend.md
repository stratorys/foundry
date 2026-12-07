# Adding a backend

A backend runs Foundry's primitives on one type of hardware. The rest of the code (`nn/`,
`models/`, `generate/`, `bench/`, `eval/` and the CLI) is generic over `D: Device`. It does not
change when you add a backend.

The Metal backend in `src/backends/metal/` is the reference. Read it next to this guide.

## 1. Files to change

For a backend called `<name>`, you change three places:

| Place | Change |
|---|---|
| `src/backends/<name>/` | New module: the device type, its storage type, its error type, its kernels and their tests. |
| `Cargo.toml` | A feature `<name>` that enables the backend's dependencies. Add each dependency with `cargo add --optional`, with `default-features = false` and only the features you need. Use a `[target.'cfg(...)'.dependencies]` table if the backend works only on some platforms. |
| `src/backends/mod.rs` | The module, a `Backend` variant, an entry in `COMPILED`, an arm in `Backend::name`, an arm in `run_on` and an `open_<name>` function. |

No other file names a backend. The CLI finds it by name with `--device <name>`. Without
`--device`, it uses the first entry of `COMPILED`.

In `src/backends/mod.rs`, copy what Metal does. Put every new item behind the same `cfg`:

```rust
#[cfg(all(feature = "<name>", <platform>))]
pub mod <name>;

// Backend:      #[cfg(...)] <Name>,
// COMPILED:     #[cfg(...)] Backend::<Name>,
// Backend::name: #[cfg(...)] Self::<Name> => "<name>",
// run_on:       #[cfg(...)] Backend::<Name> => task.run(backend, open_<name>),

#[cfg(all(feature = "<name>", <platform>))]
fn open_<name>(profile: Option<ProfileMode>) -> Result<<name>::<Name>Device, BackendError> {
    // Create the device. Use profiling when `profile` is `Some`.
    // On failure, log the cause and return `BackendError::Open`.
}
```

Also add a test like `metal_is_compiled_in_with_its_feature`: with the feature on, `"<name>"`
parses to the new variant.

`cargo build --no-default-features` must still build. In that case Foundry starts and says that no
backend is compiled in.

## 2. The `Device` trait

The trait is in `src/nn/primitive.rs`.

| Item | What to implement |
|---|---|
| `type Storage` | Owns one buffer on the device. `Tensor` shares it with `Rc`. Only `run_in_place` writes to an existing buffer. |
| `type Error` | Your error type. It implements `std::error::Error + 'static`. |
| `device_name` | The hardware name, for example `Apple M4 Pro`. Reports store it. |
| `storage_from_bytes` | Copy little-endian bytes into a new buffer. |
| `zeros` | A new buffer of `nbytes` zero bytes. |
| `storage_to_bytes` | Wait for the work that writes the input, then return its bytes, from its layout offset. Return an error if the input is not contiguous. |
| `run` | Compute one primitive into a new contiguous, row-major buffer. |
| `run_in_place` | Compute one primitive into an existing buffer. Only `SliceScatter` uses it. |
| `synchronize` | Wait until all queued work is done. |
| `max_memory_allocated` | Highest allocated bytes since the device was created, or `None`. |
| `reset_run_memory_peak` | Wait for queued work, then start a new peak. Buffers still allocated stay in the count. If you do not track memory, return `Ok(())`. |
| `run_memory_peak` | Highest allocated bytes since the last reset, or `None`. |
| `take_profile` | Profile counters since the last call, then reset them. `None` if the device has no profiling. |

If you cannot measure something, return `None`. Do not return an estimate. Reports then show
`null`.

Profiling is optional. If you add it, use `DeviceProfile` from `src/nn/profile.rs`: count each
dispatch with its kernel key, and each allocation. Then pass the time intervals when the device was
running work to `DeviceProfile::with_device_intervals`. It computes `device_busy_ns`. When one
submission ran only one kernel, it also adds the time to that kernel's `device_ns`. With
`ProfileMode::Kernels`, submit one kernel at a time. With `ProfileMode::Steps`, keep the normal
execution.

Three rules keep the compiled graph possible:

- The trait shows no backend detail: no command buffers, streams, threadgroups or unified memory.
- A forward pass never reads device memory on the host.
- Work can stay queued until `storage_to_bytes` or `synchronize`.

## 3. Primitives

Implement every `Op` of `src/nn/primitive.rs`. `Tensor` checks shapes and dtypes with
`primitive::output` before it calls the device. Still, for a case you do not support, return an
error. Never panic.

Each input is an `Operand`: a storage, a `Layout` (shape, strides in elements, offset) and a dtype.
Inputs can be views with any strides: zero strides from `expand`, swapped dims from `permute`, an
offset from `narrow`. You can read strided inputs directly or copy them to a contiguous buffer
first. The result must be the same.

| `Op` | Inputs | Output |
|---|---|---|
| `Unary(Neg, Exp, Sqrt, Reciprocal)` | one float tensor | Same shape and dtype: `-x`, `e^x`, `sqrt(x)`, `1/x`. |
| `Binary(Add, Sub, Mul, Div)` | two float tensors | `Tensor` expands both inputs to the output shape before the call. |
| `Reduce { Sum, dim }`, `Reduce { Amax, dim }` | one float tensor | Same rank, with `dim` of size 1. The sum over an empty dim is 0. |
| `Reduce { Argmax, dim }` | one float tensor | `U32` indices. If two values are equal, the first index wins. |
| `Matmul` | two float tensors | `[..., m, k] x [..., k, n] -> [..., m, n]`. Batch dims are equal. Each operand can be row-major, transposed or strided. Accumulate in f32. |
| `Copy` | one tensor, any dtype | The same values, contiguous. |
| `ToDtype(dtype)` | one float tensor | Converted to the target float dtype. f32 to bf16 rounds to nearest even. NaN stays NaN. |
| `IndexSelect { dim: 0 }` | a 2D float table, 1D `U32` indices | One table row per index. An index out of the table gives a row of zeros. |
| `Cat { dim }` | two tensors, same dtype | Both inputs joined along `dim`. One input can be empty. |
| `SliceScatter { dim, start }` | a contiguous target, a source | In place: the source is written into the target from `start` along `dim`. Other values do not change. |

Dtypes are `F32`, `BF16` and `U32` (only for indices). A bf16 value is the upper 16 bits of an
f32. Compute bf16 in f32. A shape has at most 4 dims and at most `i32::MAX` elements, so 32-bit
indices are enough in kernels.

An empty output is a buffer of 0 bytes. No kernel needs to run.

### Faster kernels for some cases

One primitive can use several kernels, chosen by shape and layout, if the result is the same. For
example, Metal uses `matmul_gemv` when `m = 1` and both operands are contiguous and aligned along
`k`, and the tiled `matmul` kernel in other cases. See `is_gemv_ready` in
`src/backends/metal/args.rs`. These kernels are optional. Start with one simple kernel per
primitive, then add faster ones where `foundry bench` shows the time goes.

## 4. Kernel tests

Put the tests in a `#[cfg(test)]` module of the backend. They run on the real device, with small
inputs and expected values written by hand. Use the Metal tests in `src/backends/metal/mod.rs` as
the list to copy. For each primitive, test:

- both float dtypes: f32 results within `1e-5` relative, bf16 results (cast to f32) within `1e-2`
  relative;
- strided inputs: permuted, narrowed and expanded;
- empty inputs and outputs;
- the special cases from the table: argmax ties, indices out of the table, bf16 rounding, matmul
  with transposed operands and with batches;
- each faster kernel, plus a test of the rule that selects it;
- errors: `storage_to_bytes` on a non-contiguous input, storage from another device;
- profiling counts and memory peaks, if you support them.

## 5. Validation

Run the repository checks (formatting, clippy, tests) three times: with the default features, with
`--no-default-features`, and with your feature on.

Then, on the target machine, create the reference files as described in
`tools/reference/README.md`, and run:

```sh
./target/release/foundry eval --device <name> --model meta-llama/Llama-3.2-3B-Instruct --reference /tmp/llama-3.2-3B-transformers --reference /tmp/llama-3.2-3B-mlx --out "$OUT"

./target/release/foundry bench --device <name> --model meta-llama/Llama-3.2-3B-Instruct --prompt-tokens 512 --new-tokens 128 --timing-scope generation --seed 0 --warmup-runs 1 --runs 10 --out "$OUT"
```

`eval` must pass with the same references as Metal.

`bench` writes the backend name in `metadata.device`. `foundry bench-compare` compares only reports
from the same device. So your first run is the baseline of your backend: commit it under
`benchmarks/<timestamp>-<model>-<name>/`. Then compare it with other engines on the same machine
(sections 5 and 6 of `tools/reference/README.md`).

If you had to change a file that this guide does not list, report it. It means the guide or the
trait is missing something.
