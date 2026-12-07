# Reference fixtures and benchmarks

Generate reference outputs with transformers and MLX, check Foundry against them, then measure
Foundry's speed and memory use. All three engines run on GPU with the same bf16 model weights.

## Requirements

- macOS on Apple Silicon.
- Rust nightly and [uv](https://docs.astral.sh/uv/).
- `meta-llama/Llama-3.2-3B-Instruct` already in the Hugging Face cache. These commands do not
  download model weights. Each Python script pins its dependencies.

Run all commands from the repository root, in the same terminal, one at a time.
Continue only when the previous command succeeds.

## 1. Generate the references

The scripts use the eight prompts in `prompts.txt`, generate up to 32 tokens per prompt, and
record the top 5 token probabilities at each step. Their output files are called fixtures.
Transformers selects CUDA when available, otherwise MPS. MLX requires a Metal GPU. Both scripts
fail if their GPU backend is unavailable; inference never falls back to the CPU. Host transfers
are used to read results and write fixture files.

```sh
export HF_HUB_OFFLINE=1

uv run --script tools/reference/transformers_fixtures.py --model meta-llama/Llama-3.2-3B-Instruct --max-tokens 32 --top-k 5 --out /tmp/llama-3.2-3B-transformers

uv run --script tools/reference/mlx_fixtures.py --model meta-llama/Llama-3.2-3B-Instruct --max-tokens 32 --top-k 5 --out /tmp/llama-3.2-3B-mlx
```

Fixtures stay in `/tmp`. Generate them again if they are removed or the cached model changes.

## 2. Build and choose a results directory

```sh
cargo +nightly build --release --locked

export TIMESTAMP="$(date -u +%Y%m%dT%H%M%SZ)"
export OUT="benchmarks/${TIMESTAMP}-llama-3.2-3b-metal"
mkdir -p benchmarks
mkdir "$OUT"
echo "$OUT"
```

The UTC timestamp is generated once for both reports. For example, the directory may be
`benchmarks/20261017T094813Z-llama-3.2-3b-metal/`. Stop if `mkdir` reports that it already exists.
For another run, export a new timestamp and output directory.

## 3. Evaluate, then benchmark

Keep the same `OUT` value for these two commands. Run the benchmark only if the evaluation
succeeds. Keep the machine on power and avoid other heavy workloads while measuring.

```sh
./target/release/foundry eval --model meta-llama/Llama-3.2-3B-Instruct --reference /tmp/llama-3.2-3B-transformers --reference /tmp/llama-3.2-3B-mlx --out "$OUT"

./target/release/foundry bench --model meta-llama/Llama-3.2-3B-Instruct --prompt-tokens 512 --new-tokens 128 --timing-scope generation --depth 0 --batch-size 1 --seed 0 --warmup-runs 1 --warmup-ms 0 --runs 10 --out "$OUT"
```

The benchmark uses random token IDs with a fixed seed: 512 prompt tokens, exactly 128 new tokens (127 decode steps),
batch size 1 and no initial cache depth. It ignores EOS, runs one warmup, then measures ten runs.

Results are written to `$OUT`:

| File | Contents |
|---|---|
| `eval.json` | Module and generation comparisons against transformers and MLX. |
| `report.json` | Configuration, token IDs, raw timings, common metrics, peak Metal memory and source commit. |

## 4. Check for a regression

Compare the new report with the latest committed baseline measured with the same command:

```sh
./target/release/foundry bench-compare --baseline benchmarks/<baseline>/report.json --current "$OUT/report.json" --max-regression 5
```

The reports must have the same model, device, device name and `config`; otherwise the command
fails without comparing. It prints one row per metric to stdout:

| Metric | Verdict |
|---|---|
| `prompt_tokens_per_s.p50` | `regression` if it drops by more than `--max-regression` percent of the baseline, otherwise `pass`. |
| `decode_tokens_per_s.p50` | Same rule. |
| `peak_memory_bytes` | `info`: the change is reported without threshold. |

The p50 is the median of per-run rates (see below). A metric that is `null` in either report,
or whose baseline is zero, is `not comparable` and does not fail. The threshold defaults to
5 % and must be in [0, 100). The command exits with an error when any throughput regresses.
Reports written before the `metrics.*_tokens_per_s` fields existed, such as
`benchmarks/20261018T165910Z-llama-3.2-3b-metal/report.json`, are rejected.

## 5. Compare with MLX and llama.cpp

Both engines run the scenario of the Foundry report written in step 3, on the same machine.
Run them one at a time, after Foundry, with no other heavy workload.

MLX reads the model, prompt IDs, new token count, warmup and run counts from the Foundry report,
so the prompt is the same token for token:

```sh
HF_HUB_OFFLINE=1 uv run --script tools/reference/mlx_bench.py --report "$OUT/report.json" --out "$OUT"
```

llama.cpp needs `llama-bench` at commit `1579b0254` (Homebrew `llama.cpp` 1.1.1; the script
checks it) and the BF16 GGUF of the same model, downloaded once:

```sh
brew install llama.cpp
uvx --from huggingface-hub==1.30.0 hf download unsloth/Llama-3.2-3B-Instruct-GGUF Llama-3.2-3B-Instruct-BF16.gguf --revision e7d0997e49c9cb00d88b4c1a6a16aa894b0bbc31
```

The download prints the path of the GGUF file. Pass it to the script:

```sh
tools/reference/llama_cpp_bench.sh /path/to/Llama-3.2-3B-Instruct-BF16.gguf "$OUT"
```

The script runs 512-token prompt and 128-token generation tests at depths 0 and 512, ten
repetitions each, and writes the raw `llama-bench -o json` output. It supports only the 512/128
synthetic scenario.

Then compare all engines with the current report:

```sh
./target/release/foundry bench-compare --baseline benchmarks/<baseline>/report.json --current "$OUT/report.json" --mlx "$OUT/mlx.json" --llama-cpp "$OUT/llama_cpp.json"
```

After the regression table, one row per engine gives its median prompt and decode rates, the
Foundry median divided by the engine median (`foundry/engine`, above 1 when Foundry is faster),
and the engine's peak memory when it reports one. The engine results must follow the current
report's scenario: batch 1, depth 0, a prompt and at least two new tokens; MLX must also have
the same model, prompt IDs and new token count. Otherwise the command fails.

Measurement boundaries:

| Engine | Prompt rate | Decode rate | Peak memory |
|---|---|---|---|
| Foundry (`generation` scope) | Prompt tokens / prompt step, including greedy selection and readback of the first token. | Decode steps / sum of decode steps, each including selection and readback. | Metal allocations, including weights. |
| MLX (`mlx_bench.py`) | Prompt tokens / time from the call of `generate_step` to the first token on the host. | (new tokens - 1) / time from the first to the last token on the host. `generate_step` overlaps each step with the next one and computes one step past the last token. | `mx.get_peak_memory()`, reset before each run, including weights. |
| llama.cpp (`llama-bench`) | Median of `samples_ts` of the prompt test at depth 0. | Median of `samples_ts` of the 128-token generation test at depth 512, the contexts of Foundry's decode steps. Sampling and readback are excluded. | Not reported. |
| llama.cpp (`llama-server`, section 6) | Prompt tokens / `timings.prompt_ms`, the prompt evaluation. | (new tokens - 1) / `timings.predicted_ms`, from the first sampled token to the last one. | Not reported. |

The rates of every engine are medians of per-run rates, like Foundry's p50.

## 6. Chat scenario

The chat scenario replaces the random prompt with a user message rendered with the model's chat
template, as `foundry generate` does, and today's UTC date. Foundry decodes greedily and ignores
EOS, so every engine produces exactly `--new-tokens` tokens. Use a new results directory:

```sh
./target/release/foundry bench --model meta-llama/Llama-3.2-3B-Instruct --prompt "Explain why the sky is blue." --new-tokens 128 --timing-scope generation --warmup-runs 1 --warmup-ms 0 --runs 10 --out "$OUT"
```

`--prompt` replaces `--prompt-tokens`; `--system` adds a system message. The report records
`"prompt_source": "chat"` in `config`, the rendered prompt IDs in `prompt_ids`, and the prompt
token count in `config.prompt_token_count`. Reports of the random scenario omit `prompt_source`.

MLX and llama-server read the prompt IDs from the report, so all engines process the same tokens:

```sh
HF_HUB_OFFLINE=1 uv run --script tools/reference/mlx_bench.py --report "$OUT/report.json" --out "$OUT"

uv run --script tools/reference/llama_server_bench.py --report "$OUT/report.json" --gguf /path/to/Llama-3.2-3B-Instruct-BF16.gguf --out "$OUT"

./target/release/foundry bench-compare --baseline benchmarks/<chat baseline>/report.json --current "$OUT/report.json" --mlx "$OUT/mlx.json" --llama-server "$OUT/llama_server.json"
```

`llama_server_bench.py` checks that `llama-server` is at commit `1579b0254`, starts it on
`127.0.0.1:8089` (`--port` to change it) with one slot and a context of prompt plus new tokens,
and sends the prompt IDs to `/completion` with `temperature` 0, `ignore_eos` and no prompt cache.
It fails unless the server reports exactly the prompt and new token counts, and records the
generated IDs of each run in `llama_server.json`. `llama-bench` cannot take prompt IDs, so
`--llama-cpp` applies only to the synthetic scenario.

The template date changes the prompt IDs from one day to the next, but not their count with
Llama 3.2's date format, so `bench-compare` still compares chat reports of different days.

## Common metrics

All measurements in `report.json` come from Foundry. One `metrics` object contains the
statistics and throughputs, alongside configuration, input IDs, generated IDs and ordered raw
timings. There are no per-engine groups or compatibility formats.

Each latency/throughput summary contains `count`, `mean`, sample `stdev` and `variance`, `min`, `max` and interpolated
`p10`, `p25`, `p50`, `p75`, `p90`, `p99`. Throughputs are summarized across per-run rates, rather
than computed as the inverse of the mean latency. A metric without applicable samples is
`null`; a zero duration never produces an infinite rate. Ten runs give an initial dispersion,
not a reliable tail-latency estimate.

For each run let **P** be prompt tokens across the batch, **D** be the number of decode steps
times batch size, **O** be the actual number of output IDs across the batch, **Tp** be the prompt
step duration, **Td** be the sum of all decode step durations, **T = Tp + Td**, and **G** be
full generation wall time. Rates below use seconds; stored latency values use nanoseconds.

| Field under `metrics` | Definition |
|---|---|
| `prompt_step_ns` | Prompt forward or host step, according to `config.timing_scope`. |
| `decode_step_ns` | Secondary distribution of all decode step durations, mixing contexts. |
| `decode_by_position` | Step and ITL summaries across repetitions at each identical position and context. |
| `inter_token_ns` | Distribution of host availability intervals after the first token; generation scope only. |
| `tpot_ns` | Distribution of per-run `(generation_ns - first_token_ns) / (N - 1)`; generation scope and N > 1 only. |
| `step_sum_ns` | Per-run sum of the prompt and every decode step. |
| `prompt_tokens_per_s` | P / Tp; unavailable without a prompt. |
| `decode_tokens_per_s` | D / Td; unavailable without decode steps. |
| `first_token_ns` | Decoder creation through the first token available on the host; generation scope only. |
| `generation_ns` | Decoder creation through the final host token, excluding teardown; generation scope only. |
| `output_tokens_per_s` | O / G; unavailable in forward scope or without output tokens. |
| `total_tokens_per_s` | (P + O) / G, counting input and output tokens; generation scope only. |
| `processed_tokens_per_s` | (P + D) / T, counting input tokens passed through timed forwards. |
| `decode_dispatch_count` | Dispatch count per decode step; profiling only. |
| `decode_allocation_count` | Buffer allocation count per decode step; profiling only. |
| `decode_allocated_bytes` | Sum of requested buffer bytes per decode step; profiling only. |
| `decode_device_busy_ns` | Union of device execution intervals per decode step, in nanoseconds; profiling only. |
| `decode_device_idle_ns` | Per-step `step_ns - device_busy_ns`; profiling only. |
| `decode_kernel_device_ns` | Map of kernel keys to per-step device time summaries, in nanoseconds; `kernels` mode only. |

Choose `--timing-scope generation` (default) or `--timing-scope forward`. Run them in separate
invocations and output directories so synchronization used to isolate forwards does not
perturb the generation pass. Both retain host wall times, not device-only times.

- **Generation:** step timers include CPU input preparation, allocations, encoding, device work,
  greedy selection and token readback. `first_token_ns` and `generation_ns` additionally
  include decoder/KV initialization, any initial cache depth and orchestration. Input drawing,
  result-array preparation, model loading, report writing and decoder teardown are excluded.
  Pending device work is synchronized before the decoder-creation clock starts.
- **Forward:** each timer starts before input tensor preparation and ends after logits are
  ready, with explicit synchronization. Cache/depth setup is completed before the first timer;
  selection and readback happen outside the timer to supply the next input. Host first-token
  and full-generation metrics are `null`, as are output/total wall-time throughputs.

`--new-tokens N` means exactly N output tokens **per sequence**, including the first token
from prefill. With a prompt, N = 1 executes no decode steps; N = 128 executes 127. N = 0
processes only the prompt through ready logits, without selection or generated IDs. Without a
prompt, a random start input is supplied and N decode steps produce N outputs. Prompt and
output counts cannot both be zero. `--gen-tokens` is removed; there is no compatibility alias.
The KV capacity is depth + prompt + actual decode steps.

All decode steps are retained. Depth is excluded from step-throughput numerators and step
sums, but included in full-generation latencies. Batch size multiplies token counts, not
elapsed durations. Nanoseconds are storage units, not accuracy guarantees.

### Memory scope

- `runs[].peak_memory_bytes`: peak observed for that run, reset after pending device work is
  synchronized and before decoder/KV creation. Includes resident weights, KV cache and
  temporaries, regardless of timing scope. Loading and previous warmup/run peaks are excluded;
  allocations still resident at the start remain included.
- `peak_memory_bytes`: maximum of the measured run peaks, excluding warmup runs.
- `session_peak_memory_bytes`: cumulative peak since device creation, including model loading,
  warmup and every measured run.
- `peak_memory_source`: `metal_current_allocated_size` for both peak scopes. Memory fields are
  omitted when tracking is unavailable.

Metal samples `currentAllocatedSize` after buffer allocations and at run reset. Both counters
subtract the same baseline taken at device creation; reset does not subtract resident weights.
These are observed Metal allocation peaks, not process resident memory, separate measurements
of weights/KV/temporaries, or an exact continuous hardware peak. No extra synchronization is
inserted inside timed steps to measure memory.

### Device profiling

Use `--profile steps` to record dispatches, allocations and device time while keeping the normal
command-buffer batching and in-flight limit. Recording counters adds CPU overhead. Use
`--profile kernels` to also attribute device time to individual kernel keys: it runs one dispatch
per command buffer and waits for completion before submitting the next. Its wall times and
throughputs are perturbed and are unsuitable for normal performance comparisons.

For a small diagnostic run, use separate output directories under the `OUT` selected above:

```sh
./target/release/foundry bench --model meta-llama/Llama-3.2-3B-Instruct --prompt-tokens 4 --new-tokens 3 --depth 7 --timing-scope generation --profile steps --warmup-runs 0 --runs 1 --out "$OUT/profile-steps"

./target/release/foundry bench --model meta-llama/Llama-3.2-3B-Instruct --prompt-tokens 4 --new-tokens 3 --depth 7 --timing-scope generation --profile kernels --warmup-runs 0 --runs 1 --out "$OUT/profile-kernels"
```

Use `--timing-scope forward` and new output directories to inspect forwards alone. Profiles
follow the same boundary as each step timer: generation includes greedy argmax and token
readback; forward excludes both and discards their counters before the next step. Model
loading, cache initialization and initial depth processing are excluded from step profiles.
With `--new-tokens 0`, the prompt profile covers processing through ready logits, without
selection.

The selected mode is stored in `config.profile`. Raw profiles appear in
`runs[].prompt_profile` and `runs[].decode[].profile`:

| Profile field | Meaning |
|---|---|
| `kernels[key].dispatch_count` | Number of dispatches for this key during the step. |
| `kernels[key].device_ns` | Sum of device execution intervals for this key, in nanoseconds; present only in `kernels` mode. |
| `allocation_count` | Number of buffer allocations during the step. |
| `allocated_bytes` | Sum of requested buffer sizes, in bytes, including buffers freed during the step; distinct from peak or resident memory. |
| `device_busy_ns` | Duration of the union of completed device execution intervals, in nanoseconds; overlapping intervals count once. |

Kernel keys name operations such as `binary_add` or `reduce_argmax`. Matmul keys include
batch product and matrix dimensions, for example `matmul b1 m1 k3072 n8192`. Operand copies
are counted and timed separately.

The `metrics.decode_*` profiling summaries pool decode steps from measured runs, excluding
the prompt and warmups. Each `decode_kernel_device_ns` entry summarizes the total time for its
key in each decode step that ran it; missing keys contribute no sample. `decode_device_idle_ns`
summarizes the time outside the recorded command-buffer intervals. It is not a hardware
utilization counter or a separate measurement of CPU encoding, allocation or waiting time.
On Metal, an execution interval is one command buffer, from its `GPUStartTime` to its
`GPUEndTime`.

Reports written before 2026-12-07 name these fields `gpu_busy_ns`, `gpu_ns`,
`decode_gpu_busy_ns`, `decode_gpu_idle_ns` and `decode_kernel_gpu_ns`; they were renamed so that
the report does not assume the device is a GPU. `bench-compare` reads none of them.

Without profiling, raw profile fields are omitted, scalar profiling summaries are `null`,
and `decode_kernel_device_ns` is an empty map. In `steps` mode that map is also empty.

### Decode samples and context

Each run records a `decode` array. Every sample contains `position` (zero-based decode index),
`context_tokens` (cached tokens per sequence **before** the one-token input), `step_ns` and
`inter_token_ns` (ITL). With depth C and prompt length P, the first decode has context C + P;
without a prompt it has context C. Following contexts increment by one. Each step attends over
its cached context plus its new input token. Prompt processing is recorded separately in
`prompt_step_ns`.

ITL is the difference between consecutive **host token completion events**, reusing the
existing clock readings. It includes orchestration between steps, unlike `step_ns`. Without a
prompt, the first decode produces the first output and has no predecessor: its ITL is `null`.
With a prompt, the first decode ITL starts at the prompt output's completion. In forward scope
all ITLs and TPOT are `null`, because host generation is outside that measurement boundary.
With one output token, there are no intervals and TPOT is `null`.

For example, outputs available at 100, 250 and 500 ms have ITLs of 150 and 250 ms and TPOT of
200 ms. TPOT is per sequence and is not divided by batch size. A synchronous batch has one
completion event per step; latency sample counts are not multiplied by its number of sequences.

`metrics.decode_by_position` groups samples by **both** position and context. Each entry has
`position`, `context_tokens`, a `step_ns` summary and an optional `inter_token_ns` summary. For
ten repetitions, each position normally has ten samples, not ten times the decode length.
Prefer these summaries for context-dependent comparisons. Global decode/ITL percentiles mix
contexts and do not make successive steps statistically independent. `metrics.tpot_ns` has
one sample per measured run with at least two outputs, rather than one sample per interval.

### Comparing engines

Use the same model snapshot (including any conversion), token IDs, batch, cache depth/capacity,
weight/KV types, generation count, EOS policy and warmup. Record engine versions and full
commands. Matching metric names alone do not establish equal measurement boundaries.

| Engine / reference | Common quantities to compare | Boundary to check |
|---|---|---|
| [ZML](https://github.com/zml/zml/tree/master/examples) | Loading/execution latency and generation throughput from the chosen example. | Compilation, weight loading and execution are separate phases; identify what the selected example times. |
| [llama.cpp `llama-bench`](https://github.com/ggml-org/llama.cpp/blob/master/tools/llama-bench/README.md) | Prompt/decode or combined processed-token throughput, run latencies, dispersion. | `llama-bench` excludes sampling; Foundry host steps include it. Section 5 compares it with the `generation` scope; use a `forward` scope report to exclude selection and readback from Foundry too. |
| [MLX-LM benchmark](https://github.com/ml-explore/mlx-lm/blob/main/mlx_lm/benchmark.py) | Prompt throughput, generation throughput, peak memory. | `mlx_lm.benchmark` divides N tokens by the time after the first one (N - 1 steps) and draws its own random prompt. Section 5 uses `mlx_bench.py` instead, with Foundry's definitions and prompt IDs. |
| [Candle Llama example](https://github.com/huggingface/candle/blob/main/candle-examples/examples/llama/main.rs) | Generation throughput and output counts. | Check whether prefill/first output and decoding or printing are included. |
| [vLLM benchmarks](https://github.com/vllm-project/vllm/tree/main/vllm/benchmarks) | Local latency and input/output throughput; first-token latency, TPOT and ITL. | Use a local benchmark for local inference comparisons. Client/server measurements include additional work. |
| [SGLang benchmarks](https://docs.sglang.ai/developer_guide/bench_serving) | Latency and input/output throughput; first-token latency, TPOT and ITL. | Separate engine execution from streaming-client latency and concurrent serving throughput. |

Device execution times are available through device profiling above. Loading/compilation
time, process RSS and serving metrics are not currently instrumented in this report. For external
metrics with a different numerator or interval, use the retained raw samples and explicit
formula; do not label a Foundry calculation as an actual run of that engine.

## Record the environment

For later comparisons, also record the machine, toolchain and fixture checksums:

```sh
date -u +%Y-%m-%dT%H:%M:%SZ > "$OUT/environment.txt"
git rev-parse HEAD >> "$OUT/environment.txt"
rustc +nightly --version >> "$OUT/environment.txt"
sw_vers >> "$OUT/environment.txt"
sysctl hw.model hw.memsize machdep.cpu.brand_string >> "$OUT/environment.txt"
shasum -a 256 /tmp/llama-3.2-3B-transformers/* /tmp/llama-3.2-3B-mlx/* > "$OUT/reference-sha256.txt"
```

Use a clean source tree and the same machine, build settings, model snapshot and reference engine
versions when comparing runs. The recorded Llama benchmark uses snapshot
`0cb88a4f764b7a12671c53f0838cd831a0843b95`. Timings will still vary between runs.

## Reference options and files

| Script option | Default | Purpose |
|---|---|---|
| `--model ID` | required | Cached Hugging Face model. Use the same model in Foundry. |
| `--out DIR` | required | Fixture output directory. |
| `--prompt TEXT` | eight prompts from `prompts.txt` | Custom text prompt; repeatable. |
| `--prompt-ids 1,2,3` | none | Custom token IDs; repeatable. |
| `--max-tokens N` | 32 | Maximum generated tokens per prompt. |
| `--top-k K` | 5 | Number of token log probabilities recorded per step. |
| `--device DEVICE` | `auto` | GPU backend: `auto`, `cuda`, or `mps`; transformers only. |

Custom prompts replace the default prompts. For a smaller model, use
`HuggingFaceTB/SmolLM2-135M-Instruct` with separate fixture directories under `/tmp`.

| Fixture | Contents |
|---|---|
| `generation.json` | Prompt IDs, generated IDs, top-k log probabilities and engine versions. |
| `last_logits.safetensors` | Last prompt token's logits, used for first-step metrics. |
| `activations.safetensors` | Embedding and layer-0 module inputs and outputs; transformers only. |

Evaluation requires activations from at least one reference. An activations file must hold at
least one module, and each module must match a Foundry submodule. A checked module passes when
at least 99.9% of its elements are within tolerance, with no NaN or Inf. Generation passes when
token IDs match or, at the first difference, each token is in the other engine's top-k.
First-step metrics and the transformers/MLX comparison are informational. Any module or
generation failure makes `foundry eval` exit with an error.
