use std::fs::File;
use std::io::{
    BufWriter,
    Read,
    Write,
};
use std::num::NonZeroU32;
use std::path::{
    Path,
    PathBuf,
};
use std::time::{
    Duration,
    Instant,
    SystemTime,
    UNIX_EPOCH,
};

use chrono::{
    DateTime,
    SecondsFormat,
};
use foundry::bench::{
    BenchConfig,
    BenchError,
    Comparison,
    EngineComparison,
    EngineResult,
    Metadata,
    Metric,
    PromptSource,
    Report,
    ReportView,
    bench,
    compare,
    compare_engine,
    git_commit,
    read_llama_bench,
    read_llama_server,
    read_mlx,
};
use foundry::eval::{
    BaselineReport,
    Reference,
    ReferenceReport,
    baselines,
    eval_reference,
    max_cache_len,
    read_reference,
};
use foundry::generate::{
    Sampling,
    generate,
};
use foundry::models::llama::{
    LlamaConfig,
    LlamaForCausalLm,
    module_atol,
};
use foundry::nn::{
    Device,
    ProfileMode,
};
use foundry::tokenizer::Tokenizer;
use foundry::weights::Weights;
use hf_hub::{
    HFClientSync,
    HFError,
};
use serde::Serialize;
use tracing::{
    error,
    info,
    warn,
};

use crate::cli::error::CliError;
use crate::cli::execution::Execution;
use crate::cli::text::{
    chat_prompt_ids,
    now,
};
use crate::cli::{
    BenchArgs,
    BenchCompareArgs,
    EvalArgs,
    ModelId,
};

const BENCH_REPORT_FILE: &str = "report.json";
const EVAL_REPORT_FILE: &str = "eval.json";
// Reports hold every run's samples and profiles; 64 MiB leaves a wide margin.
const MAX_REPORT_BYTES: u64 = 64 * 1024 * 1024;
const HUB_URL: &str = "https://huggingface.co";
// Files read by Foundry. Globs follow globset, where `*` also matches `/`.
const SNAPSHOT_FILE_PATTERNS: [&str; 6] = [
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "model.safetensors.index.json",
    "*.safetensors",
];

#[derive(Debug, Serialize)]
struct BenchRecord {
    metadata: Metadata,
    #[serde(flatten)]
    report: Report,
}

#[derive(Debug, Serialize)]
struct EvalRecord {
    metadata: Metadata,
    references: Vec<ReferenceReport>,
    baseline: Vec<BaselineReport>,
}

pub fn run<X: Execution>(
    open_device: impl FnOnce() -> Result<X::Device, CliError>,
    backend: &str,
    model: &ModelId,
    prompt_ids: &[u32],
    max_new_tokens: usize,
) -> Result<(), CliError> {
    let (config, weights) = open_snapshot(model)?;
    check_token_ids(prompt_ids, vocab_size(&config)?)?;
    let mut device = open_device()?;
    let max_cache_len = prompt_ids
        .len()
        .checked_add(max_new_tokens)
        .ok_or_else(|| {
            error!(
                message = "Prompt and generated token counts overflow usize.",
                prompt_tokens = prompt_ids.len(),
                max_new_tokens,
            );
            CliError::SeqLenOverflow
        })?;
    let llama = X::model(load_llama(
        &mut device,
        model,
        &config,
        &weights,
        max_cache_len,
    )?);
    let generation = generate(
        &mut device,
        &llama,
        &[prompt_ids],
        max_new_tokens,
        config.eos_token_id(),
        &Sampling::Greedy,
        |_| {},
    )
    .map_err(|error| {
        error!(message = "Generation failed.", %model, %error);
        CliError::Generate
    })?;
    let token_ids = generation.token_ids.concat();
    info!(
        message = "Generated tokens.",
        device = backend,
        prompt_tokens = prompt_ids.len(),
        generated_tokens = token_ids.len(),
        prefill_ms = %generation.prefill.as_millis(),
        decode_steps = generation.decode_steps.len(),
        decode_ms_total = %generation.decode_steps.iter().sum::<Duration>().as_millis(),
    );
    write_token_ids(&mut std::io::stdout().lock(), &token_ids).map_err(|error| {
        error!(message = "Writing the token IDs to stdout failed.", %error);
        CliError::Output
    })
}

pub fn bench_command<X: Execution>(
    open_device: impl FnOnce() -> Result<X::Device, CliError>,
    backend: &str,
    args: &BenchArgs,
) -> Result<(), CliError> {
    let test_time = test_time()?;
    let git_commit = read_git_commit();
    let directory = resolve_snapshot(&args.model)?;
    let (config, weights) = open_model(&directory)?;
    let metadata = metadata(&args.model, backend, &weights, test_time, git_commit)?;
    let vocab_size = vocab_size(&config)?;
    let chat_prompt_ids = args
        .prompt
        .as_deref()
        .map(|prompt| {
            let tokenizer = Tokenizer::open(&directory).map_err(|error| {
                error!(message = "Opening the tokenizer failed.", model = %args.model, %error);
                CliError::Tokenizer
            })?;
            let prompt_ids = chat_prompt_ids(
                &tokenizer,
                &directory,
                args.system.as_deref(),
                prompt,
                now()?,
            )?;
            check_token_ids(&prompt_ids, vocab_size)?;
            Ok(prompt_ids)
        })
        .transpose()?;
    let (prompt_token_count, prompt_source) = match (&chat_prompt_ids, args.prompt_tokens) {
        (Some(prompt_ids), _) => {
            let prompt_token_count = u32::try_from(prompt_ids.len()).map_err(|_| {
                error!(
                    message = "Chat prompt token count does not fit in u32.",
                    prompt_tokens = prompt_ids.len()
                );
                CliError::SeqLenOverflow
            })?;
            (prompt_token_count, PromptSource::Chat)
        }
        (None, Some(prompt_token_count)) => (prompt_token_count, PromptSource::Random),
        (None, None) => {
            error!(message = "Benchmark needs prompt tokens or a chat prompt.");
            return Err(CliError::Bench);
        }
    };
    let bench_config = BenchConfig {
        prompt_token_count,
        new_token_count: args.new_tokens,
        timing_scope: args.timing_scope,
        depth_token_count: args.depth,
        warmup_run_count: args.warmup_runs,
        warmup_ms: args.warmup_ms,
        run_count: args.runs,
        batch_size: args.batch_size,
        seed: args.seed,
        profile: args.profile,
        prompt_source,
    };
    let mut device = open_device()?;
    let max_cache_len = [
        args.depth,
        prompt_token_count,
        bench_config.decode_step_count(),
    ]
    .into_iter()
    .try_fold(0_usize, |max_cache_len, token_count| {
        usize::try_from(token_count)
            .ok()
            .and_then(|token_count| max_cache_len.checked_add(token_count))
    })
    .ok_or_else(|| {
        error!(
            message = "Benchmark token counts overflow usize.",
            ?bench_config
        );
        CliError::SeqLenOverflow
    })?;
    let device_name = device.device_name();
    info!(message = "Selected the device.", %device_name);
    if args.profile == Some(ProfileMode::Kernels) {
        info!(
            message = "Kernel profiling runs one dispatch per command buffer; wall times are not \
                       representative."
        );
    }
    let llama = X::model(load_llama(
        &mut device,
        &args.model,
        &config,
        &weights,
        max_cache_len,
    )?);
    let report = bench(
        &mut device,
        &llama,
        vocab_size,
        &bench_config,
        chat_prompt_ids.as_deref(),
    )
    .map_err(|error| {
        error!(message = "Benchmark failed.", model = %args.model, %error);
        CliError::Bench
    })?;
    let record = BenchRecord {
        metadata: Metadata {
            device_name,
            ..metadata
        },
        report,
    };
    let report_path = write_report(&args.out, BENCH_REPORT_FILE, &record)?;
    info!(
        message = "Benchmarked the model.",
        device = backend,
        device_name = %record.metadata.device_name,
        git_commit = ?record.metadata.git_commit,
        first_token_ms = ?record.report.metrics.first_token_ns.map(|s| s.mean / 1e6),
        generation_ms = ?record.report.metrics.generation_ns.map(|s| s.mean / 1e6),
        prompt_tokens_per_s = ?record.report.metrics.prompt_tokens_per_s.map(|s| s.mean),
        decode_tokens_per_s = ?record.report.metrics.decode_tokens_per_s.map(|s| s.mean),
        output_tokens_per_s = ?record.report.metrics.output_tokens_per_s.map(|s| s.mean),
        peak_memory_bytes = ?record.report.peak_memory_bytes,
        session_peak_memory_bytes = ?record.report.session_peak_memory_bytes,
        peak_memory_source = ?record.report.peak_memory_source,
        decode_dispatch_count = ?record.report.metrics.decode_dispatch_count.map(|s| s.p50),
        decode_allocation_count = ?record.report.metrics.decode_allocation_count.map(|s| s.p50),
        decode_allocated_bytes = ?record.report.metrics.decode_allocated_bytes.map(|s| s.p50),
        decode_device_busy_ms = ?record.report.metrics.decode_device_busy_ns.map(|s| s.p50 / 1e6),
        decode_device_idle_ms = ?record.report.metrics.decode_device_idle_ns.map(|s| s.p50 / 1e6),
        report = %report_path.display(),
    );
    Ok(())
}

pub fn bench_compare_command(args: &BenchCompareArgs) -> Result<(), CliError> {
    let baseline = read_report_view(&args.baseline)?;
    let current = read_report_view(&args.current)?;
    let comparison = compare(&baseline, &current, args.max_regression).map_err(|error| {
        error!(
            message = "Benchmark reports cannot be compared.",
            baseline = %args.baseline.display(),
            current = %args.current.display(),
            %error,
        );
        CliError::Incomparable
    })?;
    let engine_readers: [(&Option<PathBuf>, EngineReader); 3] = [
        (&args.mlx, read_mlx),
        (&args.llama_cpp, read_llama_bench),
        (&args.llama_server, read_llama_server),
    ];
    let engines = engine_readers
        .into_iter()
        .filter_map(|(path, reader)| path.as_deref().map(|path| (path, reader)))
        .map(|(path, reader)| {
            let result = reader(&read_bounded_text(path)?, &current).map_err(|error| {
                error!(
                    message = "Engine results cannot be compared with the current report.",
                    path = %path.display(),
                    %error,
                );
                CliError::Incomparable
            })?;
            Ok(compare_engine(&current, result))
        })
        .collect::<Result<Vec<EngineComparison>, CliError>>()?;
    let mut stdout = std::io::stdout().lock();
    write_comparison(&mut stdout, &comparison)
        .and_then(|()| {
            if engines.is_empty() {
                return Ok(());
            }
            writeln!(stdout).and_then(|()| write_engines(&mut stdout, &engines))
        })
        .map_err(|error| {
            error!(message = "Writing the comparison to stdout failed.", %error);
            CliError::Output
        })?;
    let max_regression_percent = args.max_regression.percent();
    if comparison.has_regression() {
        error!(
            message = "A throughput regressed beyond the threshold.",
            max_regression_percent
        );
        return Err(CliError::Regression);
    }
    info!(
        message = "No throughput regressed beyond the threshold.",
        max_regression_percent
    );
    Ok(())
}

type EngineReader = fn(&str, &ReportView) -> Result<EngineResult, BenchError>;

fn read_report_view(path: &Path) -> Result<ReportView, CliError> {
    read_bounded_text(path)?.parse().map_err(|error| {
        error!(
            message = "Reading a benchmark report failed.",
            path = %path.display(),
            %error,
        );
        CliError::ReportRead
    })
}

fn read_bounded_text(path: &Path) -> Result<String, CliError> {
    let read_error = |error: &dyn std::error::Error| {
        error!(
            message = "Reading a benchmark report failed.",
            path = %path.display(),
            %error,
        );
        CliError::ReportRead
    };
    let file = File::open(path).map_err(|error| read_error(&error))?;
    let file_bytes = file.metadata().map_err(|error| read_error(&error))?.len();
    if file_bytes > MAX_REPORT_BYTES {
        error!(
            message = "Benchmark report is larger than the read limit.",
            path = %path.display(),
            file_bytes,
            max_bytes = MAX_REPORT_BYTES,
        );
        return Err(CliError::ReportRead);
    }
    let mut text = String::new();
    file.take(MAX_REPORT_BYTES)
        .read_to_string(&mut text)
        .map_err(|error| read_error(&error))?;
    Ok(text)
}

fn write_comparison(
    out: &mut impl Write,
    comparison: &Comparison,
) -> std::io::Result<()> {
    writeln!(
        out,
        "{:<24} {:>16} {:>16} {:>10}  verdict",
        "metric", "baseline", "current", "change"
    )?;
    comparison.metrics.iter().try_for_each(|metric| {
        let value = |value: Option<f64>| match (metric.metric, value) {
            (_, None) => "-".to_owned(),
            (Metric::PeakMemoryBytes, Some(value)) => format!("{value:.0}"),
            (Metric::PromptTokensPerS | Metric::DecodeTokensPerS, Some(value)) => {
                format!("{value:.2}")
            }
        };
        let change = metric
            .change_percent
            .map_or_else(|| "-".to_owned(), |change| format!("{change:+.2} %"));
        writeln!(
            out,
            "{:<24} {:>16} {:>16} {:>10}  {}",
            metric.metric.name(),
            value(metric.baseline),
            value(metric.current),
            change,
            metric.verdict.name(),
        )
    })
}

fn write_engines(
    out: &mut impl Write,
    engines: &[EngineComparison],
) -> std::io::Result<()> {
    writeln!(
        out,
        "{:<12} {:<28} {:>14} {:>15} {:>14} {:>15} {:>17}",
        "engine",
        "version",
        "prompt_tok/s",
        "foundry/engine",
        "decode_tok/s",
        "foundry/engine",
        "peak_memory_bytes"
    )?;
    let optional = |value: Option<f64>, format: fn(f64) -> String| {
        value.map_or_else(|| "-".to_owned(), format)
    };
    engines.iter().try_for_each(|engine| {
        writeln!(
            out,
            "{:<12} {:<28} {:>14.2} {:>15} {:>14.2} {:>15} {:>17}",
            engine.result.engine.name(),
            engine.result.version,
            engine.result.prompt_tokens_per_s,
            optional(engine.prompt_ratio, |ratio| format!("{ratio:.3}")),
            engine.result.decode_tokens_per_s,
            optional(engine.decode_ratio, |ratio| format!("{ratio:.3}")),
            optional(engine.result.peak_memory_bytes, |bytes| format!(
                "{bytes:.0}"
            )),
        )
    })
}

pub fn eval_command<X: Execution>(
    open_device: impl FnOnce() -> Result<X::Device, CliError>,
    backend: &str,
    args: &EvalArgs,
) -> Result<(), CliError> {
    let test_time = test_time()?;
    let git_commit = read_git_commit();
    let references = args
        .references
        .iter()
        .map(|dir| {
            read_reference(dir).map_err(|error| {
                error!(message = "Reading a reference failed.", dir = %dir.display(), %error);
                CliError::Reference
            })
        })
        .collect::<Result<Vec<Reference>, CliError>>()?;
    if references
        .iter()
        .all(|reference| reference.activations.is_none())
    {
        error!(message = "No reference holds layer activations.");
        return Err(CliError::NoActivations);
    }
    let max_cache_len = references
        .iter()
        .map(|reference| max_cache_len(&reference.generation))
        .try_fold(0, |max_cache_len, cache_len| {
            Some(max_cache_len.max(cache_len?))
        })
        .ok_or_else(|| {
            error!(message = "Prompt and generated token counts overflow usize.");
            CliError::SeqLenOverflow
        })?;
    let baseline = baselines(&references).map_err(|error| {
        error!(message = "Comparing the references failed.", %error);
        CliError::Eval
    })?;
    let (config, weights) = open_snapshot(&args.model)?;
    let vocab_size = vocab_size(&config)?;
    references
        .iter()
        .flat_map(|reference| &reference.generation.prompts)
        .try_for_each(|prompt| check_token_ids(&prompt.prompt_ids, vocab_size))?;
    let metadata = metadata(&args.model, backend, &weights, test_time, git_commit)?;
    let mut device = open_device()?;
    let device_name = device.device_name();
    info!(message = "Selected the device.", %device_name);
    let llama = X::model(load_llama(
        &mut device,
        &args.model,
        &config,
        &weights,
        max_cache_len,
    )?);
    let modules = X::llama(&llama).named_modules();
    let reference_reports = references
        .iter()
        .map(|reference| {
            eval_reference(
                &mut device,
                &llama,
                &modules,
                module_atol,
                config.eos_token_id(),
                reference,
            )
            .map_err(|error| {
                error!(
                    message = "Evaluation failed.",
                    model = %args.model,
                    dir = %reference.dir.display(),
                    %error,
                );
                CliError::Eval
            })
        })
        .collect::<Result<Vec<ReferenceReport>, CliError>>()?;
    let record = EvalRecord {
        metadata: Metadata {
            device_name,
            ..metadata
        },
        references: reference_reports,
        baseline,
    };
    let report_path = write_report(&args.out, EVAL_REPORT_FILE, &record)?;
    let failed_engines: Vec<&str> = record
        .references
        .iter()
        .filter(|reference| reference.is_failure())
        .map(|reference| reference.engine.as_str())
        .collect();
    info!(
        message = "Evaluated the model against the references.",
        device = backend,
        device_name = %record.metadata.device_name,
        reference_count = record.references.len(),
        ?failed_engines,
        report = %report_path.display(),
    );
    if !failed_engines.is_empty() {
        return Err(CliError::EvalMismatch);
    }
    Ok(())
}

pub fn download(model: &ModelId) -> Result<(), CliError> {
    info!(message = "Downloading the model snapshot.", %model);
    let download_start = Instant::now();
    let directory = HFClientSync::new()
        .map_err(|error| download_failed(model, &error))?
        .model(model.owner.as_str(), model.name.as_str())
        .snapshot_download()
        .allow_patterns(SNAPSHOT_FILE_PATTERNS.map(str::to_owned).into())
        .send()
        .map_err(|error| download_failed(model, &error))?;
    info!(
        message = "Downloaded the model snapshot.",
        %model,
        directory = %directory.display(),
        download_ms = %download_start.elapsed().as_millis(),
    );
    Ok(())
}

fn download_failed(
    model: &ModelId,
    error: &HFError,
) -> CliError {
    if is_access_denied(error) {
        error!(
            message = "Model repository is missing or access is denied.",
            %model,
            page = %format_args!("{HUB_URL}/{model}"),
            %error,
        );
        return CliError::ModelAccess;
    }
    error!(message = "Downloading the model snapshot failed.", %model, %error);
    CliError::Download
}

// A gated repository without access fails with 401 or 403, typed or as a plain
// HTTP error. A missing or private repository fails when its default revision
// is resolved.
fn is_access_denied(error: &HFError) -> bool {
    let http_denied = matches!(
        error,
        HFError::Http { context } if matches!(context.status.as_u16(), 401 | 403)
    );
    http_denied
        || matches!(
            error,
            HFError::AuthRequired { .. }
                | HFError::Forbidden { .. }
                | HFError::RepoNotFound { .. }
                | HFError::RevisionNotFound { .. }
        )
}

fn open_snapshot(model: &ModelId) -> Result<(LlamaConfig, Weights), CliError> {
    open_model(&resolve_snapshot(model)?)
}

pub(super) fn resolve_snapshot(model: &ModelId) -> Result<PathBuf, CliError> {
    let resolve_error = |error| {
        error!(
            message = "Model cannot be resolved from the Hugging Face cache.",
            %model,
            %error,
        );
        CliError::Resolve
    };
    HFClientSync::new()
        .map_err(resolve_error)?
        .model(model.owner.as_str(), model.name.as_str())
        .snapshot_download()
        .local_files_only(true)
        .send()
        .map_err(resolve_error)
}

pub(super) fn open_model(directory: &Path) -> Result<(LlamaConfig, Weights), CliError> {
    let config = LlamaConfig::open(directory).map_err(|error| {
        error!(
            message = "Opening the model config failed.",
            directory = %directory.display(),
            %error,
        );
        CliError::Config
    })?;
    let weights = Weights::open(directory).map_err(|error| {
        error!(
            message = "Opening the model weights failed.",
            directory = %directory.display(),
            %error,
        );
        CliError::Weights
    })?;
    Ok((config, weights))
}

pub(super) fn vocab_size(config: &LlamaConfig) -> Result<NonZeroU32, CliError> {
    u32::try_from(config.vocab_size())
        .ok()
        .and_then(NonZeroU32::new)
        .ok_or_else(|| {
            error!(
                message = "Vocabulary size is zero or does not fit in u32.",
                vocab_size = config.vocab_size()
            );
            CliError::VocabSize
        })
}

pub(super) fn check_token_ids(
    token_ids: &[u32],
    vocab_size: NonZeroU32,
) -> Result<(), CliError> {
    let Some(&token_id) = token_ids
        .iter()
        .find(|&&token_id| token_id >= vocab_size.get())
    else {
        return Ok(());
    };
    error!(
        message = "Token id is outside the vocabulary.",
        token_id,
        vocab_size = vocab_size.get()
    );
    Err(CliError::TokenIdOutOfVocab)
}

pub(super) fn load_llama<D: Device>(
    device: &mut D,
    model: &ModelId,
    config: &LlamaConfig,
    weights: &Weights,
    max_cache_len: usize,
) -> Result<LlamaForCausalLm<D>, CliError> {
    info!(message = "Loading the model.", %model);
    let load_start = Instant::now();
    let llama =
        LlamaForCausalLm::load(device, config, weights, max_cache_len).map_err(|error| {
            error!(message = "Loading the model failed.", %model, max_cache_len, %error);
            CliError::Load
        })?;
    info!(
        message = "Loaded the model.",
        %model,
        max_cache_len,
        load_ms = %load_start.elapsed().as_millis(),
    );
    Ok(llama)
}

fn metadata(
    model: &ModelId,
    backend: &str,
    weights: &Weights,
    test_time: String,
    git_commit: Option<String>,
) -> Result<Metadata, CliError> {
    let size_error = |error| {
        error!(message = "Measuring the model weights failed.", %model, %error);
        CliError::WeightsSize
    };
    Ok(Metadata {
        git_commit,
        test_time,
        device: backend.to_owned(),
        device_name: String::new(),
        model_id: model.to_string(),
        model_bytes: weights.nbytes().map_err(size_error)?,
        model_parameter_count: weights.numel().map_err(size_error)?,
    })
}

fn test_time() -> Result<String, CliError> {
    let since_epoch = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|error| {
            error!(message = "System clock is before the Unix epoch.", %error);
            CliError::Timestamp
        })?;
    i64::try_from(since_epoch.as_secs())
        .ok()
        .and_then(|unix_s| DateTime::from_timestamp(unix_s, 0))
        .map(|time| time.to_rfc3339_opts(SecondsFormat::Secs, true))
        .ok_or_else(|| {
            error!(
                message = "System clock cannot be formatted as an RFC 3339 time.",
                unix_s = since_epoch.as_secs()
            );
            CliError::Timestamp
        })
}

fn read_git_commit() -> Option<String> {
    let output = match std::process::Command::new("git")
        .args(["rev-parse", "HEAD"])
        .output()
    {
        Ok(output) => output,
        Err(error) => {
            warn!(message = "Running git failed; the commit is not recorded.", %error);
            return None;
        }
    };
    let commit = output
        .status
        .success()
        .then(|| git_commit(&output.stdout))
        .flatten();
    if commit.is_none() {
        warn!(
            message = "Git returned no commit; the commit is not recorded.",
            status = %output.status,
        );
    }
    commit
}

fn write_report(
    out: &Path,
    file_name: &str,
    record: &impl Serialize,
) -> Result<PathBuf, CliError> {
    let report_path = out.join(file_name);
    let write_error = |error: &dyn std::error::Error| {
        error!(
            message = "Writing the report failed.",
            path = %report_path.display(),
            %error,
        );
        CliError::Report
    };
    std::fs::create_dir_all(out).map_err(|error| write_error(&error))?;
    let mut writer =
        BufWriter::new(File::create(&report_path).map_err(|error| write_error(&error))?);
    serde_json::to_writer_pretty(&mut writer, record).map_err(|error| write_error(&error))?;
    writeln!(writer)
        .and_then(|()| writer.flush())
        .map_err(|error| write_error(&error))?;
    Ok(report_path)
}

fn write_token_ids(
    out: &mut impl Write,
    token_ids: &[u32],
) -> std::io::Result<()> {
    let token_ids = token_ids
        .iter()
        .map(u32::to_string)
        .collect::<Vec<String>>()
        .join(",");
    writeln!(out, "[{token_ids}]")
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;

    use foundry::bench::{
        Comparison,
        Engine,
        EngineComparison,
        EngineResult,
        Metric,
        MetricComparison,
        Verdict,
    };
    use hf_hub::HFError;

    use crate::cli::ModelId;
    use crate::cli::command::{
        check_token_ids,
        download_failed,
        write_comparison,
        write_engines,
        write_token_ids,
    };
    use crate::cli::error::CliError;

    #[test]
    fn download_failure_names_access_errors_apart_from_other_errors() {
        let model = "a/b".parse::<ModelId>().expect("a/b is a valid model id");
        assert_eq!(
            [
                download_failed(
                    &model,
                    &HFError::RepoNotFound {
                        repo_id: "a/b".to_owned(),
                        context: None,
                    }
                ),
                download_failed(
                    &model,
                    &HFError::RevisionNotFound {
                        repo_id: "a/b".to_owned(),
                        revision: "main".to_owned(),
                        context: None,
                    }
                ),
                download_failed(&model, &HFError::Other("connection reset".to_owned())),
            ],
            [
                CliError::ModelAccess,
                CliError::ModelAccess,
                CliError::Download
            ],
            "a missing repository, an unresolvable default revision, then any other failure"
        );
    }

    #[test]
    fn check_token_ids_rejects_ids_outside_the_vocabulary() {
        let vocab_size = NonZeroU32::new(8).expect("8 is not zero");
        assert_eq!(
            [
                check_token_ids(&[0, 7], vocab_size),
                check_token_ids(&[0, 8], vocab_size),
                check_token_ids(&[u32::MAX], vocab_size),
            ],
            [
                Ok(()),
                Err(CliError::TokenIdOutOfVocab),
                Err(CliError::TokenIdOutOfVocab),
            ],
            "the first and last ids, the vocabulary size, then u32::MAX"
        );
    }

    #[test]
    fn write_token_ids_prints_a_json_array() {
        let mut out = Vec::new();
        write_token_ids(&mut out, &[1, 2, 3]).expect("writing to a vector succeeds");
        assert_eq!(
            String::from_utf8(out),
            Ok("[1,2,3]\n".to_owned()),
            "token IDs as a JSON array"
        );
    }

    #[test]
    fn comparison_table_lists_each_metric_with_its_verdict() {
        let comparison = Comparison {
            metrics: vec![
                MetricComparison {
                    metric: Metric::PromptTokensPerS,
                    baseline: Some(133.214),
                    current: Some(140.0),
                    change_percent: Some(5.094),
                    verdict: Verdict::Pass,
                },
                MetricComparison {
                    metric: Metric::DecodeTokensPerS,
                    baseline: Some(6.9),
                    current: None,
                    change_percent: None,
                    verdict: Verdict::NotComparable,
                },
                MetricComparison {
                    metric: Metric::PeakMemoryBytes,
                    baseline: Some(7_000_000_000.0),
                    current: Some(6_300_000_000.0),
                    change_percent: Some(-10.0),
                    verdict: Verdict::Info,
                },
            ],
        };
        let mut out = Vec::new();
        write_comparison(&mut out, &comparison).expect("writing to a vector succeeds");
        assert_eq!(
            String::from_utf8(out),
            Ok(concat!(
                "metric                           baseline          current     change  verdict\n",
                "prompt_tokens_per_s.p50            133.21           140.00    +5.09 %  pass\n",
                "decode_tokens_per_s.p50              6.90                -          -  not \
                 comparable\n",
                "peak_memory_bytes              7000000000       6300000000   -10.00 %  info\n",
            )
            .to_owned()),
            "one aligned row per metric"
        );
    }

    #[test]
    fn engine_table_lists_each_engine_with_its_ratios() {
        let engines = [
            EngineComparison {
                result: EngineResult {
                    engine: Engine::Mlx,
                    version: "mlx 0.32.0, mlx-lm 0.31.3".to_owned(),
                    prompt_tokens_per_s: 934.442,
                    decode_tokens_per_s: 36.571,
                    peak_memory_bytes: Some(6_780_000_000.0),
                },
                prompt_ratio: Some(0.142_6),
                decode_ratio: Some(0.187_8),
            },
            EngineComparison {
                result: EngineResult {
                    engine: Engine::LlamaCpp,
                    version: "build 12977 (1579b0254)".to_owned(),
                    prompt_tokens_per_s: 977.65,
                    decode_tokens_per_s: 37.65,
                    peak_memory_bytes: None,
                },
                prompt_ratio: None,
                decode_ratio: Some(0.182_4),
            },
        ];
        let mut out = Vec::new();
        write_engines(&mut out, &engines).expect("writing to a vector succeeds");
        assert_eq!(
            String::from_utf8(out),
            Ok(concat!(
                "engine       version                        prompt_tok/s  foundry/engine   \
                 decode_tok/s  foundry/engine peak_memory_bytes\n",
                "mlx          mlx 0.32.0, mlx-lm 0.31.3            934.44           0.143          \
                 36.57           0.188        6780000000\n",
                "llama.cpp    build 12977 (1579b0254)              977.65               -          \
                 37.65           0.182                 -\n",
            )
            .to_owned()),
            "one aligned row per engine"
        );
    }
}
