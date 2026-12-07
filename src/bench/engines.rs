use std::collections::BTreeMap;

use serde::Deserialize;
use serde::de::DeserializeOwned;
use tracing::error;

use crate::bench::compare::ReportView;
use crate::bench::error::BenchError;
use crate::bench::stats::{
    Summary,
    u64_to_f64,
};

const NS_PER_S: f64 = 1e9;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Engine {
    Mlx,
    LlamaCpp,
    LlamaServer,
}

impl Engine {
    pub fn name(self) -> &'static str {
        match self {
            Self::Mlx => "mlx",
            Self::LlamaCpp => "llama.cpp",
            Self::LlamaServer => "llama-server",
        }
    }
}

/// Medians of per-run rates of another engine, on the scenario of a Foundry
/// report.
#[derive(Debug, Clone, PartialEq)]
pub struct EngineResult {
    pub engine: Engine,
    pub version: String,
    pub prompt_tokens_per_s: f64,
    pub decode_tokens_per_s: f64,
    pub peak_memory_bytes: Option<f64>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct EngineComparison {
    pub result: EngineResult,
    // Foundry rate divided by the engine rate; above 1, Foundry is faster.
    pub prompt_ratio: Option<f64>,
    pub decode_ratio: Option<f64>,
}

// The only scenario that external engines reproduce: one sequence, an empty
// cache, a prompt and at least one decode step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct Scenario {
    prompt_token_count: u32,
    new_token_count: u32,
}

#[derive(Debug, Deserialize)]
struct ConfigView {
    prompt_token_count: u32,
    new_token_count: u32,
    depth_token_count: u32,
    batch_size: u32,
}

// Per-run results written by mlx_bench.py and llama_server_bench.py. An engine
// that reads a GGUF file has no Hugging Face model id.
#[derive(Debug, Deserialize)]
struct EngineRuns {
    engine: String,
    #[serde(default)]
    model_id: Option<String>,
    versions: BTreeMap<String, String>,
    prompt_ids: Vec<u32>,
    new_token_count: u32,
    runs: Vec<EngineRun>,
}

// Durations follow Foundry's generation scope: the prompt step ends when the
// first token is sampled; decode runs from there to the last token.
#[derive(Debug, Deserialize)]
struct EngineRun {
    prompt_ns: u64,
    decode_ns: u64,
    #[serde(default)]
    peak_memory_bytes: Option<u64>,
}

#[derive(Debug, Deserialize)]
struct LlamaBenchRow {
    build_commit: String,
    build_number: u64,
    n_prompt: u32,
    n_gen: u32,
    n_depth: u32,
    samples_ts: Vec<f64>,
}

pub fn compare_engine(
    current: &ReportView,
    result: EngineResult,
) -> EngineComparison {
    let ratio = |foundry: Option<f64>, engine: f64| {
        foundry
            .filter(|_| engine > 0.0 && engine.is_finite())
            .map(|foundry| foundry / engine)
    };
    EngineComparison {
        prompt_ratio: ratio(
            current.prompt_tokens_per_s_p50(),
            result.prompt_tokens_per_s,
        ),
        decode_ratio: ratio(
            current.decode_tokens_per_s_p50(),
            result.decode_tokens_per_s,
        ),
        result,
    }
}

pub fn read_mlx(
    json: &str,
    current: &ReportView,
) -> Result<EngineResult, BenchError> {
    read_runs(json, current, Engine::Mlx)
}

pub fn read_llama_server(
    json: &str,
    current: &ReportView,
) -> Result<EngineResult, BenchError> {
    read_runs(json, current, Engine::LlamaServer)
}

fn read_runs(
    json: &str,
    current: &ReportView,
    engine: Engine,
) -> Result<EngineResult, BenchError> {
    let scenario = scenario(current)?;
    let report: EngineRuns = parse(json, engine)?;
    let same_prompt =
        matches!(current.prompt_ids(), [prompt_ids] if *prompt_ids == report.prompt_ids);
    let same_model = report
        .model_id
        .as_deref()
        .is_none_or(|model_id| model_id == current.model_id());
    if report.engine != engine.name()
        || !same_model
        || report.new_token_count != scenario.new_token_count
        || !same_prompt
    {
        error!(
            message = "Engine results do not follow the scenario of the Foundry report.",
            expected_engine = engine.name(),
            engine = report.engine,
            model_id = ?report.model_id,
            expected_model_id = current.model_id(),
            new_token_count = report.new_token_count,
            expected_new_token_count = scenario.new_token_count,
            same_prompt,
        );
        return Err(BenchError::EngineMismatch);
    }
    let decode_step_count = f64::from(scenario.new_token_count.saturating_sub(1));
    let prompt_token_count = f64::from(scenario.prompt_token_count);
    let rates = report
        .runs
        .iter()
        .map(|run| {
            Some((
                rate(prompt_token_count, run.prompt_ns)?,
                rate(decode_step_count, run.decode_ns)?,
            ))
        })
        .collect::<Option<Vec<(f64, f64)>>>()
        .ok_or_else(|| {
            error!(
                message = "Engine results hold a zero duration.",
                engine = engine.name()
            );
            BenchError::EngineSchema
        })?;
    let (prompt_rates, decode_rates): (Vec<f64>, Vec<f64>) = rates.into_iter().unzip();
    let version = report
        .versions
        .iter()
        .map(|(package, version)| format!("{package} {version}"))
        .collect::<Vec<String>>()
        .join(", ");
    Ok(EngineResult {
        engine,
        version,
        prompt_tokens_per_s: median(&prompt_rates)?,
        decode_tokens_per_s: median(&decode_rates)?,
        peak_memory_bytes: report
            .runs
            .iter()
            .filter_map(|run| run.peak_memory_bytes)
            .max()
            .map(u64_to_f64),
    })
}

/// Reads `llama-bench -o json` holding a prompt test without cache and a
/// generation test at a depth equal to the prompt, which matches the contexts
/// of Foundry's decode steps.
pub fn read_llama_bench(
    json: &str,
    current: &ReportView,
) -> Result<EngineResult, BenchError> {
    let scenario = scenario(current)?;
    let rows: Vec<LlamaBenchRow> = parse(json, Engine::LlamaCpp)?;
    let find = |n_prompt, n_gen, n_depth| {
        rows.iter()
            .find(|row| row.n_prompt == n_prompt && row.n_gen == n_gen && row.n_depth == n_depth)
    };
    let (Some(prompt), Some(decode)) = (
        find(scenario.prompt_token_count, 0, 0),
        find(0, scenario.new_token_count, scenario.prompt_token_count),
    ) else {
        error!(
            message = "llama-bench results lack the prompt or the generation test of the scenario.",
            prompt_token_count = scenario.prompt_token_count,
            new_token_count = scenario.new_token_count,
        );
        return Err(BenchError::EngineMismatch);
    };
    Ok(EngineResult {
        engine: Engine::LlamaCpp,
        version: format!("build {} ({})", prompt.build_number, prompt.build_commit),
        prompt_tokens_per_s: median(&prompt.samples_ts)?,
        decode_tokens_per_s: median(&decode.samples_ts)?,
        peak_memory_bytes: None,
    })
}

fn scenario(current: &ReportView) -> Result<Scenario, BenchError> {
    let config: ConfigView = serde_json::from_value(current.config().clone()).map_err(|error| {
        error!(message = "Foundry report config lacks the scenario fields.", %error);
        BenchError::ReportSchema
    })?;
    if config.depth_token_count != 0
        || config.batch_size != 1
        || config.prompt_token_count == 0
        || config.new_token_count < 2
    {
        error!(
            message = "Other engines are compared only on one sequence without depth, with a \
                       prompt and at least one decode step.",
            prompt_token_count = config.prompt_token_count,
            new_token_count = config.new_token_count,
            depth_token_count = config.depth_token_count,
            batch_size = config.batch_size,
        );
        return Err(BenchError::EngineMismatch);
    }
    Ok(Scenario {
        prompt_token_count: config.prompt_token_count,
        new_token_count: config.new_token_count,
    })
}

fn parse<T: DeserializeOwned>(
    json: &str,
    engine: Engine,
) -> Result<T, BenchError> {
    serde_json::from_str(json).map_err(|error| {
        error!(
            message = "Engine results do not follow the expected format.",
            engine = engine.name(),
            %error,
        );
        BenchError::EngineSchema
    })
}

fn rate(
    token_count: f64,
    duration_ns: u64,
) -> Option<f64> {
    (duration_ns > 0).then(|| token_count * NS_PER_S / u64_to_f64(duration_ns))
}

fn median(rates: &[f64]) -> Result<f64, BenchError> {
    Summary::try_from(rates).map(|summary| summary.p50)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use crate::bench::compare::ReportView;
    use crate::bench::engines::{
        Engine,
        EngineComparison,
        EngineResult,
        compare_engine,
        read_llama_bench,
        read_llama_server,
        read_mlx,
    };
    use crate::bench::error::BenchError;

    fn report(
        depth_token_count: u32,
        batch_size: u32,
    ) -> ReportView {
        json!({
            "metadata": {
                "device": "test-backend",
                "device_name": "Apple M4 Pro",
                "model_id": "meta-llama/Llama-3.2-3B-Instruct"
            },
            "config": {
                "prompt_token_count": 4,
                "new_token_count": 3,
                "depth_token_count": depth_token_count,
                "batch_size": batch_size
            },
            "prompt_ids": [[10, 11, 12, 13]],
            "metrics": {
                "prompt_tokens_per_s": {"p50": 100.0},
                "decode_tokens_per_s": {"p50": 5.0}
            },
            "peak_memory_bytes": 1000
        })
        .to_string()
        .parse()
        .expect("hand-written report follows the schema")
    }

    fn mlx(
        prompt_ids: &[u32],
        new_token_count: u32,
    ) -> String {
        json!({
            "engine": "mlx",
            "model_id": "meta-llama/Llama-3.2-3B-Instruct",
            "versions": {"mlx-lm": "0.31.3", "mlx": "0.32.0"},
            "prompt_ids": prompt_ids,
            "new_token_count": new_token_count,
            "runs": [
                {"prompt_ns": 10_000_000, "decode_ns": 100_000_000, "peak_memory_bytes": 900},
                {"prompt_ns": 20_000_000, "decode_ns": 200_000_000, "peak_memory_bytes": 950},
                {"prompt_ns": 40_000_000, "decode_ns": 50_000_000, "peak_memory_bytes": 920}
            ]
        })
        .to_string()
    }

    fn llama_bench(decode_depth: u32) -> String {
        let row = |n_prompt: u32, n_gen: u32, n_depth: u32, samples_ts: &[f64]| {
            json!({
                "build_commit": "1579b0254",
                "build_number": 12977,
                "n_prompt": n_prompt,
                "n_gen": n_gen,
                "n_depth": n_depth,
                "avg_ts": 0.0,
                "samples_ts": samples_ts
            })
        };
        json!([
            row(4, 0, 0, &[900.0, 1000.0, 950.0]),
            row(4, 0, 4, &[1.0]),
            row(0, 3, 0, &[1.0]),
            row(0, 3, decode_depth, &[40.0, 30.0, 50.0])
        ])
        .to_string()
    }

    #[test]
    fn mlx_rates_follow_foundry_definitions() {
        assert_eq!(
            read_mlx(&mlx(&[10, 11, 12, 13], 3), &report(0, 1)),
            Ok(EngineResult {
                engine: Engine::Mlx,
                version: "mlx 0.32.0, mlx-lm 0.31.3".to_owned(),
                prompt_tokens_per_s: 200.0,
                decode_tokens_per_s: 20.0,
                peak_memory_bytes: Some(950.0),
            }),
            "4 prompt tokens over 10, 20 and 40 ms; 2 decode steps over 100, 200 and 50 ms; \
             medians and maximum peak"
        );
    }

    #[test]
    fn mlx_results_of_another_scenario_are_rejected() {
        struct MlxReportExpectedCase<T0, T1> {
            mlx: T0,
            report: T1,
        }
        [
            MlxReportExpectedCase {
                mlx: mlx(&[10, 11, 12, 14], 3),
                report: report(0, 1),
            },
            MlxReportExpectedCase {
                mlx: mlx(&[10, 11, 12, 13], 4),
                report: report(0, 1),
            },
            MlxReportExpectedCase {
                mlx: mlx(&[10, 11, 12, 13], 3),
                report: report(7, 1),
            },
            MlxReportExpectedCase {
                mlx: mlx(&[10, 11, 12, 13], 3),
                report: report(0, 2),
            },
        ]
        .into_iter()
        .for_each(
            |MlxReportExpectedCase {
                 mlx,
                 report,
             }| {
                assert_eq!(
                    read_mlx(&mlx, &report),
                    Err(BenchError::EngineMismatch),
                    "mlx {mlx}"
                );
            },
        );
    }

    #[test]
    fn mlx_results_with_a_zero_duration_or_another_format_are_rejected() {
        let zero = mlx(&[10, 11, 12, 13], 3).replace("\"decode_ns\":50000000", "\"decode_ns\":0");
        assert_eq!(
            read_mlx(&zero, &report(0, 1)),
            Err(BenchError::EngineSchema),
            "zero decode duration"
        );
        assert_eq!(
            read_mlx("[]", &report(0, 1)),
            Err(BenchError::EngineSchema),
            "llama-bench array given as MLX results"
        );
    }

    #[test]
    fn llama_server_runs_have_no_model_id_and_no_memory_peak() {
        let llama_server = json!({
            "engine": "llama-server",
            "gguf": "Llama-3.2-3B-Instruct-BF16.gguf",
            "versions": {"llama.cpp": "build 12977 (1579b0254)"},
            "prompt_ids": [10, 11, 12, 13],
            "new_token_count": 3,
            "runs": [
                {"prompt_ns": 8_000_000, "decode_ns": 40_000_000, "token_ids": [1, 2, 3]},
                {"prompt_ns": 16_000_000, "decode_ns": 80_000_000, "token_ids": [1, 2, 3]}
            ]
        })
        .to_string();
        assert_eq!(
            read_llama_server(&llama_server, &report(0, 1)),
            Ok(EngineResult {
                engine: Engine::LlamaServer,
                version: "llama.cpp build 12977 (1579b0254)".to_owned(),
                prompt_tokens_per_s: 375.0,
                decode_tokens_per_s: 37.5,
                peak_memory_bytes: None,
            }),
            "medians of 500 and 250 prompt tokens per second, 50 and 25 decode steps per second"
        );
        assert_eq!(
            read_llama_server(&mlx(&[10, 11, 12, 13], 3), &report(0, 1)),
            Err(BenchError::EngineMismatch),
            "MLX results given as llama-server results"
        );
    }

    #[test]
    fn mlx_results_of_another_model_are_rejected() {
        let other_model = mlx(&[10, 11, 12, 13], 3).replace(
            "meta-llama/Llama-3.2-3B-Instruct",
            "meta-llama/Llama-3.2-1B-Instruct",
        );
        assert_eq!(
            read_mlx(&other_model, &report(0, 1)),
            Err(BenchError::EngineMismatch),
            "another model id"
        );
    }

    #[test]
    fn llama_bench_rates_come_from_the_prompt_and_deep_generation_tests() {
        assert_eq!(
            read_llama_bench(&llama_bench(4), &report(0, 1)),
            Ok(EngineResult {
                engine: Engine::LlamaCpp,
                version: "build 12977 (1579b0254)".to_owned(),
                prompt_tokens_per_s: 950.0,
                decode_tokens_per_s: 40.0,
                peak_memory_bytes: None,
            }),
            "pp4 at depth 0 and tg3 at depth 4, medians of samples_ts"
        );
        assert_eq!(
            read_llama_bench(&llama_bench(2), &report(0, 1)),
            Err(BenchError::EngineMismatch),
            "no generation test at the prompt depth"
        );
    }

    #[test]
    fn engine_ratios_divide_foundry_by_the_engine() {
        let result = |decode_tokens_per_s| EngineResult {
            engine: Engine::LlamaCpp,
            version: "build 1 (a)".to_owned(),
            prompt_tokens_per_s: 400.0,
            decode_tokens_per_s,
            peak_memory_bytes: None,
        };
        assert_eq!(
            compare_engine(&report(0, 1), result(20.0)),
            EngineComparison {
                result: result(20.0),
                prompt_ratio: Some(0.25),
                decode_ratio: Some(0.25),
            },
            "Foundry at 100 and 5 tokens per second"
        );
        assert_eq!(
            compare_engine(&report(0, 1), result(0.0)).decode_ratio,
            None,
            "zero engine rate"
        );
    }
}
