use std::str::FromStr;

use serde::Deserialize;
use serde_json::Value;
use tracing::error;

use crate::bench::error::BenchError;

const PERCENT: f64 = 100.0;

/// The fields of a `report.json` that a comparison reads. Throughputs must be
/// present, even as `null`, so that a report of an older schema is rejected
/// instead of compared as empty.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct ReportView {
    metadata: MetadataView,
    config: Value,
    prompt_ids: Vec<Vec<u32>>,
    metrics: MetricsView,
    #[serde(default)]
    peak_memory_bytes: Option<f64>,
}

impl ReportView {
    pub(super) fn model_id(&self) -> &str { &self.metadata.model_id }

    pub(super) fn config(&self) -> &Value { &self.config }

    pub(super) fn prompt_ids(&self) -> &[Vec<u32>] { &self.prompt_ids }

    pub(super) fn prompt_tokens_per_s_p50(&self) -> Option<f64> {
        self.metrics.prompt_tokens_per_s.map(|summary| summary.p50)
    }

    pub(super) fn decode_tokens_per_s_p50(&self) -> Option<f64> {
        self.metrics.decode_tokens_per_s.map(|summary| summary.p50)
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
struct MetadataView {
    model_id: String,
    device: String,
    device_name: String,
}

#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
struct MetricsView {
    #[serde(deserialize_with = "Option::deserialize")]
    prompt_tokens_per_s: Option<SummaryView>,
    #[serde(deserialize_with = "Option::deserialize")]
    decode_tokens_per_s: Option<SummaryView>,
}

#[derive(Debug, Clone, Copy, PartialEq, Deserialize)]
struct SummaryView {
    p50: f64,
}

impl FromStr for ReportView {
    type Err = BenchError;

    fn from_str(json: &str) -> Result<Self, Self::Err> {
        serde_json::from_str(json).map_err(|error| {
            error!(message = "Benchmark report does not follow the report schema.", %error);
            BenchError::ReportSchema
        })
    }
}

/// Largest throughput drop, in percent of the baseline, that still passes.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RegressionThreshold(f64);

impl RegressionThreshold {
    pub fn percent(self) -> f64 { self.0 }
}

impl TryFrom<f64> for RegressionThreshold {
    type Error = BenchError;

    fn try_from(percent: f64) -> Result<Self, Self::Error> {
        if !(0.0..PERCENT).contains(&percent) {
            error!(
                message = "Regression threshold is not a percentage in [0, 100).",
                percent
            );
            return Err(BenchError::RegressionThreshold);
        }
        Ok(Self(percent))
    }
}

impl FromStr for RegressionThreshold {
    type Err = BenchError;

    fn from_str(percent: &str) -> Result<Self, Self::Err> {
        percent
            .parse::<f64>()
            .map_err(|error| {
                error!(message = "Regression threshold is not a number.", percent, %error);
                BenchError::RegressionThreshold
            })
            .and_then(Self::try_from)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Metric {
    PromptTokensPerS,
    DecodeTokensPerS,
    PeakMemoryBytes,
}

impl Metric {
    pub fn name(self) -> &'static str {
        match self {
            Self::PromptTokensPerS => "prompt_tokens_per_s.p50",
            Self::DecodeTokensPerS => "decode_tokens_per_s.p50",
            Self::PeakMemoryBytes => "peak_memory_bytes",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Verdict {
    Pass,
    Regression,
    NotComparable,
    // Reported without threshold.
    Info,
}

impl Verdict {
    pub fn name(self) -> &'static str {
        match self {
            Self::Pass => "pass",
            Self::Regression => "regression",
            Self::NotComparable => "not comparable",
            Self::Info => "info",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MetricComparison {
    pub metric: Metric,
    pub baseline: Option<f64>,
    pub current: Option<f64>,
    pub change_percent: Option<f64>,
    pub verdict: Verdict,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Comparison {
    pub metrics: Vec<MetricComparison>,
}

impl Comparison {
    pub fn has_regression(&self) -> bool {
        self.metrics
            .iter()
            .any(|metric| metric.verdict == Verdict::Regression)
    }
}

pub fn compare(
    baseline: &ReportView,
    current: &ReportView,
    threshold: RegressionThreshold,
) -> Result<Comparison, BenchError> {
    if baseline.metadata != current.metadata || baseline.config != current.config {
        error!(
            message = "Benchmark reports differ in model, device or configuration.",
            baseline_model = baseline.metadata.model_id,
            current_model = current.metadata.model_id,
            baseline_device = baseline.metadata.device,
            current_device = current.metadata.device,
            baseline_device_name = baseline.metadata.device_name,
            current_device_name = current.metadata.device_name,
            baseline_config = %baseline.config,
            current_config = %current.config,
        );
        return Err(BenchError::IncomparableReports);
    }
    let p50 = |summary: Option<SummaryView>| summary.map(|summary| summary.p50);
    let throughput = |metric, baseline: Option<SummaryView>, current: Option<SummaryView>| {
        let comparison = metric_comparison(metric, p50(baseline), p50(current));
        let verdict = match comparison.change_percent {
            None => Verdict::NotComparable,
            Some(change) if change < -threshold.percent() => Verdict::Regression,
            Some(_) => Verdict::Pass,
        };
        MetricComparison {
            verdict,
            ..comparison
        }
    };
    Ok(Comparison {
        metrics: vec![
            throughput(
                Metric::PromptTokensPerS,
                baseline.metrics.prompt_tokens_per_s,
                current.metrics.prompt_tokens_per_s,
            ),
            throughput(
                Metric::DecodeTokensPerS,
                baseline.metrics.decode_tokens_per_s,
                current.metrics.decode_tokens_per_s,
            ),
            metric_comparison(
                Metric::PeakMemoryBytes,
                baseline.peak_memory_bytes,
                current.peak_memory_bytes,
            ),
        ],
    })
}

fn metric_comparison(
    metric: Metric,
    baseline: Option<f64>,
    current: Option<f64>,
) -> MetricComparison {
    let change_percent = baseline
        .zip(current)
        .filter(|&(baseline, current)| {
            baseline > 0.0 && baseline.is_finite() && current.is_finite()
        })
        .map(|(baseline, current)| (current - baseline) / baseline * PERCENT);
    MetricComparison {
        metric,
        baseline,
        current,
        change_percent,
        verdict: Verdict::Info,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use crate::bench::compare::{
        Comparison,
        Metric,
        MetricComparison,
        RegressionThreshold,
        ReportView,
        Verdict,
        compare,
    };
    use crate::bench::error::BenchError;

    fn report(
        prompt_p50: Option<f64>,
        decode_p50: Option<f64>,
        peak_memory_bytes: Option<u32>,
    ) -> serde_json::Value {
        json!({
            "metadata": {
                "git_commit": null,
                "test_time": "2026-12-07T10:00:00Z",
                "device": "test-backend",
                "device_name": "Apple M4 Pro",
                "model_id": "meta-llama/Llama-3.2-3B-Instruct",
                "model_bytes": 6_425_499_648_u64,
                "model_parameter_count": 3_212_749_824_u64
            },
            "config": {"prompt_token_count": 512, "new_token_count": 128, "seed": 0},
            "prompt_ids": [[1, 2, 3]],
            "metrics": {
                "prompt_tokens_per_s": prompt_p50.map(|p50| json!({"p50": p50, "mean": p50})),
                "decode_tokens_per_s": decode_p50.map(|p50| json!({"p50": p50, "mean": p50}))
            },
            "peak_memory_bytes": peak_memory_bytes
        })
    }

    fn view(report: &serde_json::Value) -> ReportView {
        report
            .to_string()
            .parse()
            .expect("hand-written report follows the schema")
    }

    fn threshold(percent: f64) -> RegressionThreshold {
        RegressionThreshold::try_from(percent).expect("threshold is a valid percentage")
    }

    #[test]
    fn compare_gives_changes_and_verdicts_per_metric() {
        struct BaselineCurrentExpectedCase<T0, T1, T2> {
            baseline: T0,
            current: T1,
            expected: T2,
        }
        [
            BaselineCurrentExpectedCase {
                baseline: (Some(100.0), Some(10.0), Some(1000)),
                current: (Some(150.0), Some(12.0), Some(900)),
                expected: [
                    (Some(50.0), Verdict::Pass),
                    (Some(20.0), Verdict::Pass),
                    (Some(-10.0), Verdict::Info),
                ],
            },
            BaselineCurrentExpectedCase {
                baseline: (Some(100.0), Some(100.0), None),
                current: (Some(95.1), Some(94.9), None),
                expected: [
                    (Some(-4.900_000_000_000_006), Verdict::Pass),
                    (Some(-5.099_999_999_999_994), Verdict::Regression),
                    (None, Verdict::Info),
                ],
            },
            BaselineCurrentExpectedCase {
                baseline: (Some(100.0), None, Some(1000)),
                current: (Some(95.0), Some(10.0), None),
                expected: [
                    (Some(-5.0), Verdict::Pass),
                    (None, Verdict::NotComparable),
                    (None, Verdict::Info),
                ],
            },
            BaselineCurrentExpectedCase {
                baseline: (Some(0.0), Some(10.0), Some(1000)),
                current: (Some(10.0), Some(10.0), Some(1000)),
                expected: [
                    (None, Verdict::NotComparable),
                    (Some(0.0), Verdict::Pass),
                    (Some(0.0), Verdict::Info),
                ],
            },
        ]
        .into_iter()
        .for_each(
            |BaselineCurrentExpectedCase {
                 baseline,
                 current,
                 expected,
             }| {
                let metric_names = [
                    Metric::PromptTokensPerS,
                    Metric::DecodeTokensPerS,
                    Metric::PeakMemoryBytes,
                ];
                let values = |(prompt, decode, memory): (Option<f64>, Option<f64>, Option<u32>)| {
                    [prompt, decode, memory.map(f64::from)]
                };
                let expected = Comparison {
                    metrics: metric_names
                        .into_iter()
                        .zip(values(baseline))
                        .zip(values(current))
                        .zip(expected)
                        .map(
                            |(((metric, baseline), current), (change_percent, verdict))| {
                                MetricComparison {
                                    metric,
                                    baseline,
                                    current,
                                    change_percent,
                                    verdict,
                                }
                            },
                        )
                        .collect(),
                };
                assert_eq!(
                    compare(
                        &view(&report(baseline.0, baseline.1, baseline.2)),
                        &view(&report(current.0, current.1, current.2)),
                        threshold(5.0),
                    ),
                    Ok(expected),
                    "baseline {baseline:?}, current {current:?}"
                );
            },
        );
    }

    #[test]
    fn comparison_has_a_regression_only_with_a_regressed_metric() {
        let baseline = view(&report(Some(100.0), Some(10.0), None));
        let has_regression = |current: &serde_json::Value| {
            compare(&baseline, &view(current), threshold(5.0))
                .map(|comparison| comparison.has_regression())
        };
        assert_eq!(
            has_regression(&report(Some(100.0), Some(10.0), None)),
            Ok(false),
            "a report compared with itself passes"
        );
        assert_eq!(
            has_regression(&report(Some(100.0), Some(9.0), None)),
            Ok(true),
            "decode -10 % fails"
        );
        assert_eq!(
            has_regression(&report(None, None, None)),
            Ok(false),
            "null metrics are not comparable and do not fail"
        );
    }

    #[test]
    fn compare_rejects_reports_of_different_runs() {
        let baseline = report(Some(100.0), Some(10.0), None);
        [
            ("/metadata/model_id", json!("a/b")),
            ("/metadata/device", json!("other")),
            ("/metadata/device_name", json!("Apple M4 Max")),
            ("/config/prompt_token_count", json!(128)),
        ]
        .into_iter()
        .for_each(|(pointer, value)| {
            let mut current = baseline.clone();
            *current
                .pointer_mut(pointer)
                .expect("pointer names a field of the report") = value;
            assert_eq!(
                compare(&view(&baseline), &view(&current), threshold(5.0)),
                Err(BenchError::IncomparableReports),
                "reports differ at {pointer}"
            );
        });
    }

    #[test]
    fn report_without_current_throughput_fields_is_rejected() {
        let mut report = report(Some(100.0), Some(10.0), None);
        let metrics = report
            .get_mut("metrics")
            .and_then(serde_json::Value::as_object_mut)
            .expect("report has metrics");
        metrics.remove("decode_tokens_per_s");
        assert_eq!(
            report.to_string().parse::<ReportView>(),
            Err(BenchError::ReportSchema),
            "a report of the 2026-10-18 schema has no decode_tokens_per_s"
        );
    }

    #[test]
    fn regression_threshold_accepts_percentages_only() {
        struct TextExpectedCase<T0, T1> {
            text: T0,
            expected: T1,
        }
        [
            TextExpectedCase {
                text: "5",
                expected: Ok(5.0),
            },
            TextExpectedCase {
                text: "0",
                expected: Ok(0.0),
            },
            TextExpectedCase {
                text: "2.5",
                expected: Ok(2.5),
            },
            TextExpectedCase {
                text: "-1",
                expected: Err(BenchError::RegressionThreshold),
            },
            TextExpectedCase {
                text: "100",
                expected: Err(BenchError::RegressionThreshold),
            },
            TextExpectedCase {
                text: "NaN",
                expected: Err(BenchError::RegressionThreshold),
            },
            TextExpectedCase {
                text: "five",
                expected: Err(BenchError::RegressionThreshold),
            },
        ]
        .into_iter()
        .for_each(
            |TextExpectedCase {
                 text,
                 expected,
             }| {
                assert_eq!(
                    text.parse::<RegressionThreshold>()
                        .map(RegressionThreshold::percent),
                    expected,
                    "threshold {text:?}"
                );
            },
        );
    }
}
