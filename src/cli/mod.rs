mod chat;
mod command;
mod error;
mod execution;
mod text;

use std::fmt;
use std::num::NonZeroU32;
use std::path::PathBuf;
use std::str::FromStr;

use clap::{
    Args,
    Parser,
    Subcommand,
};
use foundry::backends::{
    Backend,
    BackendError,
    DeviceTask,
    run_on,
};
use foundry::bench::{
    RegressionThreshold,
    TimingScope,
};
use foundry::generate::SamplingOverrides;
use foundry::graph::TraceDevice;
use foundry::nn::{
    Device,
    ProfileMode,
};
use tracing::error;

use self::chat::chat_command;
use self::command::{
    bench_command,
    bench_compare_command,
    download,
    eval_command,
    run,
};
pub use self::error::CliError;
use self::error::ModelIdError;
use self::execution::{
    Eager,
    Execution,
    ExecutionMode,
    Graph,
};
use self::text::generate_command;

#[derive(Parser)]
#[command(about = "Foundry LLM inference engine.")]
pub struct Cli {
    #[command(subcommand)]
    pub command: Command,
    #[arg(
        long,
        global = true,
        help = "Device backend, among those compiled in; defaults to the first one."
    )]
    pub device: Option<Backend>,
    #[arg(
        long,
        global = true,
        value_enum,
        default_value = "eager",
        help = "Run each primitive when the model calls it (eager), or capture each forward pass \
                as a graph and execute it (graph)."
    )]
    pub execution: ExecutionMode,
}

#[derive(Debug, PartialEq, Subcommand)]
pub enum Command {
    #[command(
        about = "Download the files Foundry reads from a Hugging Face model repository into the \
                 Hugging Face cache."
    )]
    Download {
        #[arg(help = "Hugging Face repository id, as owner/name.")]
        model: ModelId,
    },
    #[command(
        about = "Generate token IDs greedily from prompt token IDs on the selected device and \
                 print them as JSON."
    )]
    Run {
        #[arg(long, help = "Hugging Face repository id, as owner/name.")]
        model: ModelId,
        #[arg(
            long,
            value_delimiter = ',',
            required = true,
            help = "Prompt token IDs, comma-separated."
        )]
        prompt_ids: Vec<u32>,
        #[arg(long, help = "Maximum number of generated tokens.")]
        max_new_tokens: usize,
    },
    #[command(
        about = "Generate a reply to a prompt on the selected device and print the text as it is \
                 generated."
    )]
    Generate(GenerateArgs),
    #[command(
        about = "Chat with a model on the selected device; /reset starts over, /exit or end of \
                 input quits."
    )]
    Chat(ChatArgs),
    #[command(
        about = "Benchmark prefill and greedy decode on random token IDs and write report.json."
    )]
    Bench(BenchArgs),
    #[command(
        about = "Compare the throughputs of a benchmark report with a baseline report and fail on \
                 a regression beyond the threshold."
    )]
    BenchCompare(BenchCompareArgs),
    #[command(
        about = "Compare each submodule with reference activations on the selected device and \
                 write eval.json."
    )]
    Eval(EvalArgs),
}

#[derive(Debug, PartialEq, Args)]
pub struct GenerateArgs {
    #[arg(help = "Hugging Face repository id, as owner/name.")]
    model: ModelId,
    #[arg(long, help = "User message.")]
    prompt: String,
    #[arg(long, help = "System message, placed before the user message.")]
    system: Option<String>,
    #[arg(
        long,
        conflicts_with = "system",
        help = "Encode the prompt as is, with the BOS token, without the chat template."
    )]
    raw: bool,
    #[arg(
        long,
        default_value_t = 256,
        help = "Maximum number of generated tokens."
    )]
    max_new_tokens: usize,
    #[command(flatten)]
    sampling: SamplingArgs,
}

#[derive(Debug, PartialEq, Args)]
pub struct ChatArgs {
    #[arg(help = "Hugging Face repository id, as owner/name.")]
    model: ModelId,
    #[arg(long, help = "System message, placed before the conversation.")]
    system: Option<String>,
    #[arg(
        long,
        default_value_t = 4096,
        help = "Tokens kept in the key-value cache, capped by the model context length."
    )]
    max_context: usize,
    #[arg(
        long,
        default_value_t = 1024,
        help = "Maximum number of generated tokens per reply."
    )]
    max_new_tokens: usize,
    #[command(flatten)]
    sampling: SamplingArgs,
}

#[derive(Debug, PartialEq, Args)]
pub struct SamplingArgs {
    #[arg(
        long,
        conflicts_with_all = ["temperature", "top_k", "top_p", "min_p", "repetition_penalty", "seed"],
        help = "Pick the most likely token at each step."
    )]
    greedy: bool,
    #[arg(
        long,
        help = "Sampling temperature; any sampling option turns sampling on."
    )]
    temperature: Option<f32>,
    #[arg(long, help = "Keep the K most likely tokens; 0 keeps all.")]
    top_k: Option<usize>,
    #[arg(
        long,
        help = "Keep the smallest set of tokens whose probability reaches P."
    )]
    top_p: Option<f32>,
    #[arg(
        long,
        help = "Drop tokens below P times the probability of the most likely one."
    )]
    min_p: Option<f32>,
    #[arg(
        long,
        help = "Penalty for tokens already in the prompt or the reply; 1 disables it."
    )]
    repetition_penalty: Option<f32>,
    #[arg(
        long,
        help = "Seed of the random sampling; drawn from the clock when absent."
    )]
    seed: Option<u64>,
}

impl SamplingArgs {
    fn overrides(&self) -> SamplingOverrides {
        SamplingOverrides {
            temperature: self.temperature,
            top_k: self.top_k,
            top_p: self.top_p,
            min_p: self.min_p,
            repetition_penalty: self.repetition_penalty,
        }
    }
}

#[derive(Debug, PartialEq, Eq, Args)]
pub struct BenchArgs {
    #[arg(long, help = "Hugging Face repository id, as owner/name.")]
    model: ModelId,
    #[arg(
        long,
        required_unless_present = "prompt",
        conflicts_with = "prompt",
        help = "Random prompt tokens processed in one prefill; 0 benchmarks generation only."
    )]
    prompt_tokens: Option<u32>,
    #[arg(
        long,
        help = "User message rendered with the chat template, instead of random prompt tokens."
    )]
    prompt: Option<String>,
    #[arg(
        long,
        requires = "prompt",
        conflicts_with = "prompt_tokens",
        help = "System message, placed before the user message of --prompt."
    )]
    system: Option<String>,
    #[arg(
        long,
        help = "Exactly N new tokens, including the prefill output; 0 measures only prompt \
                processing."
    )]
    new_tokens: u32,
    #[arg(
        long,
        value_enum,
        default_value = "generation",
        help = "Time forwards through logits or generation through host token availability."
    )]
    timing_scope: TimingScope,
    #[arg(
        long,
        default_value_t = 0,
        help = "Tokens filled into the cache before each measured run."
    )]
    depth: u32,
    #[arg(long, default_value_t = 1, help = "Minimum number of warmup runs.")]
    warmup_runs: u32,
    #[arg(
        long,
        default_value_t = 0,
        help = "Minimum warmup duration in milliseconds."
    )]
    warmup_ms: u64,
    #[arg(long, default_value = "10", help = "Number of measured runs.")]
    runs: NonZeroU32,
    #[arg(
        long,
        default_value = "1",
        help = "Sequences generated together, each with its own random prompt of the same length."
    )]
    batch_size: NonZeroU32,
    #[arg(long, default_value_t = 0, help = "Seed of the random token IDs.")]
    seed: u64,
    #[arg(
        long,
        value_enum,
        help = "Record device dispatches, allocations and device busy time per step; steps keeps \
                execution unchanged, kernels also times each kernel with one dispatch per \
                submission, which slows wall times."
    )]
    profile: Option<ProfileMode>,
    #[arg(long, help = "Directory that receives report.json.")]
    out: PathBuf,
}

#[derive(Debug, PartialEq, Args)]
pub struct BenchCompareArgs {
    #[arg(long, help = "Baseline report.json.")]
    baseline: PathBuf,
    #[arg(
        long,
        help = "Current report.json, measured with the same model, device and options."
    )]
    current: PathBuf,
    #[arg(
        long,
        default_value = "5",
        help = "Largest drop of a median throughput, in percent of the baseline, that passes."
    )]
    max_regression: RegressionThreshold,
    #[arg(
        long,
        help = "MLX results written by tools/reference/mlx_bench.py from the current report."
    )]
    mlx: Option<PathBuf>,
    #[arg(
        long,
        help = "llama-bench JSON written by tools/reference/llama_cpp_bench.sh on the current \
                report's scenario."
    )]
    llama_cpp: Option<PathBuf>,
    #[arg(
        long,
        help = "llama-server results written by tools/reference/llama_server_bench.py from the \
                current report."
    )]
    llama_server: Option<PathBuf>,
}

#[derive(Debug, PartialEq, Eq, Args)]
pub struct EvalArgs {
    #[arg(long, help = "Hugging Face repository id, as owner/name.")]
    model: ModelId,
    #[arg(
        long = "reference",
        required = true,
        help = "Reference directory holding generation.json, last_logits.safetensors and, for at \
                least one reference, activations.safetensors. Repeatable."
    )]
    references: Vec<PathBuf>,
    #[arg(long, help = "Directory that receives eval.json.")]
    out: PathBuf,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ModelId {
    owner: String,
    name: String,
}

impl FromStr for ModelId {
    type Err = ModelIdError;

    fn from_str(model: &str) -> Result<Self, Self::Err> {
        match model.split_once('/') {
            Some((owner, name)) if !owner.is_empty() && !name.is_empty() && !name.contains('/') => {
                Ok(Self {
                    owner: owner.to_owned(),
                    name: name.to_owned(),
                })
            }
            _ => {
                error!(message = "Model id is not of the form owner/name.", model);
                Err(ModelIdError)
            }
        }
    }
}

impl fmt::Display for ModelId {
    fn fmt(
        &self,
        formatter: &mut fmt::Formatter<'_>,
    ) -> fmt::Result {
        write!(formatter, "{}/{}", self.owner, self.name)
    }
}

pub fn execute(cli: Cli) -> Result<(), CliError> {
    match &cli.command {
        Command::Download {
            model,
        } => return download(model),
        Command::BenchCompare(args) => return bench_compare_command(args),
        Command::Run {
            ..
        }
        | Command::Generate(_)
        | Command::Chat(_)
        | Command::Bench(_)
        | Command::Eval(_) => {}
    }
    let backend = cli
        .device
        .or_else(Backend::default_compiled)
        .ok_or_else(|| {
            error!(message = "No backend is compiled in.");
            CliError::NoBackend
        })?;
    run_on(
        backend,
        CommandTask {
            command: cli.command,
            execution: cli.execution,
        },
    )
}

struct CommandTask {
    command: Command,
    execution: ExecutionMode,
}

impl DeviceTask for CommandTask {
    type Output = Result<(), CliError>;

    fn run<D: Device>(
        self,
        backend: Backend,
        open_device: impl FnOnce(Option<ProfileMode>) -> Result<D, BackendError>,
    ) -> Self::Output {
        let open = |profile| {
            open_device(profile).map_err(|error| {
                error!(message = "Creating the device failed.", %backend, %error);
                CliError::Device
            })
        };
        let device = backend.name();
        match self.execution {
            ExecutionMode::Eager => dispatch::<Eager<D>>(self.command, device, open),
            ExecutionMode::Graph => dispatch::<Graph<D>>(self.command, device, |profile| {
                open(profile).map(TraceDevice::new)
            }),
        }
    }
}

fn dispatch<X: Execution>(
    command: Command,
    device: &str,
    open: impl FnOnce(Option<ProfileMode>) -> Result<X::Device, CliError>,
) -> Result<(), CliError> {
    match command {
        Command::Download {
            model,
        } => download(&model),
        Command::Run {
            model,
            prompt_ids,
            max_new_tokens,
        } => run::<X>(|| open(None), device, &model, &prompt_ids, max_new_tokens),
        Command::Generate(args) => generate_command::<X>(|| open(None), device, &args),
        Command::Chat(args) => chat_command::<X>(|| open(None), &args),
        Command::Bench(args) => bench_command::<X>(|| open(args.profile), device, &args),
        Command::BenchCompare(args) => bench_compare_command(&args),
        Command::Eval(args) => eval_command::<X>(|| open(None), device, &args),
    }
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroU32;
    use std::path::PathBuf;

    use clap::error::ErrorKind;
    use clap::{
        CommandFactory,
        Parser,
    };
    use foundry::bench::{
        RegressionThreshold,
        TimingScope,
    };

    use crate::cli::error::ModelIdError;
    use crate::cli::execution::ExecutionMode;
    use crate::cli::{
        BenchArgs,
        BenchCompareArgs,
        Cli,
        Command,
        EvalArgs,
        ModelId,
    };

    #[test]
    fn model_id_parses_owner_and_name() {
        let model = "a/b".parse::<ModelId>();
        assert_eq!(
            model,
            Ok(ModelId {
                owner: "a".to_owned(),
                name: "b".to_owned(),
            }),
            "owner and name"
        );
        assert_eq!(
            model.map(|model| model.to_string()),
            Ok("a/b".to_owned()),
            "display gives back owner/name"
        );
    }

    #[test]
    fn model_id_rejects_malformed_values() {
        ["ab", "/b", "a/", "a/b/c", ""]
            .into_iter()
            .for_each(|model| {
                assert_eq!(
                    model.parse::<ModelId>(),
                    Err(ModelIdError),
                    "model id {model:?} is rejected"
                );
            });
    }

    #[test]
    fn cli_definition_is_consistent() { Cli::command().debug_assert(); }

    #[test]
    fn run_parses_model_prompt_ids_and_max_new_tokens() {
        assert_eq!(
            Cli::try_parse_from([
                "foundry",
                "run",
                "--model",
                "a/b",
                "--prompt-ids",
                "1,2,3",
                "--max-new-tokens",
                "4",
            ])
            .map(|cli| cli.command)
            .map_err(|error| error.kind()),
            Ok(Command::Run {
                model: ModelId {
                    owner: "a".to_owned(),
                    name: "b".to_owned(),
                },
                prompt_ids: vec![1, 2, 3],
                max_new_tokens: 4,
            }),
            "comma-separated prompt IDs"
        );
    }

    #[test]
    fn run_rejects_missing_prompt_ids() {
        assert_eq!(
            Cli::try_parse_from(["foundry", "run", "--model", "a/b", "--max-new-tokens", "4"])
                .map(|cli| cli.command)
                .map_err(|error| error.kind()),
            Err(ErrorKind::MissingRequiredArgument),
            "prompt IDs are required"
        );
    }

    #[test]
    fn bench_parses_counts_with_defaults() {
        let cli = Cli::try_parse_from(
            "foundry bench --model a/b --prompt-tokens 512 --new-tokens 128 --out reports"
                .split_whitespace(),
        );
        assert_eq!(
            cli.map(|cli| cli.command).map_err(|e| e.kind()),
            Ok(Command::Bench(BenchArgs {
                model: ModelId {
                    owner: "a".to_owned(),
                    name: "b".to_owned()
                },
                prompt_tokens: Some(512),
                prompt: None,
                system: None,
                new_tokens: 128,
                timing_scope: TimingScope::Generation,
                depth: 0,
                warmup_runs: 1,
                warmup_ms: 0,
                runs: NonZeroU32::new(10).expect("positive run count"),
                batch_size: NonZeroU32::MIN,
                seed: 0,
                profile: None,
                out: PathBuf::from("reports"),
            })),
            "exact generation with one warmup and ten runs"
        );
    }

    #[test]
    fn bench_parses_the_forward_scope() {
        let forward = Cli::try_parse_from(
            "foundry bench --model a/b --prompt-tokens 4 --out r --new-tokens 1 --timing-scope \
             forward"
                .split_whitespace(),
        );
        assert!(
            matches!(
                forward.map(|cli| cli.command),
                Ok(Command::Bench(BenchArgs {
                    timing_scope: TimingScope::Forward,
                    new_tokens: 1,
                    ..
                }))
            ),
            "forward and exact count parsed"
        );
    }

    #[test]
    fn bench_parses_the_batch_size() {
        let cli = Cli::try_parse_from(
            "foundry bench --model a/b --prompt-tokens 512 --new-tokens 128 --batch-size 8 --out \
             reports"
                .split_whitespace(),
        );
        let batch = cli
            .map(|cli| match cli.command {
                Command::Bench(args) => Some(args.batch_size),
                Command::Download {
                    ..
                }
                | Command::Run {
                    ..
                }
                | Command::Generate(_)
                | Command::Chat(_)
                | Command::BenchCompare(_)
                | Command::Eval(_) => None,
            })
            .map_err(|e| e.kind());
        assert_eq!(batch, Ok(NonZeroU32::new(8)), "batch of eight sequences");
    }

    #[test]
    fn execution_defaults_to_eager_and_accepts_graph_on_any_command() {
        let execution = |line: &str| {
            Cli::try_parse_from(line.split_whitespace())
                .map(|cli| cli.execution)
                .map_err(|e| e.kind())
        };
        assert_eq!(
            execution("foundry run --model a/b --prompt-ids 1 --max-new-tokens 1"),
            Ok(ExecutionMode::Eager),
            "eager by default"
        );
        assert_eq!(
            execution(
                "foundry --execution graph run --model a/b --prompt-ids 1 --max-new-tokens 1"
            ),
            Ok(ExecutionMode::Graph),
            "before the command"
        );
        assert_eq!(
            execution("foundry chat a/b --execution graph"),
            Ok(ExecutionMode::Graph),
            "after the command"
        );
        assert_eq!(
            execution("foundry --execution lazy chat a/b"),
            Err(ErrorKind::InvalidValue),
            "an unknown mode"
        );
    }

    #[test]
    fn bench_compare_parses_reports_and_threshold() {
        let parse = |line: &str| {
            Cli::try_parse_from(line.split_whitespace())
                .map(|cli| cli.command)
                .map_err(|e| e.kind())
        };
        let args = |max_regression: f64| {
            Command::BenchCompare(BenchCompareArgs {
                baseline: PathBuf::from("a/report.json"),
                current: PathBuf::from("b/report.json"),
                max_regression: RegressionThreshold::try_from(max_regression)
                    .expect("threshold is a valid percentage"),
                mlx: None,
                llama_cpp: None,
                llama_server: None,
            })
        };
        assert_eq!(
            parse("foundry bench-compare --baseline a/report.json --current b/report.json"),
            Ok(args(5.0)),
            "default threshold of 5 %"
        );
        assert_eq!(
            parse(
                "foundry bench-compare --baseline a/report.json --current b/report.json \
                 --max-regression 2.5"
            ),
            Ok(args(2.5)),
            "explicit threshold"
        );
        assert_eq!(
            parse(
                "foundry bench-compare --baseline a/report.json --current b/report.json \
                 --max-regression 100"
            ),
            Err(ErrorKind::ValueValidation),
            "threshold of 100 % or more"
        );
        assert_eq!(
            parse("foundry bench-compare --baseline a/report.json"),
            Err(ErrorKind::MissingRequiredArgument),
            "current report missing"
        );
    }

    #[test]
    fn bench_parses_a_chat_prompt_instead_of_prompt_tokens() {
        let chat = Cli::try_parse_from([
            "foundry",
            "bench",
            "--model",
            "a/b",
            "--prompt",
            "Name three prime numbers.",
            "--system",
            "Be brief.",
            "--new-tokens",
            "128",
            "--out",
            "r",
        ])
        .map(|cli| match cli.command {
            Command::Bench(args) => Some((args.prompt_tokens, args.prompt, args.system)),
            Command::Download {
                ..
            }
            | Command::Run {
                ..
            }
            | Command::Generate(_)
            | Command::Chat(_)
            | Command::BenchCompare(_)
            | Command::Eval(_) => None,
        })
        .map_err(|e| e.kind());
        assert_eq!(
            chat,
            Ok(Some((
                None,
                Some("Name three prime numbers.".to_owned()),
                Some("Be brief.".to_owned())
            ))),
            "chat prompt and system message without prompt tokens"
        );
    }

    #[test]
    fn bench_rejects_missing_arguments() {
        for (options, expected) in [
            (
                "--prompt-tokens 1 --new-tokens 1",
                ErrorKind::MissingRequiredArgument,
            ),
            ("--out r", ErrorKind::MissingRequiredArgument),
            ("--new-tokens 1 --out r", ErrorKind::MissingRequiredArgument),
            (
                "--prompt-tokens 1 --prompt hi --new-tokens 1 --out r",
                ErrorKind::ArgumentConflict,
            ),
            (
                "--prompt-tokens 1 --system be --new-tokens 1 --out r",
                ErrorKind::ArgumentConflict,
            ),
            (
                "--system be --new-tokens 1 --out r",
                ErrorKind::MissingRequiredArgument,
            ),
        ] {
            let cli = Cli::try_parse_from(
                "foundry bench --model a/b"
                    .split_whitespace()
                    .chain(options.split_whitespace()),
            );
            assert_eq!(
                cli.err().map(|e| e.kind()),
                Some(expected),
                "invalid options {options}"
            );
        }
    }

    #[test]
    fn eval_parses_repeated_references() {
        assert_eq!(
            Cli::try_parse_from([
                "foundry",
                "eval",
                "--model",
                "a/b",
                "--reference",
                "fixtures/transformers",
                "--reference",
                "fixtures/mlx",
                "--out",
                "reports",
            ])
            .map(|cli| cli.command)
            .map_err(|error| error.kind()),
            Ok(Command::Eval(EvalArgs {
                model: ModelId {
                    owner: "a".to_owned(),
                    name: "b".to_owned(),
                },
                references: vec![
                    PathBuf::from("fixtures/transformers"),
                    PathBuf::from("fixtures/mlx")
                ],
                out: PathBuf::from("reports"),
            })),
            "two reference directories in the given order"
        );
    }

    #[test]
    fn eval_rejects_missing_references_or_out() {
        [
            vec!["foundry", "eval", "--model", "a/b", "--out", "r"],
            vec!["foundry", "eval", "--model", "a/b", "--reference", "ref"],
        ]
        .into_iter()
        .for_each(|args| {
            assert_eq!(
                Cli::try_parse_from(&args)
                    .map(|cli| cli.command)
                    .map_err(|error| error.kind()),
                Err(ErrorKind::MissingRequiredArgument),
                "args {args:?}"
            );
        });
    }
}
