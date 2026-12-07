#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum BenchError {
    #[error("Benchmark holds neither prompt nor generated tokens.")]
    NoToken,

    #[error("Chat prompt IDs do not match the prompt source and token count.")]
    ChatPrompt,

    #[error("Drawing a random token ID failed.")]
    Random,

    #[error("Creating the decoder failed.")]
    Decoder,

    #[error("Benchmark step failed.")]
    Step,

    #[error("Resetting the run memory peak failed.")]
    MemoryPeakReset,

    #[error("Batch size does not fit in usize.")]
    BatchSizeOverflow,

    #[error("Token position overflows usize.")]
    PositionOverflow,

    #[error("Step duration does not fit in u64 nanoseconds.")]
    DurationOverflow,

    #[error("Run count overflows u32.")]
    RunCountOverflow,

    #[error("Statistics need at least one sample.")]
    NoSample,

    #[error("Sample count does not fit in u32.")]
    SampleCountOverflow,

    #[error("Benchmark report does not follow the report schema.")]
    ReportSchema,

    #[error("Benchmark reports differ in model, device or configuration.")]
    IncomparableReports,

    #[error("Regression threshold is not a percentage in [0, 100).")]
    RegressionThreshold,

    #[error("Engine results do not follow the expected format.")]
    EngineSchema,

    #[error("Engine results do not follow the scenario of the Foundry report.")]
    EngineMismatch,
}
