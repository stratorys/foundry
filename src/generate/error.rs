#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum GenerateError {
    #[error("Batch holds no prompt.")]
    EmptyBatch,

    #[error("Prompt holds no token.")]
    EmptyPrompt,

    #[error("Prompts do not have the same length.")]
    RaggedBatch,

    #[error("Token count is not a multiple of the batch size.")]
    BatchMismatch,

    #[error("Token position overflows usize.")]
    PositionOverflow,

    #[error("Creating the key-value cache failed.")]
    Cache,

    #[error("Creating a generation input tensor failed.")]
    FromBytes,

    #[error("Model forward failed.")]
    Forward,

    #[error("Selecting the next token failed.")]
    NextToken,

    #[error("Next token bytes do not hold one u32 per sequence.")]
    TokenBytes,

    #[error("Reading the logits failed.")]
    Logits,

    #[error("Synchronizing device work failed.")]
    Synchronize,

    #[error("Sampling parameters are out of range.")]
    InvalidSampling,

    #[error("Prompt leaves no room in the cache for a new token.")]
    ContextFull,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum GenerationConfigError {
    #[error("Reading the generation config failed.")]
    Read,

    #[error("Generation config exceeds the maximum size.")]
    TooLarge,

    #[error("Generation config is not valid JSON.")]
    Parse,
}
