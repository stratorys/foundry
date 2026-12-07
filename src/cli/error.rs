#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
#[error("Model id is not of the form owner/name.")]
pub struct ModelIdError;

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum CliError {
    #[error("Model cannot be resolved from the Hugging Face cache.")]
    Resolve,

    #[error(
        "Model repository is missing or access is denied. Check the model id, accept the model \
         license on its Hugging Face page, and set HF_TOKEN."
    )]
    ModelAccess,

    #[error("Downloading the model snapshot failed.")]
    Download,

    #[error("Opening the model weights failed.")]
    Weights,

    #[error("Opening the model config failed.")]
    Config,

    #[error("Measuring the model weights failed.")]
    WeightsSize,

    #[error("Writing the token IDs to stdout failed.")]
    Output,

    #[error("Creating the device failed.")]
    Device,

    #[error("No backend is compiled in.")]
    NoBackend,

    #[error("Loading the model failed.")]
    Load,

    #[error("Prompt and generated token counts overflow usize.")]
    SeqLenOverflow,

    #[error("Generation failed.")]
    Generate,

    #[error("Vocabulary size is zero or does not fit in u32.")]
    VocabSize,

    #[error("Token id is outside the vocabulary.")]
    TokenIdOutOfVocab,

    #[error("Benchmark failed.")]
    Bench,

    #[error("Writing the report failed.")]
    Report,

    #[error("Reading a reference failed.")]
    Reference,

    #[error("No reference holds layer activations.")]
    NoActivations,

    #[error("Evaluation failed.")]
    Eval,

    #[error("The model does not match a reference.")]
    EvalMismatch,

    #[error("System clock cannot be formatted as an RFC 3339 time.")]
    Timestamp,

    #[error("Using the tokenizer failed.")]
    Tokenizer,

    #[error("Rendering the chat template failed.")]
    ChatTemplate,

    #[error("Reading the generation config failed.")]
    GenerationConfig,

    #[error("Sampling parameters are out of range.")]
    Sampling,

    #[error("Prompt and generated tokens exceed the model context length.")]
    ContextTooLong,

    #[error("Reading the input failed.")]
    Input,

    #[error("Reading a benchmark report failed.")]
    ReportRead,

    #[error("Benchmark results cannot be compared.")]
    Incomparable,

    #[error("A throughput regressed beyond the threshold.")]
    Regression,
}
