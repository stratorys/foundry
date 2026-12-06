#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum TokenizerError {
    #[error("Reading the tokenizer failed.")]
    Read,

    #[error("Tokenizer exceeds the maximum size.")]
    TooLarge,

    #[error("Tokenizer is not a valid tokenizer.json.")]
    Parse,

    #[error("Encoding the text failed.")]
    Encode,

    #[error("Decoding the token IDs failed.")]
    Decode,
}
