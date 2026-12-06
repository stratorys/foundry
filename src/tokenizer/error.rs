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

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum ChatTemplateError {
    #[error("Reading the tokenizer config failed.")]
    Read,

    #[error("Tokenizer config exceeds the maximum size.")]
    TooLarge,

    #[error("Tokenizer config is not valid JSON.")]
    Parse,

    #[error("Tokenizer config has no chat template.")]
    NoTemplate,

    #[error("Chat template has invalid syntax.")]
    Syntax,

    #[error("Rendering the chat template failed.")]
    Render,
}
