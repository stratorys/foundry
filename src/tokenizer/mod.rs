mod chat_template;
mod error;

use std::fs;
use std::path::Path;

use tracing::error;

pub use self::chat_template::{
    ChatTemplate,
    Message,
    Role,
};
pub use self::error::{
    ChatTemplateError,
    TokenizerError,
};

const TOKENIZER_FILE: &str = "tokenizer.json";
const MAX_TOKENIZER_BYTES: u64 = 100 * 1024 * 1024;
// Decoders emit it for the bytes of a character that is not complete yet.
const REPLACEMENT_CHARACTER: char = '\u{FFFD}';

pub struct Tokenizer {
    inner: tokenizers::Tokenizer,
}

impl Tokenizer {
    pub fn open(directory: &Path) -> Result<Self, TokenizerError> {
        let path = directory.join(TOKENIZER_FILE);
        let read_error = |error| {
            error!(
                message = "Reading the tokenizer failed.",
                path = %path.display(),
                %error,
            );
            TokenizerError::Read
        };
        let bytes = fs::metadata(&path).map_err(read_error)?.len();
        if bytes > MAX_TOKENIZER_BYTES {
            error!(
                message = "Tokenizer exceeds the maximum size.",
                path = %path.display(),
                bytes,
                max_bytes = MAX_TOKENIZER_BYTES,
            );
            return Err(TokenizerError::TooLarge);
        }
        Self::from_bytes(&fs::read(&path).map_err(read_error)?)
    }

    pub fn from_bytes(json: &[u8]) -> Result<Self, TokenizerError> {
        tokenizers::Tokenizer::from_bytes(json)
            .map(|inner| Self {
                inner,
            })
            .map_err(|error| {
                error!(message = "Tokenizer is not a valid tokenizer.json.", %error);
                TokenizerError::Parse
            })
    }

    pub fn encode(
        &self,
        text: &str,
        add_special_tokens: bool,
    ) -> Result<Vec<u32>, TokenizerError> {
        self.inner
            .encode(text, add_special_tokens)
            .map(|encoding| encoding.get_ids().to_vec())
            .map_err(|error| {
                error!(message = "Encoding the text failed.", text_bytes = text.len(), %error);
                TokenizerError::Encode
            })
    }

    pub fn decode(
        &self,
        ids: &[u32],
        skip_special_tokens: bool,
    ) -> Result<String, TokenizerError> {
        self.inner
            .decode(ids, skip_special_tokens)
            .map_err(|error| {
                error!(message = "Decoding the token IDs failed.", id_count = ids.len(), %error);
                TokenizerError::Decode
            })
    }

    pub fn incremental_decoder(
        &self,
        skip_special_tokens: bool,
    ) -> IncrementalDecoder<'_> {
        IncrementalDecoder {
            tokenizer: self,
            skip_special_tokens,
            ids: Vec::new(),
            prefix_len: 0,
        }
    }
}

// `ids` holds the last emitted chunk (`..prefix_len`) followed by the pending
// IDs. Decoding them together keeps the spacing that some decoders only produce
// between tokens.
pub struct IncrementalDecoder<'tokenizer> {
    tokenizer: &'tokenizer Tokenizer,
    skip_special_tokens: bool,
    ids: Vec<u32>,
    prefix_len: usize,
}

impl IncrementalDecoder<'_> {
    pub fn push(
        &mut self,
        id: u32,
    ) -> Result<Option<String>, TokenizerError> {
        self.ids.push(id);
        let prefix_ids = self.ids.get(..self.prefix_len).unwrap_or_default();
        let prefix_text = self
            .tokenizer
            .decode(prefix_ids, self.skip_special_tokens)?;
        let text = self.tokenizer.decode(&self.ids, self.skip_special_tokens)?;
        let is_complete = text.len() > prefix_text.len() && !text.ends_with(REPLACEMENT_CHARACTER);
        let Some(new_text) = text.get(prefix_text.len()..).filter(|_| is_complete) else {
            return Ok(None);
        };
        let new_text = new_text.to_owned();
        self.ids.drain(..self.prefix_len);
        self.prefix_len = self.ids.len();
        Ok(Some(new_text))
    }
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use hf_hub::HFClientSync;

    use crate::tokenizer::{
        Tokenizer,
        TokenizerError,
    };

    #[test]
    fn byte_level_tokenizer_round_trips_and_streams_only_complete_characters() {
        // Byte-level BPE without merges: U+00FC is the two bytes 0xC3 0xBC,
        // whose byte-level symbols are U+00C3 and U+00BC.
        let json = r#"{
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [],
            "normalizer": null,
            "pre_tokenizer": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": false
            },
            "post_processor": null,
            "decoder": {
                "type": "ByteLevel",
                "add_prefix_space": false,
                "trim_offsets": true,
                "use_regex": false
            },
            "model": {
                "type": "BPE",
                "dropout": null,
                "unk_token": null,
                "continuing_subword_prefix": null,
                "end_of_word_suffix": null,
                "fuse_unk": false,
                "byte_fallback": false,
                "ignore_merges": false,
                "vocab": { "h": 0, "i": 1, "\u00c3": 2, "\u00bc": 3 },
                "merges": []
            }
        }"#;
        let tokenizer = Tokenizer::from_bytes(json.as_bytes()).expect("the tokenizer is valid");
        assert_eq!(
            tokenizer.encode("hi\u{fc}", false),
            Ok(vec![0, 1, 2, 3]),
            "one token per byte"
        );
        assert_eq!(
            tokenizer.decode(&[0, 1, 2, 3], false),
            Ok("hi\u{fc}".to_owned()),
            "decoding gives back the text"
        );
        let mut decoder = tokenizer.incremental_decoder(false);
        assert_eq!(
            [0, 1, 2, 3].map(|id| decoder.push(id)),
            [
                Ok(Some("h".to_owned())),
                Ok(Some("i".to_owned())),
                Ok(None),
                Ok(Some("\u{fc}".to_owned())),
            ],
            "the first byte of U+00FC is held until the second arrives"
        );
    }

    #[test]
    #[ignore = "needs meta-llama/Llama-3.2-3B-Instruct in the Hugging Face cache"]
    fn llama_3_tokenizer_matches_known_ids_and_streams_the_exact_text() {
        let directory = HFClientSync::new()
            .expect("the Hugging Face client starts")
            .model("meta-llama", "Llama-3.2-3B-Instruct")
            .snapshot_download()
            .local_files_only(true)
            .send()
            .expect("the model is in the Hugging Face cache");
        let tokenizer = Tokenizer::open(&directory).expect("tokenizer.json is valid");
        // IDs shared with tiktoken cl100k_base; 128000 is <|begin_of_text|>.
        assert_eq!(
            [
                tokenizer.encode("Hello world", true),
                tokenizer.encode("system", false),
                tokenizer.encode("user", false),
            ],
            [Ok(vec![128_000, 9906, 1917]), Ok(vec![9125]), Ok(vec![882]),],
            "BOS then known word IDs"
        );
        assert_eq!(
            tokenizer.decode(&[128_006], false),
            Ok("<|start_header_id|>".to_owned()),
            "special tokens decode to their text when kept"
        );
        let text = "Lunch in Z\u{fc}rich costs 30\u{20ac}.";
        let ids = tokenizer.encode(text, false).expect("the text encodes");
        let mut decoder = tokenizer.incremental_decoder(false);
        let streamed = ids
            .iter()
            .map(|&id| decoder.push(id))
            .collect::<Result<Vec<Option<String>>, TokenizerError>>()
            .expect("every token decodes");
        assert_eq!(
            streamed
                .iter()
                .flatten()
                .map(String::as_str)
                .collect::<String>(),
            text,
            "streamed chunks rebuild the exact text"
        );
        assert_eq!(
            streamed
                .iter()
                .flatten()
                .filter(|chunk| chunk.contains('\u{FFFD}'))
                .count(),
            0,
            "no chunk holds a partial character"
        );
    }

    #[test]
    fn invalid_or_missing_tokenizer_is_rejected() {
        assert_eq!(
            Tokenizer::from_bytes(b"{").err(),
            Some(TokenizerError::Parse),
            "truncated JSON"
        );
        assert_eq!(
            Tokenizer::open(Path::new("/nonexistent/foundry/snapshot")).err(),
            Some(TokenizerError::Read),
            "a directory without tokenizer.json"
        );
    }
}
