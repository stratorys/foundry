use std::fmt::Write;
use std::fs;
use std::path::Path;

use chrono::{
    DateTime,
    Utc,
};
use minijinja::syntax::SyntaxConfig;
use minijinja::{
    Environment,
    Error,
    ErrorKind,
    Value,
    context,
};
use serde::Deserialize;
use tracing::error;

use crate::tokenizer::error::ChatTemplateError;

const TOKENIZER_CONFIG_FILE: &str = "tokenizer_config.json";
const MAX_TOKENIZER_CONFIG_BYTES: u64 = 16 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
}

impl Role {
    fn as_str(self) -> &'static str {
        match self {
            Self::System => "system",
            Self::User => "user",
            Self::Assistant => "assistant",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Message {
    pub role: Role,
    pub content: String,
}

pub struct ChatTemplate {
    source: String,
    bos_token: Option<String>,
}

#[derive(Deserialize)]
struct TokenizerConfig {
    #[serde(default)]
    chat_template: Option<String>,
    #[serde(default)]
    bos_token: Option<String>,
}

impl ChatTemplate {
    pub fn open(directory: &Path) -> Result<Self, ChatTemplateError> {
        let path = directory.join(TOKENIZER_CONFIG_FILE);
        let read_error = |error| {
            error!(
                message = "Reading the tokenizer config failed.",
                path = %path.display(),
                %error,
            );
            ChatTemplateError::Read
        };
        let bytes = fs::metadata(&path).map_err(read_error)?.len();
        if bytes > MAX_TOKENIZER_CONFIG_BYTES {
            error!(
                message = "Tokenizer config exceeds the maximum size.",
                path = %path.display(),
                bytes,
                max_bytes = MAX_TOKENIZER_CONFIG_BYTES,
            );
            return Err(ChatTemplateError::TooLarge);
        }
        Self::from_config(&fs::read(&path).map_err(read_error)?)
    }

    pub fn from_config(json: &[u8]) -> Result<Self, ChatTemplateError> {
        let config: TokenizerConfig = serde_json::from_slice(json).map_err(|error| {
            error!(message = "Tokenizer config is not valid JSON.", %error);
            ChatTemplateError::Parse
        })?;
        let Some(source) = config.chat_template else {
            error!(message = "Tokenizer config has no chat template.");
            return Err(ChatTemplateError::NoTemplate);
        };
        template_environment()?
            .template_from_str(&source)
            .map_err(syntax_error)?;
        Ok(Self {
            source,
            bos_token: config.bos_token,
        })
    }

    // `now` is UTC, while transformers formats the local time: the rendered
    // date can differ from transformers around midnight.
    pub fn render(
        &self,
        messages: &[Message],
        add_generation_prompt: bool,
        now: DateTime<Utc>,
    ) -> Result<String, ChatTemplateError> {
        let environment = template_environment()?;
        let template = environment
            .template_from_str(&self.source)
            .map_err(syntax_error)?;
        let messages: Vec<Value> = messages
            .iter()
            .map(|message| {
                context! {
                    role => message.role.as_str(),
                    content => message.content.as_str(),
                }
            })
            .collect();
        let bos_token = self
            .bos_token
            .as_deref()
            .map_or(Value::UNDEFINED, Value::from);
        let strftime_now = Value::from_function(move |format: String| format_time(now, &format));
        template
            .render(context! {
                messages,
                add_generation_prompt,
                bos_token,
                strftime_now,
            })
            .map_err(|error| {
                error!(message = "Rendering the chat template failed.", %error);
                ChatTemplateError::Render
            })
    }
}

// transformers compiles chat templates with trim_blocks and lstrip_blocks.
fn template_environment<'source>() -> Result<Environment<'source>, ChatTemplateError> {
    let syntax = SyntaxConfig::builder()
        .trim_blocks(true)
        .lstrip_blocks(true)
        .build()
        .map_err(syntax_error)?;
    let mut environment = Environment::new();
    environment.set_syntax(syntax);
    environment.add_function("raise_exception", raise_exception);
    Ok(environment)
}

fn syntax_error(error: Error) -> ChatTemplateError {
    error!(message = "Chat template has invalid syntax.", %error);
    ChatTemplateError::Syntax
}

fn raise_exception(message: String) -> Result<Value, Error> {
    Err(Error::new(ErrorKind::InvalidOperation, message))
}

fn format_time(
    now: DateTime<Utc>,
    format: &str,
) -> Result<String, Error> {
    let mut formatted = String::new();
    write!(formatted, "{}", now.format(format)).map_err(|error| {
        Error::new(
            ErrorKind::InvalidOperation,
            format!("strftime format {format:?} is invalid: {error}"),
        )
    })?;
    Ok(formatted)
}

#[cfg(test)]
mod tests {
    use chrono::NaiveDate;
    use hf_hub::HFClientSync;
    use serde_json::json;

    use crate::tokenizer::{
        ChatTemplate,
        ChatTemplateError,
        Message,
        Role,
        Tokenizer,
    };

    #[test]
    fn template_renders_messages_date_and_generation_prompt_like_transformers() {
        // The newline after each block tag is removed (trim_blocks) and the
        // indentation before `{% if %}` is stripped (lstrip_blocks).
        let template = "{{ bos_token }}\n{% for message in messages %}\n[{{ message['role'] }}] \
                        {{ message['content'] | trim }}\n{% endfor %}\n    {% if \
                        add_generation_prompt %}[assistant] {% endif %}{{ strftime_now('%d %b \
                        %Y') }}";
        let config = json!({ "chat_template": template, "bos_token": "<s>" }).to_string();
        let chat_template =
            ChatTemplate::from_config(config.as_bytes()).expect("the config is valid");
        let now = NaiveDate::from_ymd_opt(2026, 12, 6)
            .and_then(|date| date.and_hms_opt(12, 0, 0))
            .expect("the date is valid")
            .and_utc();
        let messages = [
            Message {
                role: Role::System,
                content: "  Be brief. ".to_owned(),
            },
            Message {
                role: Role::User,
                content: "Hi".to_owned(),
            },
        ];
        assert_eq!(
            [true, false].map(|add_generation_prompt| {
                chat_template.render(&messages, add_generation_prompt, now)
            }),
            [
                Ok("<s>\n[system] Be brief.\n[user] Hi\n[assistant] 06 Dec 2026".to_owned()),
                Ok("<s>\n[system] Be brief.\n[user] Hi\n06 Dec 2026".to_owned()),
            ],
            "with then without the generation prompt"
        );
    }

    #[test]
    fn invalid_configs_and_failing_templates_are_rejected() {
        let now = NaiveDate::from_ymd_opt(2026, 12, 6)
            .and_then(|date| date.and_hms_opt(0, 0, 0))
            .expect("the date is valid")
            .and_utc();
        let raising =
            json!({ "chat_template": "{{ raise_exception('no system role') }}" }).to_string();
        assert_eq!(
            [
                ChatTemplate::from_config(b"{").err(),
                ChatTemplate::from_config(br#"{ "bos_token": "<s>" }"#).err(),
                ChatTemplate::from_config(br#"{ "chat_template": "{% if %}" }"#).err(),
                ChatTemplate::from_config(raising.as_bytes())
                    .and_then(|chat_template| chat_template.render(&[], true, now))
                    .err(),
            ],
            [
                Some(ChatTemplateError::Parse),
                Some(ChatTemplateError::NoTemplate),
                Some(ChatTemplateError::Syntax),
                Some(ChatTemplateError::Render),
            ],
            "truncated JSON, no template, invalid syntax, then raise_exception"
        );
    }

    #[test]
    #[ignore = "needs meta-llama/Llama-3.2-3B-Instruct in the Hugging Face cache"]
    fn llama_3_chat_template_matches_transformers() {
        let directory = HFClientSync::new()
            .expect("the Hugging Face client starts")
            .model("meta-llama", "Llama-3.2-3B-Instruct")
            .snapshot_download()
            .local_files_only(true)
            .send()
            .expect("the model is in the Hugging Face cache");
        let chat_template = ChatTemplate::open(&directory).expect("the chat template is valid");
        let tokenizer = Tokenizer::open(&directory).expect("tokenizer.json is valid");
        let now = NaiveDate::from_ymd_opt(2026, 12, 6)
            .and_then(|date| date.and_hms_opt(12, 0, 0))
            .expect("the date is valid")
            .and_utc();
        let messages = [
            Message {
                role: Role::System,
                content: "You are a helpful assistant.".to_owned(),
            },
            Message {
                role: Role::User,
                content: "Name three prime numbers.".to_owned(),
            },
        ];
        let text = chat_template
            .render(&messages, true, now)
            .expect("the template renders");
        assert_eq!(
            text,
            "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\nCutting Knowledge \
             Date: December 2023\nToday Date: 06 Dec 2026\n\nYou are a helpful \
             assistant.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nName three prime \
             numbers.<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n",
            "the rendered conversation"
        );
        // From transformers apply_chat_template(messages,
        // add_generation_prompt=True, date_string="06 Dec 2026").
        assert_eq!(
            tokenizer.encode(&text, false),
            Ok(vec![
                128000, 128006, 9125, 128007, 271, 38766, 1303, 33025, 2696, 25, 6790, 220, 2366,
                18, 198, 15724, 2696, 25, 220, 2705, 3799, 220, 2366, 21, 271, 2675, 527, 264,
                11190, 18328, 13, 128009, 128006, 882, 128007, 271, 678, 2380, 10461, 5219, 13,
                128009, 128006, 78191, 128007, 271
            ]),
            "transformers apply_chat_template IDs"
        );
    }
}
