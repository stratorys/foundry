use std::io::{
    BufRead,
    Read,
    Write,
};
use std::num::NonZeroU32;
use std::time::Duration;

use chrono::{
    DateTime,
    Utc,
};
use foundry::generate::{
    GenerateError,
    GenerationConfig,
    Sampling,
    Session,
};
use foundry::models::CausalLm;
use foundry::nn::Device;
use foundry::tokenizer::{
    ChatTemplate,
    Message,
    Role,
    Tokenizer,
};
use tracing::{
    error,
    info,
};

use crate::cli::ChatArgs;
use crate::cli::command::{
    check_token_ids,
    load_llama,
    open_model,
    resolve_snapshot,
    vocab_size,
};
use crate::cli::error::CliError;
use crate::cli::execution::Execution;
use crate::cli::text::{
    now,
    output_error,
    sampling,
    stream_token,
};

const MAX_INPUT_BYTES: usize = 64 * 1024;
// One byte more than accepted, to tell a full line from a truncated one.
const INPUT_READ_LIMIT: u64 = 64 * 1024 + 1;
const PROMPT_MARKER: &str = "> ";

#[derive(Debug, Clone, PartialEq, Eq)]
enum Input {
    Message(String),
    Reset,
    Exit,
    Empty,
    TooLong,
}

struct Conversation<'chat> {
    tokenizer: &'chat Tokenizer,
    chat_template: &'chat ChatTemplate,
    now: DateTime<Utc>,
    eos_token_id: &'chat [u32],
    sampling: Sampling,
    max_new_tokens: usize,
    vocab_size: NonZeroU32,
    initial: Vec<Message>,
    history: Vec<Message>,
}

pub fn chat_command<X: Execution>(
    open_device: impl FnOnce() -> Result<X::Device, CliError>,
    args: &ChatArgs,
) -> Result<(), CliError> {
    let directory = resolve_snapshot(&args.model)?;
    let (config, weights) = open_model(&directory)?;
    let tokenizer = Tokenizer::open(&directory).map_err(|error| {
        error!(message = "Opening the tokenizer failed.", model = %args.model, %error);
        CliError::Tokenizer
    })?;
    let chat_template = ChatTemplate::open(&directory).map_err(|error| {
        error!(message = "Opening the chat template failed.", model = %args.model, %error);
        CliError::ChatTemplate
    })?;
    let generation_config = GenerationConfig::open(&directory)
        .map_err(|error| {
            error!(message = "Reading the generation config failed.", model = %args.model, %error);
            CliError::GenerationConfig
        })?
        .unwrap_or_default();
    let sampling = sampling(&args.sampling, &generation_config)?;
    let seed = match sampling {
        Sampling::Greedy => 0,
        Sampling::Random(random) => random.seed(),
    };
    let capacity = args.max_context.min(config.max_position_embeddings());
    let initial: Vec<Message> = args
        .system
        .iter()
        .map(|system| Message {
            role: Role::System,
            content: system.clone(),
        })
        .collect();
    let mut conversation = Conversation {
        tokenizer: &tokenizer,
        chat_template: &chat_template,
        now: now()?,
        eos_token_id: generation_config
            .eos_token_id()
            .unwrap_or_else(|| config.eos_token_id()),
        sampling,
        max_new_tokens: args.max_new_tokens,
        vocab_size: vocab_size(&config)?,
        history: initial.clone(),
        initial,
    };
    let mut device = open_device()?;
    let llama = X::model(load_llama(
        &mut device,
        &args.model,
        &config,
        &weights,
        capacity,
    )?);
    let mut session = Session::new(&mut device, &llama, capacity, seed).map_err(|error| {
        error!(message = "Starting the chat session failed.", %error);
        CliError::Generate
    })?;
    let mut input = std::io::stdin().lock();
    let mut out = std::io::stdout().lock();
    // Event loop: one user message per iteration until /exit or end of input.
    loop {
        out.write_all(PROMPT_MARKER.as_bytes())
            .and_then(|()| out.flush())
            .map_err(output_error)?;
        match read_input(&mut input).map_err(|error| {
            error!(message = "Reading the input failed.", %error);
            CliError::Input
        })? {
            Input::Exit => return Ok(()),
            Input::Empty => {}
            Input::Reset => {
                conversation.reset();
                session.reset();
            }
            Input::TooLong => {
                writeln!(
                    out,
                    "Message is longer than {MAX_INPUT_BYTES} bytes and was ignored."
                )
                .map_err(output_error)?;
            }
            Input::Message(text) => conversation.reply(&mut session, &mut out, text)?,
        }
    }
}

impl Conversation<'_> {
    fn reset(&mut self) { self.history.clone_from(&self.initial); }

    fn reply<D: Device, M: CausalLm<D>>(
        &mut self,
        session: &mut Session<'_, D, M>,
        out: &mut impl Write,
        text: String,
    ) -> Result<(), CliError> {
        self.history.push(Message {
            role: Role::User,
            content: text,
        });
        let prompt_ids = self
            .chat_template
            .render(&self.history, true, self.now)
            .map_err(|error| {
                error!(message = "Rendering the chat template failed.", %error);
                CliError::ChatTemplate
            })
            .and_then(|text| {
                self.tokenizer.encode(&text, false).map_err(|error| {
                    error!(message = "Encoding the conversation failed.", %error);
                    CliError::Tokenizer
                })
            })?;
        check_token_ids(&prompt_ids, self.vocab_size)?;
        let mut decoder = self.tokenizer.incremental_decoder(true);
        let mut stream_error = None;
        let generated = session.generate(
            &prompt_ids,
            self.max_new_tokens,
            self.eos_token_id,
            &self.sampling,
            |token| {
                if stream_error.is_none() {
                    stream_error = stream_token(&mut decoder, out, token).err();
                }
            },
        );
        let turn = match generated {
            Ok(turn) => turn,
            Err(GenerateError::ContextFull) => {
                self.history.pop();
                return writeln!(out, "Context is full, type /reset to start again.")
                    .map_err(output_error);
            }
            Err(error) => {
                error!(message = "Generation failed.", %error);
                return Err(CliError::Generate);
            }
        };
        if let Some(error) = stream_error {
            return Err(error);
        }
        writeln!(out).map_err(output_error)?;
        info!(
            message = "Generated a reply.",
            reused_tokens = turn.reused_tokens,
            prefilled_tokens = prompt_ids.len().saturating_sub(turn.reused_tokens),
            generated_tokens = turn.token_ids.len(),
            prefill_ms = %turn.prefill.as_millis(),
            decode_ms_total = %turn.decode_steps.iter().sum::<Duration>().as_millis(),
        );
        let reply = self
            .tokenizer
            .decode(&turn.token_ids, true)
            .map_err(|error| {
                error!(message = "Decoding the reply failed.", %error);
                CliError::Tokenizer
            })?;
        self.history.push(Message {
            role: Role::Assistant,
            content: reply,
        });
        Ok(())
    }
}

fn read_input(reader: &mut impl BufRead) -> std::io::Result<Input> {
    let mut line = Vec::new();
    let read_bytes = reader
        .by_ref()
        .take(INPUT_READ_LIMIT)
        .read_until(b'\n', &mut line)?;
    if read_bytes == 0 {
        return Ok(Input::Exit);
    }
    if line.last() != Some(&b'\n') && line.len() > MAX_INPUT_BYTES {
        reader.skip_until(b'\n')?;
        return Ok(Input::TooLong);
    }
    let text = String::from_utf8_lossy(&line);
    Ok(match text.trim() {
        "" => Input::Empty,
        "/exit" => Input::Exit,
        "/reset" => Input::Reset,
        message => Input::Message(message.to_owned()),
    })
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use crate::cli::chat::{
        Input,
        MAX_INPUT_BYTES,
        read_input,
    };

    #[test]
    fn read_input_classifies_lines_and_skips_a_too_long_one() {
        let too_long = "a".repeat(MAX_INPUT_BYTES + 1);
        let text = format!("  Hi there \n\n/reset\n{too_long}\nnext\n/exit\n");
        let mut reader = Cursor::new(text.into_bytes());
        assert_eq!(
            [0; 7].map(|_| read_input(&mut reader).ok()),
            [
                Some(Input::Message("Hi there".to_owned())),
                Some(Input::Empty),
                Some(Input::Reset),
                Some(Input::TooLong),
                Some(Input::Message("next".to_owned())),
                Some(Input::Exit),
                Some(Input::Exit),
            ],
            "message, empty line, reset, too long, next line, exit, end of input"
        );
    }
}
