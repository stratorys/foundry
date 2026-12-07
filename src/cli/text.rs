use std::io::Write;
use std::path::Path;
use std::time::{
    Duration,
    SystemTime,
    UNIX_EPOCH,
};

use chrono::{
    DateTime,
    Utc,
};
use foundry::generate::{
    GenerationConfig,
    Sampling,
    generate,
};
use foundry::tokenizer::{
    ChatTemplate,
    IncrementalDecoder,
    Message,
    Role,
    Tokenizer,
};
use tracing::{
    error,
    info,
};

use crate::cli::command::{
    check_token_ids,
    load_llama,
    open_model,
    resolve_snapshot,
    vocab_size,
};
use crate::cli::error::CliError;
use crate::cli::execution::Execution;
use crate::cli::{
    GenerateArgs,
    SamplingArgs,
};

pub fn generate_command<X: Execution>(
    open_device: impl FnOnce() -> Result<X::Device, CliError>,
    backend: &str,
    args: &GenerateArgs,
) -> Result<(), CliError> {
    let directory = resolve_snapshot(&args.model)?;
    let (config, weights) = open_model(&directory)?;
    let tokenizer = Tokenizer::open(&directory).map_err(|error| {
        error!(message = "Opening the tokenizer failed.", model = %args.model, %error);
        CliError::Tokenizer
    })?;
    let generation_config = GenerationConfig::open(&directory)
        .map_err(|error| {
            error!(message = "Reading the generation config failed.", model = %args.model, %error);
            CliError::GenerationConfig
        })?
        .unwrap_or_default();
    let prompt_ids = prompt_ids(&tokenizer, &directory, args, now()?)?;
    check_token_ids(&prompt_ids, vocab_size(&config)?)?;
    let max_cache_len = prompt_ids
        .len()
        .checked_add(args.max_new_tokens)
        .filter(|&len| len <= config.max_position_embeddings())
        .ok_or_else(|| {
            error!(
                message = "Prompt and generated tokens exceed the model context length.",
                prompt_tokens = prompt_ids.len(),
                max_new_tokens = args.max_new_tokens,
                max_position_embeddings = config.max_position_embeddings(),
            );
            CliError::ContextTooLong
        })?;
    let sampling = sampling(&args.sampling, &generation_config)?;
    let eos_token_id = generation_config
        .eos_token_id()
        .unwrap_or_else(|| config.eos_token_id());
    let mut device = open_device()?;
    let llama = X::model(load_llama(
        &mut device,
        &args.model,
        &config,
        &weights,
        max_cache_len,
    )?);
    let mut decoder = tokenizer.incremental_decoder(true);
    let mut out = std::io::stdout().lock();
    let mut stream_error = None;
    let generation = generate(
        &mut device,
        &llama,
        &[&prompt_ids],
        args.max_new_tokens,
        eos_token_id,
        &sampling,
        |tokens| {
            if stream_error.is_some() {
                return;
            }
            let Some(&token) = tokens.first() else {
                return;
            };
            stream_error = stream_token(&mut decoder, &mut out, token).err();
        },
    )
    .map_err(|error| {
        error!(message = "Generation failed.", model = %args.model, %error);
        CliError::Generate
    })?;
    if let Some(error) = stream_error {
        return Err(error);
    }
    writeln!(out).map_err(output_error)?;
    let decode_total = generation.decode_steps.iter().sum::<Duration>();
    info!(
        message = "Generated text.",
        device = backend,
        prompt_tokens = prompt_ids.len(),
        generated_tokens = generation.token_ids.concat().len(),
        prefill_ms = %generation.prefill.as_millis(),
        decode_steps = generation.decode_steps.len(),
        decode_ms_total = %decode_total.as_millis(),
    );
    Ok(())
}

fn prompt_ids(
    tokenizer: &Tokenizer,
    directory: &Path,
    args: &GenerateArgs,
    now: DateTime<Utc>,
) -> Result<Vec<u32>, CliError> {
    let encode_error = |error| {
        error!(message = "Encoding the prompt failed.", %error);
        CliError::Tokenizer
    };
    if args.raw {
        return tokenizer.encode(&args.prompt, true).map_err(encode_error);
    }
    chat_prompt_ids(
        tokenizer,
        directory,
        args.system.as_deref(),
        &args.prompt,
        now,
    )
}

pub(super) fn chat_prompt_ids(
    tokenizer: &Tokenizer,
    directory: &Path,
    system: Option<&str>,
    prompt: &str,
    now: DateTime<Utc>,
) -> Result<Vec<u32>, CliError> {
    let text = ChatTemplate::open(directory)
        .and_then(|chat_template| chat_template.render(&messages(system, prompt), true, now))
        .map_err(|error| {
            error!(message = "Rendering the chat template failed.", %error);
            CliError::ChatTemplate
        })?;
    tokenizer.encode(&text, false).map_err(|error| {
        error!(message = "Encoding the prompt failed.", %error);
        CliError::Tokenizer
    })
}

fn messages(
    system: Option<&str>,
    prompt: &str,
) -> Vec<Message> {
    system
        .map(|system| Message {
            role: Role::System,
            content: system.to_owned(),
        })
        .into_iter()
        .chain([Message {
            role: Role::User,
            content: prompt.to_owned(),
        }])
        .collect()
}

pub(super) fn sampling(
    args: &SamplingArgs,
    generation_config: &GenerationConfig,
) -> Result<Sampling, CliError> {
    if args.greedy {
        return Ok(Sampling::Greedy);
    }
    let seed = args.seed.unwrap_or_else(clock_seed);
    let sampling = generation_config
        .sampling(&args.overrides(), seed)
        .map_err(|error| {
            error!(message = "Sampling parameters are out of range.", %error);
            CliError::Sampling
        })?;
    if let Sampling::Random(_) = sampling {
        info!(message = "Sampling tokens.", seed);
    }
    Ok(sampling)
}

fn clock_seed() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |since_epoch| {
            since_epoch.as_secs() ^ u64::from(since_epoch.subsec_nanos())
        })
}

pub(super) fn now() -> Result<DateTime<Utc>, CliError> {
    let since_epoch = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_err(|error| {
            error!(message = "System clock is before the Unix epoch.", %error);
            CliError::Timestamp
        })?;
    i64::try_from(since_epoch.as_secs())
        .ok()
        .and_then(|seconds| DateTime::from_timestamp(seconds, 0))
        .ok_or_else(|| {
            error!(message = "System clock is out of range.");
            CliError::Timestamp
        })
}

pub(super) fn stream_token(
    decoder: &mut IncrementalDecoder<'_>,
    out: &mut impl Write,
    token: u32,
) -> Result<(), CliError> {
    let text = decoder.push(token).map_err(|error| {
        error!(message = "Decoding a generated token failed.", token, %error);
        CliError::Tokenizer
    })?;
    let Some(text) = text else {
        return Ok(());
    };
    out.write_all(text.as_bytes())
        .and_then(|()| out.flush())
        .map_err(output_error)
}

pub(super) fn output_error(error: std::io::Error) -> CliError {
    error!(message = "Writing the generated text to stdout failed.", %error);
    CliError::Output
}

#[cfg(test)]
mod tests {
    use foundry::tokenizer::{
        Message,
        Role,
    };

    use crate::cli::text::messages;

    #[test]
    fn messages_put_the_system_message_before_the_user_message() {
        let user = Message {
            role: Role::User,
            content: "Hi".to_owned(),
        };
        assert_eq!(
            [messages(None, "Hi"), messages(Some("Be brief."), "Hi")],
            [
                vec![user.clone()],
                vec![
                    Message {
                        role: Role::System,
                        content: "Be brief.".to_owned(),
                    },
                    user,
                ],
            ],
            "without then with a system message"
        );
    }
}
