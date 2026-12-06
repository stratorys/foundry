use std::num::NonZeroUsize;
use std::time::{
    Duration,
    Instant,
};

use tracing::error;

use crate::generate::rng::SplitMix64;
use crate::generate::{
    Decoder,
    GenerateError,
    Sampling,
};
use crate::models::CausalLm;
use crate::nn::Device;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Turn {
    pub token_ids: Vec<u32>,
    pub reused_tokens: usize,
    pub prefill: Duration,
    pub decode_steps: Vec<Duration>,
}

// One sequence whose key-value cache is kept between calls. `cached_ids`
// holds exactly the tokens written to the cache, in order.
pub struct Session<'run, D: Device, M: CausalLm<D>> {
    decoder: Decoder<'run, D, M>,
    cached_ids: Vec<u32>,
    capacity: usize,
    rng: SplitMix64,
}

impl<'run, D: Device, M: CausalLm<D>> Session<'run, D, M> {
    pub fn new(
        device: &'run mut D,
        model: &'run M,
        capacity: usize,
        seed: u64,
    ) -> Result<Self, GenerateError> {
        Ok(Self {
            decoder: Decoder::new(device, model, NonZeroUsize::MIN)?,
            cached_ids: Vec::new(),
            capacity,
            rng: SplitMix64::new(seed),
        })
    }

    // Later positions are overwritten by the next prefill.
    pub fn reset(&mut self) { self.cached_ids.clear(); }

    // `prompt_ids` is the whole conversation. Only the part after the prefix
    // shared with the cache is prefilled. `on_step` receives each new token as
    // soon as it is selected.
    pub fn generate(
        &mut self,
        prompt_ids: &[u32],
        max_new_tokens: usize,
        eos_token_id: &[u32],
        sampling: &Sampling,
        mut on_step: impl FnMut(u32),
    ) -> Result<Turn, GenerateError> {
        if prompt_ids.is_empty() {
            error!(message = "Prompt holds no token.");
            return Err(GenerateError::EmptyPrompt);
        }
        let room = self
            .capacity
            .checked_sub(prompt_ids.len())
            .filter(|&room| room > 0)
            .ok_or_else(|| {
                error!(
                    message = "Prompt leaves no room in the cache for a new token.",
                    prompt_tokens = prompt_ids.len(),
                    capacity = self.capacity,
                );
                GenerateError::ContextFull
            })?;
        let max_new_tokens = max_new_tokens.min(room);
        let reused_tokens = reuse_len(&self.cached_ids, prompt_ids);
        let mut turn = Turn {
            token_ids: Vec::new(),
            reused_tokens,
            prefill: Duration::ZERO,
            decode_steps: Vec::new(),
        };
        if max_new_tokens == 0 {
            return Ok(turn);
        }
        self.cached_ids.truncate(reused_tokens);
        let prefill_start = Instant::now();
        let new_ids = prompt_ids.get(reused_tokens..).unwrap_or_default();
        let mut token = self.step(new_ids, sampling, prompt_ids, &turn.token_ids)?;
        turn.prefill = prefill_start.elapsed();
        turn.token_ids.push(token);
        on_step(token);
        while turn.token_ids.len() < max_new_tokens && !eos_token_id.contains(&token) {
            let step_start = Instant::now();
            token = self.step(&[token], sampling, prompt_ids, &turn.token_ids)?;
            turn.decode_steps.push(step_start.elapsed());
            turn.token_ids.push(token);
            on_step(token);
        }
        Ok(turn)
    }

    fn step(
        &mut self,
        input_ids: &[u32],
        sampling: &Sampling,
        prompt_ids: &[u32],
        generated: &[u32],
    ) -> Result<u32, GenerateError> {
        let logits = self
            .decoder
            .forward_logits(input_ids, self.cached_ids.len())?;
        self.cached_ids.extend_from_slice(input_ids);
        // Read only by the repetition penalty of random sampling.
        let history = match sampling {
            Sampling::Greedy => Vec::new(),
            Sampling::Random(_) => vec![[prompt_ids, generated].concat()],
        };
        let tokens = self
            .decoder
            .select_tokens(&logits, sampling, &history, &mut self.rng)?;
        tokens.first().copied().ok_or_else(|| {
            error!(message = "No token was selected for the sequence.");
            GenerateError::TokenBytes
        })
    }
}

// Length of the cached prefix shared with the prompt, keeping at least one
// prompt token to prefill so that the step has logits.
pub fn reuse_len(
    cached_ids: &[u32],
    prompt_ids: &[u32],
) -> usize {
    let common = cached_ids
        .iter()
        .zip(prompt_ids)
        .take_while(|(cached, prompt)| cached == prompt)
        .count();
    common.min(prompt_ids.len().saturating_sub(1))
}

#[cfg(test)]
mod tests {
    use crate::generate::session::reuse_len;

    #[test]
    fn reuse_len_keeps_the_shared_prefix_and_one_token_to_prefill() {
        assert_eq!(
            [
                reuse_len(&[], &[1, 2, 3]),
                reuse_len(&[1, 2], &[1, 2, 3, 4]),
                reuse_len(&[1, 2, 3], &[1, 2, 3]),
                reuse_len(&[1, 2, 9, 4], &[1, 2, 3, 4]),
                reuse_len(&[1, 2, 3, 4, 5], &[1, 2, 3]),
            ],
            [0, 2, 2, 2, 2],
            "empty cache, strict prefix, same tokens, divergence, longer cache"
        );
    }
}
