use std::collections::BTreeSet;
use std::num::NonZeroUsize;

use tracing::error;

use crate::generate::GenerateError;
use crate::generate::rng::SplitMix64;

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Sampling {
    Greedy,
    Random(RandomSampling),
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RandomSampling {
    temperature: f32,
    top_k: Option<NonZeroUsize>,
    top_p: f32,
    min_p: f32,
    repetition_penalty: f32,
    seed: u64,
}

impl RandomSampling {
    pub fn new(
        temperature: f32,
        top_k: Option<NonZeroUsize>,
        top_p: f32,
        min_p: f32,
        repetition_penalty: f32,
        seed: u64,
    ) -> Result<Self, GenerateError> {
        let temperature_valid = temperature.is_finite() && temperature > 0.0;
        let top_p_valid = top_p > 0.0 && top_p <= 1.0;
        let min_p_valid = (0.0..1.0).contains(&min_p);
        let penalty_valid = repetition_penalty.is_finite() && repetition_penalty > 0.0;
        if !(temperature_valid && top_p_valid && min_p_valid && penalty_valid) {
            error!(
                message = "Sampling parameters are out of range.",
                temperature, top_p, min_p, repetition_penalty,
            );
            return Err(GenerateError::InvalidSampling);
        }
        Ok(Self {
            temperature,
            top_k,
            top_p,
            min_p,
            repetition_penalty,
            seed,
        })
    }

    pub fn seed(&self) -> u64 { self.seed }
}

struct Candidate {
    id: u32,
    weight: f32,
}

// Applies the transformers processors in their order: repetition penalty,
// temperature, top-k, top-p, then min-p. Ties keep the lowest ID first, like
// the device argmax. Returns None when no token has a finite logit.
pub fn sample_token(
    logits: &[f32],
    history: &[u32],
    sampling: &RandomSampling,
    rng: &mut SplitMix64,
) -> Option<u32> {
    let seen: BTreeSet<u32> = if sampling.repetition_penalty == 1.0 {
        BTreeSet::new()
    } else {
        history.iter().copied().collect()
    };
    let mut candidates: Vec<Candidate> = logits
        .iter()
        .zip(0_u32..)
        .map(|(&logit, id)| {
            let penalized = match (seen.contains(&id), logit > 0.0) {
                (false, _) => logit,
                (true, true) => logit / sampling.repetition_penalty,
                (true, false) => logit * sampling.repetition_penalty,
            };
            Candidate {
                id,
                weight: penalized / sampling.temperature,
            }
        })
        .collect();
    candidates.sort_by(|left, right| {
        right
            .weight
            .total_cmp(&left.weight)
            .then(left.id.cmp(&right.id))
    });
    if let Some(top_k) = sampling.top_k {
        candidates.truncate(top_k.get());
    }
    let max_logit = candidates
        .first()
        .map(|candidate| candidate.weight)
        .filter(|logit| logit.is_finite())?;
    candidates
        .iter_mut()
        .for_each(|candidate| candidate.weight = (candidate.weight - max_logit).exp());
    let total: f32 = candidates.iter().map(|candidate| candidate.weight).sum();
    candidates
        .iter_mut()
        .for_each(|candidate| candidate.weight /= total);
    let top_p_len = candidates
        .iter()
        .scan(0.0_f32, |cumulative, candidate| {
            let before = *cumulative;
            *cumulative += candidate.weight;
            Some(before)
        })
        .take_while(|&before| before < sampling.top_p)
        .count();
    candidates.truncate(top_p_len.max(1));
    let min_weight = candidates
        .first()
        .map_or(0.0, |candidate| candidate.weight * sampling.min_p);
    candidates.retain(|candidate| candidate.weight >= min_weight);
    let kept_total: f32 = candidates.iter().map(|candidate| candidate.weight).sum();
    let mut remaining = rng.unit_f64() * f64::from(kept_total);
    candidates
        .iter()
        .find(|candidate| {
            remaining -= f64::from(candidate.weight);
            remaining < 0.0
        })
        .or_else(|| candidates.last())
        .map(|candidate| candidate.id)
}

#[cfg(test)]
mod tests {
    use std::num::NonZeroUsize;

    use crate::generate::GenerateError;
    use crate::generate::rng::SplitMix64;
    use crate::generate::sampling::{
        RandomSampling,
        sample_token,
    };

    #[test]
    fn top_k_of_one_returns_the_argmax_and_ties_go_to_the_lowest_id() {
        let sampling = RandomSampling::new(1.0, NonZeroUsize::new(1), 1.0, 0.0, 1.0, 0)
            .expect("the parameters are valid");
        let mut rng = SplitMix64::new(0);
        assert_eq!(
            [
                sample_token(&[1.0, 3.0, 2.0], &[], &sampling, &mut rng),
                sample_token(&[1.0, 3.0, 3.0], &[], &sampling, &mut rng),
            ],
            [Some(1), Some(1)],
            "the largest logit, then the lowest of two equal logits"
        );
    }

    #[test]
    fn the_same_seed_draws_the_same_tokens() {
        let sampling =
            RandomSampling::new(1.0, None, 1.0, 0.0, 1.0, 9).expect("the parameters are valid");
        let draw = |seed| {
            let mut rng = SplitMix64::new(seed);
            [0; 12].map(|_| sample_token(&[0.0; 4], &[], &sampling, &mut rng))
        };
        let first = draw(9);
        assert_eq!(first, draw(9), "two runs with seed 9");
        assert_eq!(
            first
                .iter()
                .filter(|token| token.is_none_or(|id| id >= 4))
                .count(),
            0,
            "every draw is one of the four tokens"
        );
    }

    #[test]
    fn top_p_and_min_p_drop_unlikely_tokens() {
        // Probabilities 0.6, 0.3 and 0.1.
        let logits = [0.6_f32.ln(), 0.3_f32.ln(), 0.1_f32.ln()];
        let top_p =
            RandomSampling::new(1.0, None, 0.5, 0.0, 1.0, 0).expect("the parameters are valid");
        let min_p =
            RandomSampling::new(1.0, None, 1.0, 0.2, 1.0, 0).expect("the parameters are valid");
        let mut rng = SplitMix64::new(1);
        let top_p_draws = [0; 32].map(|_| sample_token(&logits, &[], &top_p, &mut rng));
        let min_p_draws = [0; 32].map(|_| sample_token(&logits, &[], &min_p, &mut rng));
        assert_eq!(
            top_p_draws
                .iter()
                .filter(|&&token| token != Some(0))
                .count(),
            0,
            "top-p 0.5 keeps only the token of probability 0.6"
        );
        assert_eq!(
            min_p_draws
                .iter()
                .filter(|&&token| token == Some(2))
                .count(),
            0,
            "min-p 0.2 drops the token below 0.2 * 0.6"
        );
    }

    #[test]
    fn repetition_penalty_lowers_tokens_already_seen() {
        let sampling = RandomSampling::new(1.0, NonZeroUsize::new(1), 1.0, 0.0, 2.0, 0)
            .expect("the parameters are valid");
        let mut rng = SplitMix64::new(0);
        assert_eq!(
            [
                sample_token(&[2.0, 1.5], &[0], &sampling, &mut rng),
                sample_token(&[-1.0, -1.5], &[0], &sampling, &mut rng),
            ],
            [Some(1), Some(1)],
            "a positive logit is divided, a negative one is multiplied"
        );
    }

    #[test]
    fn logits_without_a_finite_value_give_no_token() {
        let sampling =
            RandomSampling::new(1.0, None, 1.0, 0.0, 1.0, 0).expect("the parameters are valid");
        let mut rng = SplitMix64::new(0);
        assert_eq!(
            [
                sample_token(&[], &[], &sampling, &mut rng),
                sample_token(&[f32::NEG_INFINITY; 2], &[], &sampling, &mut rng),
            ],
            [None, None],
            "no logit, then only masked logits"
        );
    }

    #[test]
    fn out_of_range_parameters_are_rejected() {
        assert_eq!(
            [
                RandomSampling::new(0.0, None, 1.0, 0.0, 1.0, 0).err(),
                RandomSampling::new(f32::NAN, None, 1.0, 0.0, 1.0, 0).err(),
                RandomSampling::new(1.0, None, 0.0, 0.0, 1.0, 0).err(),
                RandomSampling::new(1.0, None, 1.0, 1.0, 1.0, 0).err(),
                RandomSampling::new(1.0, None, 1.0, 0.0, 0.0, 0).err(),
            ],
            [Some(GenerateError::InvalidSampling); 5],
            "zero temperature, NaN temperature, zero top-p, min-p of one, zero penalty"
        );
    }
}
