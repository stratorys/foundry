pub mod llama;

use std::num::NonZeroUsize;

use crate::nn::{
    Device,
    Tensor,
};

/// The data of one step built on the host from its position. A forward reads
/// the position only through these tensors, so a captured forward can run
/// again at another position with new ones.
pub struct StepInputs<D: Device> {
    pub position_ids: Tensor<D>,
    pub attention_mask: Tensor<D>,
}

pub trait CausalLm<D: Device> {
    type Cache;
    type Error: std::error::Error;

    fn cache(
        &self,
        device: &mut D,
        batch_size: NonZeroUsize,
    ) -> Result<Self::Cache, Self::Error>;

    fn step_inputs(
        &self,
        device: &mut D,
        past_seen_tokens: usize,
        seq_len: usize,
    ) -> Result<StepInputs<D>, Self::Error>;

    fn forward(
        &self,
        device: &mut D,
        input_ids: &Tensor<D>,
        step: &StepInputs<D>,
        past_key_values: &mut Self::Cache,
        logits_to_keep: usize,
    ) -> Result<Tensor<D>, Self::Error>;
}
