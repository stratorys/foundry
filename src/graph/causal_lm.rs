use std::num::NonZeroUsize;

use tracing::{
    debug,
    error,
};

use crate::graph::error::TraceError;
use crate::graph::trace::TraceDevice;
use crate::models::CausalLm;
use crate::nn::{
    Device,
    Tensor,
};

/// Runs a model in graph mode: each forward is captured, then executed on the
/// inner device. The cache and the inputs created by the caller are constants
/// of the captured graph.
pub struct CapturedLm<M> {
    model: M,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum CapturedLmError {
    #[error("The captured model failed.")]
    Model,

    #[error("Capturing or running the graph failed.")]
    Graph,
}

impl<M> CapturedLm<M> {
    pub fn new(model: M) -> Self {
        Self {
            model,
        }
    }

    pub fn model(&self) -> &M { &self.model }
}

impl<D: Device, M: CausalLm<TraceDevice<D>>> CausalLm<TraceDevice<D>> for CapturedLm<M> {
    type Cache = M::Cache;
    type Error = CapturedLmError;

    fn cache(
        &self,
        device: &mut TraceDevice<D>,
        batch_size: NonZeroUsize,
    ) -> Result<Self::Cache, Self::Error> {
        self.model.cache(device, batch_size).map_err(model_failed)
    }

    fn forward(
        &self,
        device: &mut TraceDevice<D>,
        input_ids: &Tensor<TraceDevice<D>>,
        past_key_values: &mut Self::Cache,
        past_seen_tokens: usize,
        logits_to_keep: usize,
    ) -> Result<Tensor<TraceDevice<D>>, Self::Error> {
        device.begin_capture().map_err(graph_failed)?;
        let logits = match self.model.forward(
            device,
            input_ids,
            past_key_values,
            past_seen_tokens,
            logits_to_keep,
        ) {
            Ok(logits) => logits,
            Err(error) => {
                device.abort_capture();
                return Err(model_failed(error));
            }
        };
        let graph = device.end_capture(&[&logits]).map_err(graph_failed)?;
        debug!(
            message = "Captured a forward pass.",
            nodes = graph.nodes.len(),
            inputs = graph.inputs.len(),
            past_seen_tokens,
        );
        let output = *graph.outputs.first().ok_or_else(|| {
            error!(message = "The captured graph has no output.");
            CapturedLmError::Graph
        })?;
        let storage = device
            .execute(&graph)
            .map_err(graph_failed)?
            .into_iter()
            .next()
            .ok_or_else(|| {
                error!(message = "The executed graph returned no output.");
                CapturedLmError::Graph
            })?;
        Ok(TraceDevice::output_tensor(storage, &output))
    }
}

fn model_failed<E: std::error::Error>(error: E) -> CapturedLmError {
    error!(message = "The captured model failed.", %error);
    CapturedLmError::Model
}

fn graph_failed(error: TraceError) -> CapturedLmError {
    error!(message = "Capturing or running the graph failed.", %error);
    CapturedLmError::Graph
}
