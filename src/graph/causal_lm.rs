use std::num::NonZeroUsize;

use tracing::{
    debug,
    error,
};

use crate::graph::error::TraceError;
use crate::graph::ir::Graph;
use crate::graph::trace::TraceDevice;
use crate::models::{
    CausalLm,
    StepInputs,
};
use crate::nn::{
    Device,
    Shape,
    Tensor,
};

/// Runs a model in graph mode. A forward is captured with the token IDs and
/// the step inputs as parameters, then executed on the inner device; the next
/// forward of the same shape runs that graph again with new parameters.
pub struct CapturedLm<M> {
    model: M,
}

/// The model cache and the last captured graph. The cache is written in place
/// by every execution of that graph, so the graph lives with it.
pub struct CapturedCache<C> {
    inner: C,
    step: Option<CapturedStep>,
}

struct CapturedStep {
    key: StepKey,
    graph: Graph,
}

// Everything a captured forward depends on besides its parameters.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct StepKey {
    input_ids: Shape,
    logits_to_keep: usize,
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

impl<C> CapturedCache<C> {
    pub fn inner(&self) -> &C { &self.inner }
}

impl<D: Device, M: CausalLm<TraceDevice<D>>> CausalLm<TraceDevice<D>> for CapturedLm<M> {
    type Cache = CapturedCache<M::Cache>;
    type Error = CapturedLmError;

    fn cache(
        &self,
        device: &mut TraceDevice<D>,
        batch_size: NonZeroUsize,
    ) -> Result<Self::Cache, Self::Error> {
        Ok(CapturedCache {
            inner: self.model.cache(device, batch_size).map_err(model_failed)?,
            step: None,
        })
    }

    // Built outside any capture, so the step inputs are constants that the
    // next forward binds as parameters.
    fn step_inputs(
        &self,
        device: &mut TraceDevice<D>,
        past_seen_tokens: usize,
        seq_len: usize,
    ) -> Result<StepInputs<TraceDevice<D>>, Self::Error> {
        self.model
            .step_inputs(device, past_seen_tokens, seq_len)
            .map_err(model_failed)
    }

    fn forward(
        &self,
        device: &mut TraceDevice<D>,
        input_ids: &Tensor<TraceDevice<D>>,
        step: &StepInputs<TraceDevice<D>>,
        past_key_values: &mut Self::Cache,
        logits_to_keep: usize,
    ) -> Result<Tensor<TraceDevice<D>>, Self::Error> {
        let key = StepKey {
            input_ids: *input_ids.shape(),
            logits_to_keep,
        };
        let parameters = [input_ids, &step.position_ids, &step.attention_mask];
        let is_captured = past_key_values
            .step
            .as_ref()
            .is_some_and(|captured| captured.key == key);
        if !is_captured {
            past_key_values.step = None;
            let graph = self.capture(
                device,
                &parameters,
                step,
                &mut past_key_values.inner,
                logits_to_keep,
            )?;
            past_key_values.step = Some(CapturedStep {
                key,
                graph,
            });
        }
        let graph = &past_key_values
            .step
            .as_ref()
            .ok_or_else(|| {
                error!(message = "No captured graph to run.");
                CapturedLmError::Graph
            })?
            .graph;
        let output = *graph.outputs.first().ok_or_else(|| {
            error!(message = "The captured graph has no output.");
            CapturedLmError::Graph
        })?;
        let storage = device
            .execute(graph, &parameters)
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

impl<M> CapturedLm<M> {
    fn capture<D: Device>(
        &self,
        device: &mut TraceDevice<D>,
        parameters: &[&Tensor<TraceDevice<D>>],
        step: &StepInputs<TraceDevice<D>>,
        cache: &mut M::Cache,
        logits_to_keep: usize,
    ) -> Result<Graph, CapturedLmError>
    where
        M: CausalLm<TraceDevice<D>>,
    {
        let [input_ids, ..] = parameters else {
            error!(message = "The token IDs are not the first parameter.");
            return Err(CapturedLmError::Graph);
        };
        device.begin_capture(parameters).map_err(graph_failed)?;
        let logits = match self
            .model
            .forward(device, input_ids, step, cache, logits_to_keep)
        {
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
            parameters = graph.parameters.len(),
            input_ids = ?input_ids.shape().dims(),
        );
        Ok(graph)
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
