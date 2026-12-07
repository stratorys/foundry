use std::marker::PhantomData;

use foundry::graph::{
    CapturedLm,
    TraceDevice,
};
use foundry::models::CausalLm;
use foundry::models::llama::LlamaForCausalLm;
use foundry::nn::Device;

/// How the commands run the model: the device they create and the model type
/// they call.
pub trait Execution {
    type Device: Device;
    type Model: CausalLm<Self::Device>;

    fn model(llama: LlamaForCausalLm<Self::Device>) -> Self::Model;

    fn llama(model: &Self::Model) -> &LlamaForCausalLm<Self::Device>;
}

/// Each primitive runs on the device when the model code calls it.
pub struct Eager<D>(PhantomData<D>);

/// Each forward pass is captured as a graph, then executed.
pub struct Graph<D>(PhantomData<D>);

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq, clap::ValueEnum)]
pub enum ExecutionMode {
    #[default]
    Eager,
    Graph,
}

impl<D: Device> Execution for Eager<D> {
    type Device = D;
    type Model = LlamaForCausalLm<D>;

    fn model(llama: LlamaForCausalLm<D>) -> Self::Model { llama }

    fn llama(model: &Self::Model) -> &LlamaForCausalLm<D> { model }
}

impl<D: Device> Execution for Graph<D> {
    type Device = TraceDevice<D>;
    type Model = CapturedLm<LlamaForCausalLm<TraceDevice<D>>>;

    fn model(llama: LlamaForCausalLm<TraceDevice<D>>) -> Self::Model { CapturedLm::new(llama) }

    fn llama(model: &Self::Model) -> &LlamaForCausalLm<TraceDevice<D>> { model.model() }
}
