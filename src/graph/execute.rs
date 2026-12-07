use tracing::error;

use crate::graph::error::TraceError;
use crate::graph::ir::{
    ConstantId,
    Graph,
    NodeInput,
    Value,
};
use crate::graph::trace::{
    ConstantSlot,
    TraceDevice,
    TraceStorage,
    inner_failed,
    unknown_constant,
};
use crate::nn::{
    Device,
    Operand,
};

// Where the buffer of a graph value lives during an execution.
enum Slot<S> {
    Freed,
    Owned(S),
    // An in-place write into a constant: the value is that constant.
    Constant(ConstantId),
}

impl<D: Device> TraceDevice<D> {
    /// Runs a captured graph on the inner device, one primitive at a time, in
    /// graph order. Each intermediate buffer is freed after its last use. The
    /// outputs become constants, returned in the order of `graph.outputs`.
    pub fn execute(
        &mut self,
        graph: &Graph,
    ) -> Result<Vec<TraceStorage>, TraceError> {
        if self.is_capturing() {
            error!(message = "A graph cannot run while a capture is open.");
            return Err(TraceError::AlreadyCapturing);
        }
        let (input_last_use, node_last_use) = last_uses(graph);
        let mut inputs = graph
            .inputs
            .iter()
            .map(|bytes| {
                self.inner
                    .storage_from_bytes(bytes)
                    .map(Slot::Owned)
                    .map_err(inner_failed)
            })
            .collect::<Result<Vec<Slot<D::Storage>>, TraceError>>()?;
        let mut nodes: Vec<Slot<D::Storage>> = Vec::with_capacity(graph.nodes.len());
        for (index, node) in graph.nodes.iter().enumerate() {
            let slot = if node.in_place {
                let (target, sources) = node.inputs.split_first().ok_or_else(missing_value)?;
                let (place, mut storage) =
                    take_buffer(target.value, &mut self.constants, &mut inputs, &mut nodes)?;
                let result =
                    operands(sources, &self.constants, &inputs, &nodes).and_then(|operands| {
                        self.inner
                            .run_in_place(
                                node.op,
                                Operand::new(&mut storage, &target.layout, target.dtype),
                                &operands,
                            )
                            .map_err(inner_failed)
                    });
                let slot = match place {
                    Slot::Constant(id) => {
                        let constant = self
                            .constants
                            .get_mut(id.0)
                            .ok_or_else(|| unknown_constant(id))?;
                        constant.storage = Some(storage);
                        Slot::Constant(id)
                    }
                    Slot::Freed | Slot::Owned(()) => Slot::Owned(storage),
                };
                result?;
                slot
            } else {
                let operands = operands(&node.inputs, &self.constants, &inputs, &nodes)?;
                let storage = self
                    .inner
                    .run(node.op, &operands, &node.shape, node.dtype)
                    .map_err(inner_failed)?;
                Slot::Owned(storage)
            };
            nodes.push(slot);
            node.inputs.iter().for_each(|input| match input.value {
                Value::Input(id) if input_last_use.get(id.0) == Some(&Some(index)) => {
                    if let Some(slot) = inputs.get_mut(id.0) {
                        *slot = Slot::Freed;
                    }
                }
                Value::Node(id) if node_last_use.get(id.0) == Some(&Some(index)) => {
                    if let Some(slot) = nodes.get_mut(id.0) {
                        *slot = Slot::Freed;
                    }
                }
                Value::Constant(_) | Value::Input(_) | Value::Node(_) => {}
            });
        }
        graph
            .outputs
            .iter()
            .map(|output| self.output_storage(output, &mut inputs, &mut nodes))
            .collect()
    }

    fn output_storage(
        &mut self,
        output: &NodeInput,
        inputs: &mut [Slot<D::Storage>],
        nodes: &mut [Slot<D::Storage>],
    ) -> Result<TraceStorage, TraceError> {
        let slot = match output.value {
            Value::Constant(id) => Slot::Constant(id),
            Value::Input(id) => take_slot(inputs, id.0)?,
            Value::Node(id) => take_slot(nodes, id.0)?,
        };
        match slot {
            Slot::Owned(storage) => Ok(self.add_constant(storage)),
            Slot::Constant(id) => self
                .constant_storage(id)
                .ok_or_else(|| unknown_constant(id)),
            Slot::Freed => Err(missing_value()),
        }
    }
}

// The index of the last node reading each input and each node; `None` for
// values read by no node or returned as outputs, which are never freed early.
fn last_uses(graph: &Graph) -> (Vec<Option<usize>>, Vec<Option<usize>>) {
    let mut inputs = vec![None; graph.inputs.len()];
    let mut nodes = vec![None; graph.nodes.len()];
    graph.nodes.iter().enumerate().for_each(|(index, node)| {
        node.inputs.iter().for_each(|input| {
            let last = match input.value {
                Value::Input(id) => inputs.get_mut(id.0),
                Value::Node(id) => nodes.get_mut(id.0),
                Value::Constant(_) => None,
            };
            if let Some(last) = last {
                *last = Some(index);
            }
        });
    });
    graph.outputs.iter().for_each(|output| {
        let last = match output.value {
            Value::Input(id) => inputs.get_mut(id.0),
            Value::Node(id) => nodes.get_mut(id.0),
            Value::Constant(_) => None,
        };
        if let Some(last) = last {
            *last = None;
        }
    });
    (inputs, nodes)
}

fn operands<'buffer, S>(
    inputs: &'buffer [NodeInput],
    constants: &'buffer [ConstantSlot<S>],
    input_slots: &'buffer [Slot<S>],
    node_slots: &'buffer [Slot<S>],
) -> Result<Vec<Operand<'buffer, &'buffer S>>, TraceError> {
    inputs
        .iter()
        .map(|input| {
            let slot = match input.value {
                Value::Constant(id) => Some(SlotRef::Constant(id)),
                Value::Input(id) => input_slots.get(id.0).map(slot_ref),
                Value::Node(id) => node_slots.get(id.0).map(slot_ref),
            };
            let storage = match slot.ok_or_else(missing_value)? {
                SlotRef::Owned(storage) => storage,
                SlotRef::Constant(id) => constants
                    .get(id.0)
                    .and_then(|constant| constant.storage.as_ref())
                    .ok_or_else(|| unknown_constant(id))?,
                SlotRef::Freed => return Err(missing_value()),
            };
            Ok(Operand::new(storage, &input.layout, input.dtype))
        })
        .collect()
}

enum SlotRef<'buffer, S> {
    Freed,
    Owned(&'buffer S),
    Constant(ConstantId),
}

fn slot_ref<S>(slot: &Slot<S>) -> SlotRef<'_, S> {
    match slot {
        Slot::Freed => SlotRef::Freed,
        Slot::Owned(storage) => SlotRef::Owned(storage),
        Slot::Constant(id) => SlotRef::Constant(*id),
    }
}

// Moves the buffer an in-place node writes into out of its slot. The returned
// place says where it came from: a constant goes back to its slot afterwards.
fn take_buffer<S>(
    value: Value,
    constants: &mut [ConstantSlot<S>],
    inputs: &mut [Slot<S>],
    nodes: &mut [Slot<S>],
) -> Result<(Slot<()>, S), TraceError> {
    let slot = match value {
        Value::Constant(id) => Slot::Constant(id),
        Value::Input(id) => take_slot(inputs, id.0)?,
        Value::Node(id) => take_slot(nodes, id.0)?,
    };
    match slot {
        Slot::Owned(storage) => Ok((Slot::Owned(()), storage)),
        Slot::Constant(id) => constants
            .get_mut(id.0)
            .and_then(|constant| constant.storage.take())
            .map(|storage| (Slot::Constant(id), storage))
            .ok_or_else(|| unknown_constant(id)),
        Slot::Freed => Err(missing_value()),
    }
}

fn take_slot<S>(
    slots: &mut [Slot<S>],
    index: usize,
) -> Result<Slot<S>, TraceError> {
    slots
        .get_mut(index)
        .map(|slot| std::mem::replace(slot, Slot::Freed))
        .ok_or_else(missing_value)
}

fn missing_value() -> TraceError {
    error!(message = "A graph value is missing during execution.");
    TraceError::MissingValue
}

#[cfg(test)]
mod tests {
    use crate::graph::{
        ConstantId,
        Graph,
        TraceDevice,
        TraceError,
    };
    use crate::nn::primitive::Op;
    use crate::nn::{
        AllocatedMemory,
        DType,
        Device,
        DeviceProfile,
        Operand,
        Shape,
        Tensor,
    };

    // Fills each output with a byte derived from the operation and from every
    // input byte, and adds the source bytes to an in-place target, so results
    // depend on the operands, their order and the order of writes.
    struct MixingDevice;

    fn mix(
        op: Op,
        inputs: &[Operand<&Vec<u8>>],
    ) -> u8 {
        let sum = op
            .name()
            .bytes()
            .chain(
                inputs
                    .iter()
                    .flat_map(|input| input.storage().iter().copied()),
            )
            .fold(0_u8, u8::wrapping_add);
        sum.wrapping_mul(31).wrapping_add(7)
    }

    impl Device for MixingDevice {
        type Error = std::io::Error;
        type Storage = Vec<u8>;

        fn device_name(&self) -> String { "mixing".to_owned() }

        fn max_memory_allocated(&self) -> Option<AllocatedMemory> { None }

        fn reset_run_memory_peak(&mut self) -> Result<(), Self::Error> { Ok(()) }

        fn run_memory_peak(&self) -> Option<AllocatedMemory> { None }

        fn take_profile(&mut self) -> Option<DeviceProfile> { None }

        fn synchronize(&mut self) -> Result<(), Self::Error> { Ok(()) }

        fn storage_from_bytes(
            &mut self,
            bytes: &[u8],
        ) -> Result<Vec<u8>, Self::Error> {
            Ok(bytes.to_vec())
        }

        fn zeros(
            &mut self,
            nbytes: usize,
        ) -> Result<Vec<u8>, Self::Error> {
            Ok(vec![0; nbytes])
        }

        fn storage_to_bytes(
            &mut self,
            input: &Operand<&Vec<u8>>,
        ) -> Result<Vec<u8>, Self::Error> {
            Ok(input.storage().to_vec())
        }

        fn run(
            &mut self,
            op: Op,
            inputs: &[Operand<&Vec<u8>>],
            output: &Shape,
            dtype: DType,
        ) -> Result<Vec<u8>, Self::Error> {
            Ok(vec![mix(op, inputs); output.nbytes(dtype)])
        }

        fn run_in_place(
            &mut self,
            op: Op,
            mut target: Operand<&mut Vec<u8>>,
            inputs: &[Operand<&Vec<u8>>],
        ) -> Result<(), Self::Error> {
            let added = mix(op, inputs);
            target
                .storage_mut()
                .iter_mut()
                .for_each(|byte| *byte = byte.wrapping_add(added));
            Ok(())
        }
    }

    // One decode-like step: an input, a constant weight, an in-place cache
    // write, a read of the written cache and a broadcast.
    fn step<D: Device>(
        device: &mut D,
        weight: &Tensor<D>,
        cache: &mut Tensor<D>,
        token: u8,
    ) -> Tensor<D> {
        let x = Tensor::from_bytes(
            device,
            &[token; 8],
            DType::F32,
            Shape::try_from([1, 2]).expect("valid shape"),
        )
        .expect("the input exists");
        let projected = x.mul(device, weight).expect("mul");
        cache
            .slice_scatter(device, &projected, 0, 1)
            .expect("the cache write");
        cache
            .neg(device)
            .and_then(|read| read.add(device, &projected))
            .expect("the read")
    }

    #[test]
    fn executed_graphs_match_eager_results_across_steps() {
        let shape = Shape::try_from([3, 2]).expect("valid shape");
        let weight_bytes = [3_u8; 8];
        let mut eager = MixingDevice;
        let eager_weight = Tensor::from_bytes(
            &mut eager,
            &weight_bytes,
            DType::F32,
            Shape::try_from([1, 2]).expect("valid shape"),
        )
        .expect("the weight exists");
        let mut eager_cache = Tensor::zeros(&mut eager, DType::F32, shape).expect("the cache");
        let mut traced = TraceDevice::new(MixingDevice);
        let traced_weight = Tensor::from_bytes(
            &mut traced,
            &weight_bytes,
            DType::F32,
            Shape::try_from([1, 2]).expect("valid shape"),
        )
        .expect("the weight exists");
        let mut traced_cache = Tensor::zeros(&mut traced, DType::F32, shape).expect("the cache");
        [5_u8, 9].into_iter().for_each(|token| {
            let expected = step(&mut eager, &eager_weight, &mut eager_cache, token)
                .to_bytes(&mut eager)
                .expect("eager read");
            traced.begin_capture().expect("the capture starts");
            let output = step(&mut traced, &traced_weight, &mut traced_cache, token);
            let graph = traced.end_capture(&[&output]).expect("the capture ends");
            let outputs = traced.execute(&graph).expect("the graph runs");
            let actual = outputs
                .into_iter()
                .zip(&graph.outputs)
                .map(|(storage, output)| TraceDevice::output_tensor(storage, output))
                .map(|tensor| tensor.to_bytes(&mut traced).expect("traced read"))
                .collect::<Vec<Vec<u8>>>();
            assert_eq!(actual, vec![expected], "step with token {token}");
        });
        assert_eq!(
            traced_cache.to_bytes(&mut traced),
            eager_cache.to_bytes(&mut eager),
            "the cache constant holds the same bytes as the eager cache after both steps"
        );
    }

    #[test]
    fn constants_no_tensor_holds_are_freed_at_the_next_capture() {
        let mut device = TraceDevice::new(MixingDevice);
        let kept = Tensor::from_bytes(
            &mut device,
            &[1; 4],
            DType::F32,
            Shape::try_from([1]).expect("valid shape"),
        )
        .expect("a constant");
        let dropped = kept.neg(&mut device).expect("a second constant");
        drop(dropped);
        device.begin_capture().expect("the capture starts");
        device.abort_capture();
        let ids = [0, 1].map(|id| device.constant(ConstantId(id)).is_some());
        assert_eq!(ids, [true, false], "the dropped tensor's constant is freed");
        assert_eq!(
            device
                .execute(&crate::graph::Graph::default())
                .map(|outputs| outputs.len()),
            Ok(0),
            "an empty graph runs"
        );
        device.begin_capture().expect("the capture starts");
        assert_eq!(
            device.execute(&Graph::default()).err(),
            Some(TraceError::AlreadyCapturing),
            "a graph cannot run while a capture is open"
        );
        drop(kept);
    }
}
