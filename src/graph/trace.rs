use std::rc::{
    Rc,
    Weak,
};

use tracing::error;

use crate::graph::error::TraceError;
use crate::graph::ir::{
    ConstantId,
    Graph,
    InputId,
    Node,
    NodeId,
    NodeInput,
    Parameter,
    ParameterId,
    Value,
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

/// The storage of a traced tensor. `constant` names the inner buffer behind a
/// constant, kept when a capture writes a new version of it in place, so the
/// next capture reads the constant again. Its token keeps the constant alive.
#[derive(Debug, Clone)]
pub struct TraceStorage {
    value: Value,
    generation: u64,
    constant: Option<ConstantRef>,
}

#[derive(Debug, Clone)]
struct ConstantRef {
    id: ConstantId,
    // Held only for its count: the constant is freed once no token remains.
    _keep_alive: Rc<()>,
}

/// A constant buffer on the inner device. It is freed at the next capture
/// once no traced tensor holds its token.
pub(super) struct ConstantSlot<S> {
    pub(super) storage: Option<S>,
    token: Weak<()>,
}

/// A device that records primitives instead of running them while a capture
/// is open. Outside a capture it runs them on the inner device and keeps every
/// result as a constant, so a model can be loaded through it.
pub struct TraceDevice<D: Device> {
    pub(super) inner: D,
    pub(super) constants: Vec<ConstantSlot<D::Storage>>,
    free_constants: Vec<ConstantId>,
    generation: u64,
    graph: Option<Graph>,
    // The constants the open capture records as parameters, by parameter id.
    parameters: Vec<ConstantId>,
}

impl<D: Device> TraceDevice<D> {
    pub fn new(inner: D) -> Self {
        Self {
            inner,
            constants: Vec::new(),
            free_constants: Vec::new(),
            generation: 0,
            graph: None,
            parameters: Vec::new(),
        }
    }

    pub fn inner(&self) -> &D { &self.inner }

    pub fn inner_mut(&mut self) -> &mut D { &mut self.inner }

    pub fn constant(
        &self,
        id: ConstantId,
    ) -> Option<&D::Storage> {
        self.constants
            .get(id.0)
            .and_then(|slot| slot.storage.as_ref())
    }

    pub fn is_capturing(&self) -> bool { self.graph.is_some() }

    /// Opens a capture, after freeing the constants no tensor holds anymore.
    /// The buffers of `parameters`, created outside the capture, become graph
    /// parameters: each execution binds new tensors in their place.
    pub fn begin_capture(
        &mut self,
        parameters: &[&Tensor<Self>],
    ) -> Result<(), TraceError> {
        if self.graph.is_some() {
            error!(message = "A capture is already running.");
            return Err(TraceError::AlreadyCapturing);
        }
        let ids = parameters
            .iter()
            .map(|tensor| constant_of(tensor.operand().storage(), self.generation))
            .collect::<Result<Vec<ConstantId>, TraceError>>()?;
        self.free_unused_constants();
        self.generation = self.generation.saturating_add(1);
        self.parameters = ids;
        self.graph = Some(Graph {
            parameters: parameters
                .iter()
                .map(|tensor| Parameter {
                    layout: *tensor.layout(),
                    dtype: tensor.dtype(),
                })
                .collect(),
            ..Graph::default()
        });
        Ok(())
    }

    /// Closes the capture with the tensors the caller reads afterwards. Values
    /// of this capture become stale; constants stay usable.
    pub fn end_capture(
        &mut self,
        outputs: &[&Tensor<Self>],
    ) -> Result<Graph, TraceError> {
        let outputs = outputs
            .iter()
            .map(|tensor| node_input(&tensor.operand(), self.generation, &self.parameters))
            .collect::<Result<Vec<NodeInput>, TraceError>>()?;
        let mut graph = self.graph.take().ok_or_else(not_capturing)?;
        graph.outputs = outputs;
        self.parameters.clear();
        self.generation = self.generation.saturating_add(1);
        Ok(graph)
    }

    /// Drops the open capture after a failure; its values become stale.
    pub fn abort_capture(&mut self) {
        if self.graph.take().is_some() {
            self.parameters.clear();
            self.generation = self.generation.saturating_add(1);
        }
    }

    /// Wraps a storage returned by `execute` as a tensor with its output
    /// layout.
    pub fn output_tensor(
        storage: TraceStorage,
        output: &NodeInput,
    ) -> Tensor<Self> {
        Tensor::from_parts(storage, output.layout, output.dtype)
    }

    pub(super) fn add_constant(
        &mut self,
        storage: D::Storage,
    ) -> TraceStorage {
        let token = Rc::new(());
        let slot = ConstantSlot {
            storage: Some(storage),
            token: Rc::downgrade(&token),
        };
        let id = match self.free_constants.pop() {
            Some(id) => {
                if let Some(free) = self.constants.get_mut(id.0) {
                    *free = slot;
                }
                id
            }
            None => {
                self.constants.push(slot);
                ConstantId(self.constants.len().saturating_sub(1))
            }
        };
        TraceStorage {
            value: Value::Constant(id),
            generation: self.generation,
            constant: Some(ConstantRef {
                id,
                _keep_alive: token,
            }),
        }
    }

    /// A traced storage for an existing constant, while a tensor still holds
    /// it.
    pub(super) fn constant_of_tensor(
        &self,
        tensor: &Tensor<Self>,
    ) -> Result<ConstantId, TraceError> {
        constant_of(tensor.operand().storage(), self.generation)
    }

    pub(super) fn constant_storage(
        &self,
        id: ConstantId,
    ) -> Option<TraceStorage> {
        let token = self.constants.get(id.0)?.token.upgrade()?;
        Some(TraceStorage {
            value: Value::Constant(id),
            generation: self.generation,
            constant: Some(ConstantRef {
                id,
                _keep_alive: token,
            }),
        })
    }

    pub(super) fn free_unused_constants(&mut self) {
        let free = self
            .constants
            .iter_mut()
            .zip(0..)
            .filter(|(slot, _)| slot.storage.is_some() && slot.token.strong_count() == 0)
            .map(|(slot, id)| {
                slot.storage = None;
                ConstantId(id)
            })
            .collect::<Vec<ConstantId>>();
        self.free_constants.extend(free);
    }

    fn add_input(
        &mut self,
        bytes: Vec<u8>,
    ) -> Result<TraceStorage, TraceError> {
        let graph = self.graph.as_mut().ok_or_else(not_capturing)?;
        let id = InputId(graph.inputs.len());
        graph.inputs.push(bytes);
        Ok(TraceStorage {
            value: Value::Input(id),
            generation: self.generation,
            constant: None,
        })
    }

    fn add_node(
        &mut self,
        node: Node,
    ) -> Result<NodeId, TraceError> {
        let graph = self.graph.as_mut().ok_or_else(not_capturing)?;
        let id = NodeId(graph.nodes.len());
        graph.nodes.push(node);
        Ok(id)
    }

    fn constant_operands<'storage>(
        constants: &'storage [ConstantSlot<D::Storage>],
        inputs: &[Operand<'storage, &TraceStorage>],
        generation: u64,
    ) -> Result<Vec<Operand<'storage, &'storage D::Storage>>, TraceError> {
        inputs
            .iter()
            .map(|input| {
                let id = constant_of(input.storage(), generation)?;
                let storage = constants
                    .get(id.0)
                    .and_then(|slot| slot.storage.as_ref())
                    .ok_or_else(|| unknown_constant(id))?;
                Ok(Operand::new(storage, input.layout(), input.dtype()))
            })
            .collect()
    }
}

impl<D: Device> Device for TraceDevice<D> {
    type Error = TraceError;
    type Storage = TraceStorage;

    fn device_name(&self) -> String { self.inner.device_name() }

    fn max_memory_allocated(&self) -> Option<AllocatedMemory> { self.inner.max_memory_allocated() }

    fn reset_run_memory_peak(&mut self) -> Result<(), Self::Error> {
        self.inner.reset_run_memory_peak().map_err(inner_failed)
    }

    fn run_memory_peak(&self) -> Option<AllocatedMemory> { self.inner.run_memory_peak() }

    fn take_profile(&mut self) -> Option<DeviceProfile> { self.inner.take_profile() }

    fn synchronize(&mut self) -> Result<(), Self::Error> {
        self.inner.synchronize().map_err(inner_failed)
    }

    fn storage_from_bytes(
        &mut self,
        bytes: &[u8],
    ) -> Result<Self::Storage, Self::Error> {
        if self.graph.is_some() {
            return self.add_input(bytes.to_vec());
        }
        let storage = self.inner.storage_from_bytes(bytes).map_err(inner_failed)?;
        Ok(self.add_constant(storage))
    }

    fn zeros(
        &mut self,
        nbytes: usize,
    ) -> Result<Self::Storage, Self::Error> {
        if self.graph.is_some() {
            return self.add_input(vec![0; nbytes]);
        }
        let storage = self.inner.zeros(nbytes).map_err(inner_failed)?;
        Ok(self.add_constant(storage))
    }

    fn storage_to_bytes(
        &mut self,
        input: &Operand<&Self::Storage>,
    ) -> Result<Vec<u8>, Self::Error> {
        if self.graph.is_some() {
            error!(message = "Reading device memory on the host is not allowed during a capture.");
            return Err(TraceError::ReadDuringCapture);
        }
        let [operand] = Self::constant_operands(
            &self.constants,
            std::slice::from_ref(input),
            self.generation,
        )?
        .try_into()
        .map_err(|_| TraceError::UnknownConstant)?;
        self.inner.storage_to_bytes(&operand).map_err(inner_failed)
    }

    fn run(
        &mut self,
        op: Op,
        inputs: &[Operand<&Self::Storage>],
        output: &Shape,
        dtype: DType,
    ) -> Result<Self::Storage, Self::Error> {
        if self.graph.is_none() {
            let operands = Self::constant_operands(&self.constants, inputs, self.generation)?;
            let storage = self
                .inner
                .run(op, &operands, output, dtype)
                .map_err(inner_failed)?;
            return Ok(self.add_constant(storage));
        }
        let node = Node {
            op,
            inputs: inputs
                .iter()
                .map(|input| node_input(input, self.generation, &self.parameters))
                .collect::<Result<Vec<NodeInput>, TraceError>>()?,
            shape: *output,
            dtype,
            in_place: false,
        };
        let id = self.add_node(node)?;
        Ok(TraceStorage {
            value: Value::Node(id),
            generation: self.generation,
            constant: None,
        })
    }

    fn run_in_place(
        &mut self,
        op: Op,
        mut target: Operand<&mut Self::Storage>,
        inputs: &[Operand<&Self::Storage>],
    ) -> Result<(), Self::Error> {
        let generation = self.generation;
        let target_storage = (*target.storage()).clone();
        if self.graph.is_none() {
            let id = constant_of(&target_storage, generation)?;
            let mut storage = self
                .constants
                .get_mut(id.0)
                .and_then(|slot| slot.storage.take())
                .ok_or_else(|| unknown_constant(id))?;
            let result =
                Self::constant_operands(&self.constants, inputs, generation).and_then(|operands| {
                    self.inner
                        .run_in_place(
                            op,
                            Operand::new(&mut storage, target.layout(), target.dtype()),
                            &operands,
                        )
                        .map_err(inner_failed)
                });
            if let Some(slot) = self.constants.get_mut(id.0) {
                slot.storage = Some(storage);
            }
            return result;
        }
        let target_input = NodeInput {
            value: bind(resolve(&target_storage, generation)?, &self.parameters),
            layout: *target.layout(),
            dtype: target.dtype(),
        };
        let node = Node {
            op,
            inputs: [Ok(target_input)]
                .into_iter()
                .chain(
                    inputs
                        .iter()
                        .map(|input| node_input(input, generation, &self.parameters)),
                )
                .collect::<Result<Vec<NodeInput>, TraceError>>()?,
            shape: *target.layout().shape(),
            dtype: target.dtype(),
            in_place: true,
        };
        let id = self.add_node(node)?;
        **target.storage_mut() = TraceStorage {
            value: Value::Node(id),
            generation,
            constant: target_storage.constant,
        };
        Ok(())
    }
}

// A value of an earlier capture is stale, unless it is a version of a
// constant: the next capture reads that constant again.
fn resolve(
    storage: &TraceStorage,
    generation: u64,
) -> Result<Value, TraceError> {
    if storage.generation == generation {
        return Ok(storage.value);
    }
    storage
        .constant
        .as_ref()
        .map(|constant| Value::Constant(constant.id))
        .ok_or_else(|| {
            error!(message = "A value of a finished capture was used.", value = ?storage.value);
            TraceError::StaleValue
        })
}

fn constant_of(
    storage: &TraceStorage,
    generation: u64,
) -> Result<ConstantId, TraceError> {
    match resolve(storage, generation)? {
        Value::Constant(id) => Ok(id),
        value @ (Value::Input(_) | Value::Parameter(_) | Value::Node(_)) => {
            error!(
                message = "A captured value was used outside its capture.",
                ?value
            );
            Err(TraceError::StaleValue)
        }
    }
}

// During a capture, a constant recorded as a parameter is read as that
// parameter.
fn bind(
    value: Value,
    parameters: &[ConstantId],
) -> Value {
    match value {
        Value::Constant(id) => parameters
            .iter()
            .position(|parameter| *parameter == id)
            .map_or(value, |index| Value::Parameter(ParameterId(index))),
        Value::Input(_) | Value::Parameter(_) | Value::Node(_) => value,
    }
}

fn node_input(
    operand: &Operand<&TraceStorage>,
    generation: u64,
    parameters: &[ConstantId],
) -> Result<NodeInput, TraceError> {
    Ok(NodeInput {
        value: bind(resolve(operand.storage(), generation)?, parameters),
        layout: *operand.layout(),
        dtype: operand.dtype(),
    })
}

pub(super) fn inner_failed<E: std::error::Error>(error: E) -> TraceError {
    error!(message = "The traced device failed.", %error);
    TraceError::Device
}

fn not_capturing() -> TraceError {
    error!(message = "No capture is running.");
    TraceError::NotCapturing
}

pub(super) fn unknown_constant(id: ConstantId) -> TraceError {
    error!(message = "A constant id does not exist.", ?id);
    TraceError::UnknownConstant
}

#[cfg(test)]
mod tests {
    use crate::graph::{
        ConstantId,
        InputId,
        NodeId,
        ParameterId,
        TraceDevice,
        TraceError,
        Value,
    };
    use crate::nn::primitive::{
        BinaryOp,
        Op,
        ReduceOp,
        UnaryOp,
    };
    use crate::nn::{
        AllocatedMemory,
        DType,
        Device,
        DeviceProfile,
        Module,
        Operand,
        RmsNorm,
        Shape,
        Tensor,
        TensorError,
    };

    // Runs nothing: records the primitives that reach it and returns zeros.
    #[derive(Default)]
    struct RecordingDevice {
        ops: Vec<Op>,
    }

    impl Device for RecordingDevice {
        type Error = std::io::Error;
        type Storage = Vec<u8>;

        fn device_name(&self) -> String { "recording".to_owned() }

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
            _inputs: &[Operand<&Vec<u8>>],
            output: &Shape,
            dtype: DType,
        ) -> Result<Vec<u8>, Self::Error> {
            self.ops.push(op);
            Ok(vec![0; output.nbytes(dtype)])
        }

        fn run_in_place(
            &mut self,
            op: Op,
            _target: Operand<&mut Vec<u8>>,
            _inputs: &[Operand<&Vec<u8>>],
        ) -> Result<(), Self::Error> {
            self.ops.push(op);
            Ok(())
        }
    }

    fn bf16_tensor(
        device: &mut TraceDevice<RecordingDevice>,
        dims: &[usize],
    ) -> Tensor<TraceDevice<RecordingDevice>> {
        let shape = Shape::try_from(dims).expect("valid shape");
        Tensor::from_bytes(
            device,
            &vec![0; shape.nbytes(DType::BF16)],
            DType::BF16,
            shape,
        )
        .expect("from_bytes succeeds")
    }

    #[test]
    fn rms_norm_is_captured_as_its_primitives_with_constants_and_inputs() {
        let mut device = TraceDevice::new(RecordingDevice::default());
        let weight = bf16_tensor(&mut device, &[4]);
        let norm = RmsNorm::new(&mut device, weight, 1e-5).expect("the norm is built");
        device.begin_capture(&[]).expect("the capture starts");
        let x = bf16_tensor(&mut device, &[2, 4]);
        let y = norm
            .forward(&mut device, &x)
            .expect("the forward is captured");
        let graph = device.end_capture(&[&y]).expect("the capture ends");
        assert_eq!(
            graph.nodes.iter().map(|node| node.op).collect::<Vec<Op>>(),
            vec![
                Op::ToDtype(DType::F32),
                Op::Binary(BinaryOp::Mul),
                Op::Reduce {
                    op: ReduceOp::Sum,
                    dim: 1
                },
                Op::Binary(BinaryOp::Mul),
                Op::Binary(BinaryOp::Add),
                Op::Unary(UnaryOp::Sqrt),
                Op::Unary(UnaryOp::Reciprocal),
                Op::Binary(BinaryOp::Mul),
                Op::ToDtype(DType::BF16),
                Op::Binary(BinaryOp::Mul),
            ],
            "the composed norm is unfolded into primitives"
        );
        assert_eq!(
            graph
                .nodes
                .iter()
                .map(|node| node.inputs.iter().map(|input| input.value).collect())
                .collect::<Vec<Vec<Value>>>(),
            vec![
                vec![Value::Input(InputId(0))],
                vec![Value::Node(NodeId(0)), Value::Node(NodeId(0))],
                vec![Value::Node(NodeId(1))],
                vec![Value::Node(NodeId(2)), Value::Constant(ConstantId(2))],
                vec![Value::Node(NodeId(3)), Value::Constant(ConstantId(1))],
                vec![Value::Node(NodeId(4))],
                vec![Value::Node(NodeId(5))],
                vec![Value::Node(NodeId(0)), Value::Node(NodeId(6))],
                vec![Value::Node(NodeId(7))],
                vec![Value::Node(NodeId(8)), Value::Constant(ConstantId(0))],
            ],
            "x is an input; weight, eps and 1/dim are constants 0, 1 and 2"
        );
        assert_eq!(
            graph
                .nodes
                .get(3)
                .and_then(|node| node.inputs.get(1))
                .map(|input| {
                    (
                        input.layout.shape().dims().to_vec(),
                        input.layout.strides().to_vec(),
                    )
                }),
            Some((vec![2, 1], vec![0, 1])),
            "the broadcast scalar is a layout with a zero stride on the expanded dim, not a node"
        );
        assert_eq!(
            (
                graph.inputs,
                graph
                    .outputs
                    .iter()
                    .map(|output| output.value)
                    .collect::<Vec<Value>>()
            ),
            (vec![vec![0; 16]], vec![Value::Node(NodeId(9))]),
            "one input of 2 x 4 bf16 bytes, and the last node as output"
        );
        assert_eq!(
            device.inner().ops,
            Vec::<Op>::new(),
            "nothing runs on the inner device during the capture"
        );
    }

    #[test]
    fn in_place_writes_make_a_new_version_that_the_next_capture_reads_as_the_constant() {
        let mut device = TraceDevice::new(RecordingDevice::default());
        let shape = Shape::try_from([1, 4]).expect("valid shape");
        let mut cache = Tensor::zeros(&mut device, DType::F32, shape).expect("the cache exists");
        let position = Tensor::from_bytes(
            &mut device,
            &2_u32.to_le_bytes(),
            DType::U32,
            Shape::try_from([1]).expect("valid shape"),
        )
        .expect("the position exists");
        device
            .begin_capture(&[&position])
            .expect("the capture starts");
        let update = Tensor::from_bytes(
            &mut device,
            &[0; 4],
            DType::F32,
            Shape::try_from([1, 1]).expect("valid shape"),
        )
        .expect("the update is an input");
        cache
            .slice_scatter(&mut device, &update, 1, &position)
            .expect("the write is captured");
        let read = cache.neg(&mut device).expect("the read is captured");
        let first = device.end_capture(&[&read]).expect("the capture ends");
        device.begin_capture(&[]).expect("a second capture starts");
        let read_again = cache.neg(&mut device).expect("the read is captured");
        let second = device
            .end_capture(&[&read_again])
            .expect("the capture ends");
        assert_eq!(
            first
                .nodes
                .iter()
                .map(|node| (
                    node.in_place,
                    node.inputs.iter().map(|input| input.value).collect()
                ))
                .collect::<Vec<(bool, Vec<Value>)>>(),
            vec![
                (
                    true,
                    vec![
                        Value::Constant(ConstantId(0)),
                        Value::Input(InputId(0)),
                        Value::Parameter(ParameterId(0))
                    ]
                ),
                (false, vec![Value::Node(NodeId(0))]),
            ],
            "the write targets the cache constant at the position parameter, and the read sees \
             the written version"
        );
        assert_eq!(
            second
                .nodes
                .iter()
                .map(|node| node.inputs.iter().map(|input| input.value).collect())
                .collect::<Vec<Vec<Value>>>(),
            vec![vec![Value::Constant(ConstantId(0))]],
            "the next capture reads the cache constant again"
        );
    }

    #[test]
    fn host_reads_and_stale_values_are_rejected_during_a_capture() {
        let mut device = TraceDevice::new(RecordingDevice::default());
        device.begin_capture(&[]).expect("the capture starts");
        let x = bf16_tensor(&mut device, &[2]);
        assert_eq!(
            x.to_bytes(&mut device),
            Err(TensorError::Device),
            "a host read during a capture fails"
        );
        let y = x.neg(&mut device).expect("the node is captured");
        device.end_capture(&[&y]).expect("the capture ends");
        device.begin_capture(&[]).expect("a second capture starts");
        assert_eq!(
            y.neg(&mut device).err(),
            Some(TensorError::Device),
            "a node of the first capture is stale in the second"
        );
        assert_eq!(
            device.begin_capture(&[]),
            Err(TraceError::AlreadyCapturing),
            "captures do not nest"
        );
    }

    #[test]
    fn outside_a_capture_primitives_run_on_the_inner_device_as_constants() {
        let mut device = TraceDevice::new(RecordingDevice::default());
        let x = bf16_tensor(&mut device, &[2]);
        let y = x.neg(&mut device).expect("the primitive runs");
        assert_eq!(
            (device.inner().ops.clone(), y.to_bytes(&mut device)),
            (vec![Op::Unary(UnaryOp::Neg)], Ok(vec![0; 4])),
            "the inner device ran the primitive, and its result is readable"
        );
        assert_eq!(
            device.end_capture(&[&y]).err(),
            Some(TraceError::NotCapturing),
            "no capture to end"
        );
    }
}
