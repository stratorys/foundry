use crate::nn::primitive::Op;
use crate::nn::{
    DType,
    Layout,
    Shape,
};

/// A buffer created outside a capture and held on the inner device: weights,
/// the KV cache and values computed while loading.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ConstantId(pub usize);

/// Bytes uploaded during a capture: token IDs, positions, masks.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct InputId(pub usize);

/// A buffer bound at each execution: the caller passes a new tensor of the
/// same layout and dtype every time the graph runs.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ParameterId(pub usize);

/// The index of a node in `Graph::nodes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NodeId(pub usize);

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Value {
    Constant(ConstantId),
    Input(InputId),
    Parameter(ParameterId),
    Node(NodeId),
}

/// The layout and dtype a parameter is captured with; a bound tensor must
/// match them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Parameter {
    pub layout: Layout,
    pub dtype: DType,
}

/// One operand of a node: a value read through a layout, so views are part of
/// the operand and never a node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NodeInput {
    pub value: Value,
    pub layout: Layout,
    pub dtype: DType,
}

/// One primitive. When `in_place` is true, the node writes into the buffer of
/// its first input and its value is the new version of that buffer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Node {
    pub op: Op,
    pub inputs: Vec<NodeInput>,
    pub shape: Shape,
    pub dtype: DType,
    pub in_place: bool,
}

/// The primitives of one forward pass, in execution order.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Graph {
    pub inputs: Vec<Vec<u8>>,
    pub parameters: Vec<Parameter>,
    pub nodes: Vec<Node>,
    pub outputs: Vec<NodeInput>,
}
