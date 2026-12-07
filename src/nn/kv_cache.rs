use tracing::error;

use crate::nn::{
    DType,
    Device,
    Shape,
    Tensor,
    TensorError,
};

const SEQ_DIM: usize = 2;

pub struct StaticCache<D: Device> {
    layers: Vec<(Tensor<D>, Tensor<D>)>,
}

impl<D: Device> StaticCache<D> {
    pub fn new(
        device: &mut D,
        dtype: DType,
        num_layers: usize,
        batch_size: usize,
        num_key_value_heads: usize,
        max_cache_len: usize,
        head_dim: usize,
    ) -> Result<Self, TensorError> {
        let shape = Shape::try_from([batch_size, num_key_value_heads, max_cache_len, head_dim])?;
        let layers = (0..num_layers)
            .map(|_| {
                Ok((
                    Tensor::zeros(device, dtype, shape)?,
                    Tensor::zeros(device, dtype, shape)?,
                ))
            })
            .collect::<Result<Vec<(Tensor<D>, Tensor<D>)>, TensorError>>()?;
        Ok(Self {
            layers,
        })
    }

    pub fn update(
        &mut self,
        device: &mut D,
        key_states: &Tensor<D>,
        value_states: &Tensor<D>,
        layer_idx: usize,
        cache_position: &Tensor<D>,
    ) -> Result<[Tensor<D>; 2], TensorError> {
        if key_states.shape() != value_states.shape() {
            error!(
                message = "Keys and values do not have the same shape.",
                keys = ?key_states.shape().dims(),
                values = ?value_states.shape().dims(),
            );
            return Err(TensorError::KvIncompatible);
        }
        if key_states.dtype() != value_states.dtype() {
            error!(
                message = "DTypes do not match.",
                keys = ?key_states.dtype(),
                values = ?value_states.dtype(),
            );
            return Err(TensorError::DTypeMismatch);
        }
        let num_layers = self.layers.len();
        let Some((keys, values)) = self.layers.get_mut(layer_idx) else {
            error!(
                message = "Layer index exceeds the cache layers.",
                layer_idx, num_layers,
            );
            return Err(TensorError::CacheLayerOutOfRange);
        };
        keys.slice_scatter(device, key_states, SEQ_DIM, cache_position)?;
        values.slice_scatter(device, value_states, SEQ_DIM, cache_position)?;
        // The whole cache, so attention shapes do not depend on the position;
        // the causal mask hides the keys not written yet.
        Ok([keys.clone(), values.clone()])
    }

    pub fn num_layers(&self) -> usize { self.layers.len() }
}
