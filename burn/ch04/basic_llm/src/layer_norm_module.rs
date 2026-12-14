use burn::prelude::*;
use burn::{Tensor, };
use burn::module::Module;


#[derive(Module, Debug)]
pub struct LayerNormModule {
    eps: f64,
    scale: Tensor<2>,
    shift: Tensor<2>,
}

impl LayerNormModule {
    pub fn new(eps: f64, emb_dim: usize, device: Device) -> Self {
        let scale = Tensor::<2>::zeros([emb_dim], &device);
        let shift = Tensor::<2>::zeros([emb_dim], &device);
        Self { eps, scale, shift }
    }

    pub fn forward(&self, input: Tensor<2>) -> Tensor<2> {
        let mean = input.clone().mean_dim(1);
        let variance = input.clone().var(1);
        let normalized = (input - mean) / (variance + self.eps).sqrt();
        self.scale.clone().matmul(normalized).add(self.shift.clone())
    }
}
