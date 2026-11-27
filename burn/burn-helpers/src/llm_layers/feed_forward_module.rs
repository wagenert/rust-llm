use burn::prelude::*;
use burn::module::Module;
use burn::{
    Tensor,
    nn::{Gelu, Linear, LinearConfig},
};

use crate::llm_layers::gpt_config::GptConfig;

#[derive(Module, Debug)]
pub struct FeedForwardModule {
    pub linear1: Linear,
    pub linear2: Linear,
    pub activation: Gelu,
}

impl FeedForwardModule {
    pub fn new(cfg: &GptConfig, device: &Device) -> Self {
        let linear1 = LinearConfig::new(cfg.emb_dim, 4 * cfg.emb_dim).init(device);
        let linear2 = LinearConfig::new(4 * cfg.emb_dim, cfg.emb_dim).init(device);
        let activation = Gelu::new();
        Self {
            linear1,
            linear2,
            activation,
        }
    }

    pub fn forward(&self, input: Tensor<3>) -> Tensor<3> {
        let x = self.linear1.forward(input);
        let x = self.activation.forward(x);
        self.linear2.forward(x)
    }
}
