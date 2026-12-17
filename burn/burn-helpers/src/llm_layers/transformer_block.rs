use crate::attention_algorithms::MultiHeadAttention;
use crate::llm_layers::feed_forward_module::FeedForwardModule;
use crate::llm_layers::gpt_config::GptConfig;
use burn::module::Module;
use burn::nn::Dropout;
use burn::nn::DropoutConfig;
use burn::nn::LayerNorm;
use burn::nn::LayerNormConfig;
use burn::prelude::*;

#[derive(Module, Debug)]
pub struct TransformerBlock {
    attention: MultiHeadAttention,
    feedforward: FeedForwardModule,
    layer_norm1: LayerNorm,
    layer_norm2: LayerNorm,
    drop_shortcut: Dropout,
}

impl TransformerBlock {
    pub fn new(config: &GptConfig, device: Device) -> Self {
        let attention = MultiHeadAttention::new(
            config.emb_dim,
            config.emb_dim,
            config.context_length,
            config.drop_rate,
            config.n_heads,
            config.qkv_bias,
            device.clone(),
        );
        let feedforward = FeedForwardModule::new(&config, &device);
        let layer_norm1 = LayerNormConfig::new(config.emb_dim).init(&device);
        let layer_norm2 = LayerNormConfig::new(config.emb_dim).init(&device);
        let drop_shortcut = DropoutConfig::new(config.drop_rate).init();
        Self {
            attention,
            feedforward,
            layer_norm1,
            layer_norm2,
            drop_shortcut,
        }
    }

    pub fn forward(&self, input: Tensor<3>) -> Tensor<3> {
        let x = self.layer_norm1.forward(input.clone());
        let x = self.attention.forward(x);
        let x = self.drop_shortcut.forward(x);
        let x = input.clone() + x;

        let x = self.layer_norm2.forward(x);
        let x = self.feedforward.forward(x);
        let x = self.drop_shortcut.forward(x);
        input + x
    }
}
