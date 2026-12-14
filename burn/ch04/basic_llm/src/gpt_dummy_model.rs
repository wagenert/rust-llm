use ::burn::module::Module;
use burn::{
    nn::{Dropout, DropoutConfig, Embedding, EmbeddingConfig, LayerNorm, LayerNormConfig, Linear, LinearConfig},
    prelude::*,
};
use llm_helpers::gpt_config::GptConfig124M;

#[derive(Module, Debug)]
struct DummyGptBlock {
    eps: f64,
}

impl DummyGptBlock {
    pub fn new(_cfg: &GptConfig124M, eps: f64) -> Self {
        Self {
            eps,
        }
    }

    pub fn forward(&self, input: Tensor<3>) -> Tensor<3> {
        input
    }
}

#[derive(Module, Debug)]
pub struct GptDummyModel {
    tok_emb: Embedding,
    pos_emb: Embedding,
    drop_emb: Dropout,
    trf_blocks: Vec<DummyGptBlock>,
    norm: LayerNorm,
    out_head: Linear,
}

impl GptDummyModel {
    pub fn new(model_config: &GptConfig124M, device: Device) -> Self {
        let tok_emb = EmbeddingConfig::new(model_config.vocab_size, model_config.emb_dim).init(&device);
        let pos_emb = EmbeddingConfig::new(model_config.context_length, model_config.emb_dim).init(&device);
        let drop_emb = DropoutConfig::new(model_config.drop_rate).init();
        let trf_blocks = (0..model_config.n_layers)
            .map(|_| DummyGptBlock::new(model_config, 1e-5))
            .collect();
        let norm = LayerNormConfig::new(model_config.emb_dim).init(&device);
        let out_head = LinearConfig::new(model_config.emb_dim, model_config.vocab_size).init(&device);

        GptDummyModel {
            tok_emb,
            pos_emb,
            drop_emb,
            trf_blocks,
            norm,
            out_head,
        }
    }

    pub fn forward(&self, input: Tensor<2, Int>) -> Tensor<3> {
        let [_batch_size, seq_len] = input.shape()[..2].try_into().unwrap();
        let tok_emb = self.tok_emb.forward(input.clone());
        let pos_ids = Tensor::<1, Int>::from_data(Vec::from_iter(0..seq_len as i64).as_slice(), &input.device())
            .unsqueeze::<2>();
        let pos_emb: Tensor<3> = self.pos_emb.forward(pos_ids);

        let mut x = tok_emb + pos_emb;
        x = self.drop_emb.forward(x);

        for block in &self.trf_blocks {
            x = block.forward(x);
        }

        x = self.norm.forward(x);
        let logits = self.out_head.forward(x);
        logits
    }
}
