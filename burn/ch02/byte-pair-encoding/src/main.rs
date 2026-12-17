use std::sync::Arc;

use burn::prelude::*;
use burn::{Tensor, data::dataloader::DataLoader, nn::Embedding, tensor::Int};

use burn_helpers::{GptBatch, GptDataset, create_dataloader};


const FILE_PATH: &str = "data/The_Verdict.txt";
fn main() {
    let file = std::fs::File::open(FILE_PATH).expect("Failed to open file");
    let txt = std::io::read_to_string(file).expect("Failed to read file");
    let tokenizer: &tiktoken::CoreBpe = tiktoken::get_encoding("gpt2").expect("Failed to get encoding");

    let enc_text = tokenizer.encode(&txt);
    println!("Encoded text length: {:?}", enc_text.len());
    let enc_sample = enc_text[..50].to_vec();
    println!("Encoded sample: {:?}", enc_sample);
    let context_size = 4;
    let x = enc_sample[..context_size].to_vec();
    println!("Context: {:?}", x);
    let y = enc_sample[1..context_size + 1].to_vec();
    println!("Next token: {:?}", y);

    for i in 1..context_size + 1 {
        let context = enc_sample[..i].to_vec();
        let desired = enc_sample[i];
        println!("Context: {:?}, Next token: {:?}", context, desired);
    }

    let device = Device::default();
    let vocab_size = 50257;
    let output_dim = 256;
    let token_embedding_layer: Embedding =
        burn::nn::EmbeddingConfig::new(vocab_size, output_dim).init(&device.clone().into());

    let max_length = 4;
    let batch_size = 8;
    let stride = max_length;
    let shuffle = false;
    let num_workers = 1;
    let dataset = Arc::new(GptDataset::create(&txt, tokenizer, max_length, stride));
    let dataloader: Arc<dyn DataLoader<GptBatch>> = create_dataloader(
        dataset,
        batch_size,
        max_length,
        shuffle,
        num_workers,
        &device,
    );
    let mut data_iter = dataloader.iter();
    let first_batch = data_iter.next().expect("Failed to get first batch").expect("Could not retrieve data");
    println!("First batch input_ids: {}", first_batch.input_ids);

    let token_embeddings = token_embedding_layer.forward(first_batch.input_ids.clone());
    println!("Shape of embedded input_ids: {:?}", token_embeddings.shape());

    let context_length = max_length;
    let pos_embedding_layer = burn::nn::EmbeddingConfig::new(context_length, output_dim).init(&device.clone().into());
    let range: Vec<u32> = (0..(context_length as u32)).collect();
    let pos_embeddings = pos_embedding_layer
        .forward(Tensor::<1, Int>::from_data(&range[..], &device.into()).reshape([1, context_length]));
    println!("Shape of positional embeddings: {:?}", pos_embeddings.shape());
    let input_embeddings = token_embeddings + pos_embeddings;
    println!("Shape of input embeddings: {:?}", input_embeddings.shape());
}
