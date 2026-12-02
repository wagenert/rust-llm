use burn::data::dataloader::DataLoader;
use burn::nn::loss::CrossEntropyLossConfig;
use burn::prelude::*;
use burn_helpers::{GptBatch, GptConfig, GptModel, GptDataset, create_dataloader};
use std::{fs, sync::Arc};


const FILEPATH: &str = "data/The_Verdict.txt";

fn calc_loss_batch(batch: GptBatch, model: &GptModel, device: &Device) -> Tensor<1> {
    let logits = model.forward(batch.input_ids);
    let loss = CrossEntropyLossConfig::new().init(device);

    loss.forward(logits.flatten(0, 1), batch.target_ids.flatten(0, 1))
}

fn calc_loss_loader(
    data_loader: Arc<dyn DataLoader<GptBatch>>,
    model: &GptModel,
    device: &Device,
    num_batches: Option<u32>,
) -> f32 {
    let mut total_loss = 0.0;
    let mut batches_count = 0;
    for batch in data_loader.iter() {
        batches_count += 1;
        let loss = calc_loss_batch(batch.expect("Not able to retrieve batch"), model, device);
        total_loss += loss.mean().into_scalar::<f32>();
        if let Some(max_batches) = num_batches &&  batches_count >= max_batches {
                break;
        }
    }

    if batches_count == 0 {
        return f32::NAN;
    }
    total_loss / (batches_count as f32)
}

fn main() {
    let text = fs::read_to_string(FILEPATH).expect("Can not read file content");
    let total_characters = text.len();
    let tokenizer = tiktoken::get_encoding("gpt2").expect("Can not initialize tokenizer");
    let total_tokens = tokenizer.encode(&text);
    println!("Total characters: {}", total_characters);
    println!("Total tokens: {}", total_tokens.len());
    let device = Device::default();
    device.seed(123);

    let config = GptConfig::new().with_context_length(256);

    let train_ratio = 0.9;
    let split_idx = (train_ratio * text.len() as f64) as usize;
    let train_data = &text[..split_idx];
    let val_data = &text[split_idx..];
    let dataset = Arc::new(GptDataset::create(train_data, tokenizer, config.context_length, 2));
    let train_loader: Arc<dyn DataLoader<GptBatch>> = create_dataloader(
        dataset,
        2,
        config.context_length,
        true,
        0,
        &device,
    );
    let dataset = Arc::new(GptDataset::create(val_data, tokenizer, config.context_length, 2));
    let val_loader: Arc<dyn DataLoader<GptBatch>> = create_dataloader(
        dataset,
        2,
        config.context_length,
        true,
        0,
        &device,
    );
    let model = config.init(&device);
    let train_loss = calc_loss_loader(train_loader, &model, &device, None);
    println!("Training loss: {}", train_loss);
    let val_loss = calc_loss_loader(val_loader, &model, &device, None);
    println!("Validation loss: {}", val_loss);
}
