use burn::nn::loss::CrossEntropyLossConfig;
use burn::optim::{AdamWConfig, GradientsParams, ModuleOptimizer};
use burn::prelude::*;
use burn::{data::dataloader::DataLoader};
use burn_helpers::{GptBatch, GptConfig, GptDataset, GptModel, create_dataloader};
use std::{fs, sync::Arc};
use train_helpers::TextTokenConverter;
use train_helpers::generate_text_simple;


const FILEPATH: &str = "data/The_Verdict.txt";

fn calc_loss_batch(batch: GptBatch, model: &GptModel, device: &Device) -> Tensor<1> {
    let logits = model.forward(batch.input_ids);
    let loss_fn = CrossEntropyLossConfig::new().init(device);

    loss_fn.forward(logits.flatten(0, 1), batch.target_ids.flatten(0, 1))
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
        let loss = calc_loss_batch(batch.expect("Can not access batch"), model, device);
        let loss_scalar: f32 = loss.mean().try_into_scalar().expect("Can not extract loss into scalar.");
        total_loss += loss_scalar;
        if let Some(max_batches) = num_batches {
            if batches_count >= max_batches {
                break;
            }
        }
    }

    if batches_count == 0 {
        return f32::NAN;
    }
    total_loss / (batches_count as f32)
}

fn train_model_simple(
    model: &mut GptModel,
    train_loader: Arc<dyn DataLoader<GptBatch>>,
    val_loader: Arc<dyn DataLoader<GptBatch>>,
    optimizer: ModuleOptimizer,
    device: &Device,
    num_epochs: usize,
    eval_iter: usize,
    start_context: &str,
) -> (Vec<f32>, Vec<f32>, Vec<usize>) {
    let mut model = GptModel::clone(model);
    let mut optimizer = optimizer.clone();
    let mut train_losses = Vec::new();
    let mut val_losses = Vec::new();
    let mut track_tokens_seen = Vec::new();
    let mut global_step = -1;
    let mut tokens_seen = 0;

    for epoch in 0..num_epochs {
        for batch in Arc::clone(&train_loader).iter() {
            let loss = calc_loss_batch(batch.as_ref().expect("Can not access batch").clone(), &model, device);
            let grads = loss.backward();
            let grads_params = GradientsParams::from_grads(grads, &model);
            model = optimizer.step(0.0001, model, grads_params);

            tokens_seen += batch.expect("Can not access batch").input_ids.shape().num_elements();
            global_step += 1;
            let (train_loss, val_loss) = evaluate_model(
                &model,
                Arc::clone(&train_loader),
                Arc::clone(&val_loader),
                device,
                eval_iter,
            );
            train_losses.push(train_loss);
            val_losses.push(val_loss);
            track_tokens_seen.push(tokens_seen);
            println!(
                "Ep {} (Step {:06}): Train loss {:.3}, Val loss {:.3}",
                epoch + 1,
                global_step,
                train_loss,
                val_loss
            );
        }
        generate_and_print_sample(
            &model, //tokenizer,
            device,
            start_context,
        );
    }
    (train_losses, val_losses, track_tokens_seen)
}

fn evaluate_model(
    model: &GptModel,
    train_loader: Arc<dyn DataLoader<GptBatch>>,
    val_loader: Arc<dyn DataLoader<GptBatch>>,
    device: &Device,
    eval_iter: usize,
) -> (f32, f32) {
    let train_loss = calc_loss_loader(train_loader, &model, device, Some(eval_iter as u32));
    let val_loss = calc_loss_loader(val_loader, &model, device, Some(eval_iter as u32));
    (train_loss, val_loss)
}

fn generate_and_print_sample(
    model: &GptModel,
    //tokenizer: &CoreBpe,
    device: &Device,
    start_context: &str,
) {
    let eval_model = model.valid();
    let context_size = model.get_context_size();
    let text_to_token_converter = TextTokenConverter::new("gpt2");
    let input_tensor = text_to_token_converter.text_to_token_ids(start_context, device);
    let generated_ids = generate_text_simple(&eval_model, input_tensor, 50, context_size as u32);
    let generated_text = text_to_token_converter.token_ids_to_text(generated_ids).unwrap();
    println!(
        "Generated sample: {}",
        generated_text
            .replace("\r\n", " ")
            .replace("\n", " ")
            .replace("\r", " ")
    );
}

fn main() {
    let text = fs::read_to_string(FILEPATH).expect("Can not read file content");
    let tokenizer = tiktoken::get_encoding("gpt2").expect("Can not initialize tokenizer");
    let device = Device::default();
    device.seed(123);
    let autodiff_device = device.clone().autodiff();

    let config = GptConfig::new().with_context_length(256);

    let train_ratio = 0.9;
    let split_idx = (train_ratio * text.len() as f64) as usize;
    let stride = 2;
    let batch_size = 16;
    let train_data = Arc::new(GptDataset::create(&text[..split_idx], tokenizer, config.context_length, stride));
    let val_data = Arc::new(GptDataset::create(&text[split_idx..], tokenizer, config.context_length, stride));
    let train_loader: Arc<dyn DataLoader<GptBatch>> = create_dataloader(
        train_data,
        batch_size,
        config.context_length,
        true,
        0,
        &autodiff_device,
    );
    let val_loader: Arc<dyn DataLoader<GptBatch>> = create_dataloader(
        val_data,
        batch_size,
        config.context_length,
        true,
        0,
        &autodiff_device,
    );
    let mut model = config.init(&autodiff_device);
    let optimizer = AdamWConfig::new()
        .with_weight_decay(0.1)
        .init();

    let num_epochs = 10;
    let eval_iter = 5;
    let start_context = "Every effort moves you";
    let (train_losses, val_losses, tokens_seen) = train_model_simple(
        &mut model,
        train_loader,
        val_loader,
        optimizer,
        &autodiff_device,
        num_epochs,
        eval_iter,
        start_context,
    );
    println!("Train losses: {train_losses:?}");
    println!("Val losses: {val_losses:?}");
    println!("Tokens seen {tokens_seen:?}");
}
