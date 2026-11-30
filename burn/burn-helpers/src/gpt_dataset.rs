use std::ops::Index;
use std::fmt::Error;
use std::sync::Arc;

use burn::prelude::*;
use burn::Tensor;
use burn::data::dataloader::batcher::Batcher;
use burn::data::dataloader::{DataLoader, DataLoaderBuilder};
use burn::data::dataset::{Dataset, DatasetError};
use burn::tensor::{Int, TensorData};
<<<<<<< HEAD
=======

use thiserror::Error;
>>>>>>> d51e66d66062f3e730ff735d96725ec80a0ed60f

#[derive(Clone, Debug)]
pub struct GptItem {
    input_ids: Vec<u32>,
    target_ids: Vec<u32>,
}
pub struct GptDataset {
    items: Vec<GptItem>,
}

#[derive(Error, Debug)]
pub enum GptDatasetError {
    #[error("index out of bounds")]
    IndexOutOfBounds,
}

impl GptDataset {
    fn create(txt: &str, tokenizer: &tiktoken::CoreBpe, max_length: usize, stride: usize) -> Self {
        let token_ids = tokenizer.encode(txt);
        let mut input_ids = Vec::new();
        let mut target_ids = Vec::new();

        for i in (0..token_ids.len() - max_length).step_by(stride) {
            let input_chunk = token_ids[i..i + max_length].to_vec();
            let target_chunk = token_ids[i + 1..i + 1 + max_length].to_vec();
            input_ids.push(input_chunk);
            target_ids.push(target_chunk);
        }

        let items = input_ids
            .into_iter()
            .zip(target_ids.into_iter())
            .map(|(input, target)| GptItem {
                input_ids: input,
                target_ids: target,
            })
            .collect::<Vec<_>>();
        GptDataset { items }
    }
}

impl Index<usize> for GptDataset {
    type Output = GptItem;

    fn index(&self, index: usize) -> &Self::Output {
        if index >= self.items.len() {
            panic!(
                "Index {} out of bounds for dataset of length {}",
                index,
                self.items.len()
            );
        }
        &self.items[index]
    }
}

impl Dataset<GptItem> for GptDataset {
    fn len(&self) -> usize {
        self.items.len()
    }

    fn get(&self, index: usize) -> Result<GptItem,DatasetError> {
        if index < self.len() {
            Ok(self.items[index].clone())
        } else {
            Err(DatasetError::new(GptDatasetError::IndexOutOfBounds))
        }
    }
}

#[derive(Clone, Debug)]
pub struct GptBatch {
    pub input_ids: Tensor<2, Int>,
    pub target_ids: Tensor<2, Int>,
}

#[derive(Clone, Debug)]
pub struct GptBatcher {
    max_length: usize,
}

impl GptBatcher {
    fn new(max_length: usize) -> Self {
        GptBatcher { max_length }
    }
}

impl Batcher<GptItem, GptBatch> for GptBatcher {
    fn batch(&self, items: Vec<GptItem>, device: &Device) -> GptBatch {
        let input_ids: Vec<Tensor<2, Int>> = items
            .iter()
            .map(|item| &item.input_ids)
            .map(|inputs| TensorData::from(&inputs[..]).convert::<i32>())
            .map(|data| Tensor::<1, Int>::from_data(data, device))
            .map(|tensor| tensor.reshape([1, self.max_length]))
            .collect();
        let target_ids: Vec<Tensor<2, Int>> = items
            .iter()
            .map(|item| &item.target_ids)
            .map(|targets| TensorData::from(&targets[..]).convert::<i32>())
            .map(|data| Tensor::<1, Int>::from_data(data, device))
            .map(|tensor| tensor.reshape([1, self.max_length]))
            .collect();

        let input_ids = Tensor::cat(input_ids, 0);
        let target_ids = Tensor::cat(target_ids, 0);
        GptBatch { input_ids, target_ids }
    }
}

pub fn create_dataloader(
    txt: &str,
    tokenizer: &tiktoken::CoreBpe,
    batch_size: usize,
    max_length: usize,
    stride: usize,
    shuffle: bool,
    num_workers: usize,
    device: &Device,
) -> Arc<dyn DataLoader<GptBatch>> {
    let dataset = Arc::new(GptDataset::create(txt, &tokenizer, max_length, stride));
    // let strategy = Box::new(FixBatchStrategy::<u32>::new(batch_size));

    let batcher = GptBatcher::new(max_length);
    let dataloader: Arc<dyn DataLoader<GptBatch>> = if shuffle {
        DataLoaderBuilder::new(batcher)
            .batch_size(batch_size)
            .num_workers(num_workers)
            .set_device(device.clone())
            .shuffle(123)
            .build(dataset)
    } else {
        DataLoaderBuilder::new(batcher)
            .batch_size(batch_size)
            .num_workers(num_workers)
            .set_device(device.clone())
            .build(dataset)
    };

    dataloader
}
