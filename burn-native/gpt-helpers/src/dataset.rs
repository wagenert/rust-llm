use std::{ops::Index};

use burn::{
    data::{dataloader::batcher::Batcher, dataset::{DatasetError, Dataset}},
    prelude::*,
};

use thiserror::Error;

#[derive(Clone, Debug)]
pub struct NativeGptItem {
    input_ids: Vec<u32>,
    pub target_ids: Vec<u32>,
}

#[derive(Clone, Debug)]
pub struct NativeGptDataset {
    items: Vec<NativeGptItem>,
}

#[derive(Error, Debug)]
enum NativeGptDatasetError {
    #[error("Attempt to access dataset past its boundaries.")]
    OutOfBoundsError,
}


impl NativeGptDataset {
    pub fn train(&self) -> Self {
        let split_idx = self.items.len() * 8 / 10;
        let train_items = self.items[..split_idx].to_vec();
        Self { items: train_items }
    }

    pub fn test(&self) -> Self {
        let split_idx = self.items.len() * 8 / 10;
        let test_items = self.items[split_idx..].to_vec();
        Self { items: test_items }
    }

    pub fn new(txt: &str, tokenizer: &tiktoken::CoreBpe, max_length: usize, stride: usize) -> Self {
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
            .map(|(input_ids, target_ids)| NativeGptItem { input_ids, target_ids })
            .collect();
        Self { items }
    }
}

impl Index<usize> for NativeGptDataset {
    type Output = NativeGptItem;
    fn index(&self, index: usize) -> &Self::Output {
        assert!(
            index < self.items.len(),
            "Index {} out of bounds for dataset of length {}",
            index,
            self.items.len()
        );
        &self.items[index]
    }
}

impl Dataset<NativeGptItem> for NativeGptDataset {
    fn len(&self) -> usize {
        self.items.len()
    }

    fn get(&self, index: usize) -> Result<NativeGptItem, DatasetError> {
        if index < self.len() {
            Ok(self.items[index].clone())
        } else {
            Err(DatasetError::new(NativeGptDatasetError::OutOfBoundsError))
        }
    }
}

#[derive(Clone, Debug)]
pub struct NativeGptBatch {
    pub input_ids: Tensor<2, Int>,
    pub target_ids: Tensor<2, Int>,
}

#[derive(Config, Default, Debug)]
pub struct NativeGptDataBatcher {
    #[config(default = 768)]
    max_length: usize,
}

impl Batcher<NativeGptItem, NativeGptBatch> for NativeGptDataBatcher {
    fn batch(&self, items: Vec<NativeGptItem>, device: &Device) -> NativeGptBatch {
        let input_ids: Vec<Tensor<2, Int>> = items
            .iter()
            .map(|item| &item.input_ids)
            .map(|inputs| TensorData::from(&inputs[..]))
            .map(|data| Tensor::<1, Int>::from_data(data, device))
            .map(|tensor| tensor.unsqueeze())
            .collect();
        let target_ids: Vec<Tensor<2, Int>> = items
            .iter()
            .map(|item| &item.target_ids)
            .map(|targets| TensorData::from(&targets[..]))
            .map(|data| Tensor::<1, Int>::from_data(data, device))
            .map(|tensor| tensor.unsqueeze())
            .collect();

        let input_ids = Tensor::cat(input_ids, 0);
        let target_ids = Tensor::cat(target_ids, 0);
        NativeGptBatch { input_ids, target_ids }
    }
}
