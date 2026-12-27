use crate::tokenized_dataset::TokenizedDatasetItem;
use burn::data::dataloader::batcher::Batcher;
use burn::prelude::*;

pub struct TokenizedDatasetBatcher {}

pub struct TokenizedDatasetBatch {
    pub content: Tensor<2>,
    pub categories: Tensor<1, Int>,
}

impl Batcher<TokenizedDatasetItem, TokenizedDatasetBatch> for TokenizedDatasetBatcher {
    fn batch(&self, items: Vec<TokenizedDatasetItem>, device: &Device) -> TokenizedDatasetBatch {
        let content_tensors: Vec<Tensor<1>> = items.iter().map(|item| Tensor::from(item.content.as_slice())).collect();
        let content = Tensor::stack(content_tensors, 0);

        let category_vec: Vec<i64> = items.iter().map(|item| item.category as i64).collect();
        let categories = Tensor::from_ints(category_vec.as_slice(), device);
        TokenizedDatasetBatch { content, categories }
    }
}
