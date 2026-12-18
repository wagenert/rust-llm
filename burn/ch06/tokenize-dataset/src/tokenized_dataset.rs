use crate::CategoricalDataset;
use polars::prelude::*;

pub struct TokenizedDataset {
    df: DataFrame,
}

impl TryFrom<CategoricalDataset> for TokenizedDataset {
    type Error = PolarsError;

    fn try_from(cat_df: CategoricalDataset) -> Result<Self, Self::Error> {
        let df = cat_df.get_balanced_sample()?;
        let categorical_column = cat_df.category_column();
        let max_len = cat_df.max_text_len();
        Ok(Self { df })
    }
}
