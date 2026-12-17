use polars::prelude::*;

pub struct BalancedDataset {
    df: DataFrame,
    category_column: String,
}

impl BalancedDataset {
    pub fn create(df: DataFrame, category_column: &str) -> Result<Self, PolarsError> {
        let cats = Categories::global();
        let df = df
            .lazy()
            .with_columns([col(category_column)
                .cast(DataType::Categorical(cats.clone(), cats.mapping()))
                .alias("label")])
            .collect()?;
        Ok(Self {
            df,
            category_column: category_column.to_string(),
        })
    }

    pub fn count_per_category(&self) -> LazyFrame {
        self.df
            .clone()
            .lazy()
            .group_by([col(&self.category_column)])
            .agg([len().alias("count")])
            .sort(["count"], SortMultipleOptions::default().with_order_descending(true))
            .select([col("count")])
            .min()
    }

    fn get_balanced_sample(&self) -> Result<DataFrame, PolarsError> {
        let min_count = self
            .count_per_category()
            .first()
            .collect()?
            .get(0)
            .unwrap()
            .get(0)
            .unwrap()
            .into_static()
            .as_u32()
            .unwrap();

        let balanced_dataset = self
            .df
            .clone()
            .lazy()
            .group_by([col(&self.category_column)])
            .agg([col("*").sample_n(min_count, true, false)])
            .collect()?;
        Ok(balanced_dataset)
    }
}
