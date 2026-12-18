use polars::prelude::*;

pub struct CategoricalDataset {
    df: DataFrame,
    category_column: String,
}

impl CategoricalDataset {
    pub fn create(df: DataFrame, category_column: &str) -> Result<Self, PolarsError> {
        let cats = Categories::global();
        let df = df
            .lazy()
            .with_column(col(category_column).cast(DataType::Categorical(cats.clone(), cats.mapping())))
            .with_column(col(category_column).to_physical().alias("label"))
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

    pub fn get_balanced_sample(&self) -> Result<DataFrame, PolarsError> {
        let min_count = self
            .count_per_category()
            .collect()?
            .column("count")?
            .u32()?
            .get(0)
            .unwrap();

        let balanced_dataset = self
            .df
            .clone()
            .lazy()
            .group_by([col(&self.category_column)])
            .agg([col("*").sample_n(min_count.into(), true, Some(false), None)])
            .explode(
                all().exclude_cols([&self.category_column]),
                ExplodeOptions {
                    empty_as_null: true,
                    keep_nulls: true,
                },
            )
            .collect()?;
        Ok(balanced_dataset)
    }
}
