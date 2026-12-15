use std::fs::File;

use polars::prelude::*;

struct BalancedDataSet {
    df: DataFrame,
    category_column: String,
}

impl BalancedDataSet {
    pub fn new(df: DataFrame, category_column: &str) -> Self {
        let cats = Categories::global();
        let df = df
            .lazy()
            .with_columns(vec![
                col(category_column)
                    .cast(DataType::Categorical(cats.clone(), cats.mapping()))
                    .alias(category_column),
            ])
            .collect()
            .unwrap();
        Self {
            df,
            category_column: category_column.to_string(),
        }
    }

    fn get_balanced_sample(&self) -> Result<DataFrame, PolarsError> {
        let min_count = self
            .df
            .clone()
            .lazy()
            .group_by([col(&self.category_column)])
            .agg([len().alias("count")])
            .select([col("count").min()])
            .collect()?
            .column("count")?
            .u32()?
            .min()
            .unwrap_or(0);

        let df_undersampled = self
            .df
            .clone()
            .lazy()
            .filter(
                int_range(lit(0), len(), 1, DataType::UInt32)
                    .shuffle(Some(42))
                    .over([col(&self.category_column)])?
                    .lt(lit(min_count)),
            )
            .collect()?;
        Ok(df_undersampled)
    }
}

fn load_csv_dataframe_from_file(path: &str, read_options: CsvReadOptions) -> Result<DataFrame, PolarsError> {
    read_options.try_into_reader_with_file_path(Some(path.into()))?.finish()
}

const COLUMN_NAME: &str = "category";
fn main() -> PolarsResult<()> {
    let path = "data/ch06/sms+spam+collection/SMSSpamCollection";
    let parse_options = CsvParseOptions::default()
        .with_separator('\t' as u8)
        .with_quote_char(None);
    let read_options = CsvReadOptions::default()
        .with_has_header(false)
        .with_parse_options(parse_options);
    let mut df = load_csv_dataframe_from_file(path, read_options)?;
    df.set_column_names(&["category", "content"])?;
    println!("Successfully loaded dataset");
    let column_names: Vec<&str> = df.columns().iter().map(|col| col.name().as_str()).collect();
    println!("Column names {:?}", column_names);
    let balanced_dataset = BalancedDataSet::new(df, COLUMN_NAME);
    let mut balanced_sample = balanced_dataset.get_balanced_sample()?;
    let path = "data/ch06/sample.csv";
    let file = File::create(path)?;
    let mut csv_writer = CsvWriter::new(file);
    csv_writer.finish(&mut balanced_sample)?;
    Ok(())
}
