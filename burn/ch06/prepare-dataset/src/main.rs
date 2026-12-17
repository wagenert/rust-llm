use std::fs::File;

use polars::prelude::*;

use prepare_dataset::BalancedDataset;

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
    let balanced_dataset = BalancedDataset::create(df, COLUMN_NAME)?;
    let mut balanced_sample = balanced_dataset.get_balanced_sample()?;
    println!("{}", balanced_sample);
    let file = File::create("data/ch06/sample.csv")?;
    let mut csv_writer = CsvWriter::new(file);
    csv_writer.finish(&mut balanced_sample)?;
    let count_df = balanced_sample
        .clone()
        .lazy()
        .group_by([col("label")])
        .agg([col("*").count()])
        .collect()?;
    println!("{}", count_df);
    let labelled_df = balanced_sample
        .lazy()
        .with_column(col("label").to_physical().alias("physical"))
        .collect()?;
    println!("{}", labelled_df);
    Ok(())
}
