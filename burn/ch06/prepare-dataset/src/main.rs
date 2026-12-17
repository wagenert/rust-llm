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
    let balanced_sample = balanced_dataset.get_balanced_sample()?;
    for mut sample in balanced_sample.partition_by([COLUMN_NAME], true)? {
        let column = sample.column(COLUMN_NAME)?;
        let value = column.get(0)?;
        let path = format!("data/ch06/{}.csv", value);
        let file = File::create(path)?;
        let mut csv_writer = CsvWriter::new(file);
        csv_writer.finish(&mut sample)?;
    }
    Ok(())
}
