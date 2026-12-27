use std::fs::File;

use polars::prelude::*;

use prepare_dataset::CategoricalDataset;
use tracing::Level;
use tracing::info;
use tracing_subscriber::FmtSubscriber;

const COLUMN_NAME: &str = "category";
const OUTPUT_FILENAME: &str = "data/ch06/sample.csv";
const TRAINING_FILENAME: &str = "data/ch06/training.csv";
const VALIDATION_FILENAME: &str = "data/ch06/validation.csv";
const TEST_FILENAME: &str = "data/ch06/test.csv";

fn load_csv_dataframe_from_file(path: &str, read_options: CsvReadOptions) -> Result<DataFrame, PolarsError> {
    read_options.try_into_reader_with_file_path(Some(path.into()))?.finish()
}

fn write_dataframe_to_csv_file(df: &mut DataFrame, path: &str) -> Result<(), PolarsError> {
    let file = File::create(path)?;
    let mut csv_writer = CsvWriter::new(file).include_header(true).with_separator('|' as u8);
    csv_writer.finish(df)?;
    Ok(())
}

fn main() -> PolarsResult<()> {
    let subscriber = FmtSubscriber::builder().with_max_level(Level::TRACE).finish();
    tracing::subscriber::set_global_default(subscriber).expect("Can not set global subscriber");
    info!("Reading csv file");
    let path = "data/ch06/sms+spam+collection/SMSSpamCollection";
    let parse_options = CsvParseOptions::default()
        .with_separator('\t' as u8)
        .with_quote_char(None);
    let read_options = CsvReadOptions::default()
        .with_has_header(false)
        .with_parse_options(parse_options);
    let mut df = load_csv_dataframe_from_file(path, read_options)?;
    df.set_column_names(&["category", "content"])?;
    info!("Successfully loaded dataset");
    let column_names: Vec<&str> = df.columns().iter().map(|col| col.name().as_str()).collect();
    info!("Column names {:?}", column_names);
    let balanced_dataset = CategoricalDataset::create(df, COLUMN_NAME)?;
    let mut balanced_sample = balanced_dataset.get_balanced_sample()?.drop("label")?;
    balanced_sample = balanced_sample.sample_n_literal(balanced_sample.height(), false, Some(true), None)?;
    info!("Writing balanced sample");
    write_dataframe_to_csv_file(&mut balanced_sample, OUTPUT_FILENAME)?;
    let validation_idx = (balanced_sample.height() as f32 * 0.7) as usize;
    let test_idx = (balanced_sample.height() as f32 * 0.1) as usize + validation_idx;
    info!("Writing training dataset");
    let mut training_dataset = balanced_sample.slice(0, validation_idx);
    write_dataframe_to_csv_file(&mut training_dataset, TRAINING_FILENAME)?;
    info!("Writing validation dataset");
    let mut validation_dataset = balanced_sample.slice(validation_idx as i64, test_idx);
    write_dataframe_to_csv_file(&mut validation_dataset, VALIDATION_FILENAME)?;
    info!("Writing test dataset");
    let mut test_dataset = balanced_sample.slice(test_idx as i64, balanced_sample.height());
    write_dataframe_to_csv_file(&mut test_dataset, TEST_FILENAME)?;

    Ok(())
}
