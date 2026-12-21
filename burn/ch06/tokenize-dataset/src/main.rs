use polars::prelude::*;
use tokenize_dataset::TokenizedDataset;

static FILENAME: &str = "data/ch06/sample.csv";

fn load_csv_dataframe_from_file(path: &str, read_options: CsvReadOptions) -> Result<DataFrame, PolarsError> {
    read_options.try_into_reader_with_file_path(Some(path.into()))?.finish()
}

fn main() -> PolarsResult<()> {
    let parse_options = CsvParseOptions::default()
        .with_separator('|' as u8)
        .with_quote_char(None);
    let read_options = CsvReadOptions::default()
        .with_has_header(false)
        .with_parse_options(parse_options);
    let mut df = load_csv_dataframe_from_file(FILENAME, read_options)?;
    df.set_column_names(&["category", "content"])?;
    println!("{}", df);
    Ok(())
}
