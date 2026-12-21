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
    let tokenizer = tiktoken::get_encoding("gpt-2").unwrap();
    let padding_enc = tokenizer.encode("<|endoftext|>");
    let padding_value = if padding_enc.len() == 1 {
        padding_enc.get(0).unwrap()
    } else {
        panic!("Padding token must be a single token");
    };
    let tokenized_df = TokenizedDataset::build(df, tokenizer, "category", "content", Some(*padding_value), None)?;
    println!("{:?}", tokenized_df);
    Ok(())
}
