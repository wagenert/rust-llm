use polars::prelude::*;
use tokenize_dataset::TokenizedDataset;
use tracing::{Level, error, info};
use tracing_subscriber::FmtSubscriber;

static FILENAME: &str = "data/ch06/sample.csv";

fn load_csv_dataframe_from_file(path: &str, read_options: CsvReadOptions) -> Result<DataFrame, PolarsError> {
    read_options.try_into_reader_with_file_path(Some(path.into()))?.finish()
}

fn read_csv(filename: &str) -> PolarsResult<DataFrame> {
    let parse_options = CsvParseOptions::default()
        .with_separator('|' as u8)
        .with_quote_char(Some('"' as u8));
    let read_options = CsvReadOptions::default()
        .with_has_header(true)
        .with_parse_options(parse_options);
    info!("Loading csv dataframe");
    let mut df = load_csv_dataframe_from_file(filename, read_options)?;
    df.set_column_names(&["category", "content"])?;
    let cats = Categories::global();
    let cat_column = df
        .column("category")
        .unwrap()
        .cast(&DataType::Categorical(cats.clone(), cats.mapping()))?;
    df.with_column(cat_column)?;
    df = df.sample_n_literal(df.height(), false, Some(true), None)?;
    Ok(df)
}

fn main() -> PolarsResult<()> {
    let subscriber = FmtSubscriber::builder().with_max_level(Level::TRACE).finish();
    tracing::subscriber::set_global_default(subscriber).expect("Can not set global subscriber");
    info!("Creating tokenizer");
    let tokenizer = tiktoken::get_encoding("gpt2").unwrap();
    let padding_enc = tokenizer.encode_with_special_tokens("<|endoftext|>");
    info!("Encoded padding token {:?}", padding_enc);
    let padding_value = if padding_enc.len() == 1 {
        padding_enc.get(0).unwrap()
    } else {
        error!("Padding token decodes to more than one encoded token");
        panic!("Padding token must be a single token");
    };

    let df = read_csv(FILENAME)?;

    let tokenized_df = TokenizedDataset::build(df, tokenizer, "category", "content", Some(*padding_value), None)?;
    println!("{:?}", tokenized_df);
    Ok(())
}
