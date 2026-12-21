use polars::prelude::*;
use tiktoken::CoreBpe;

#[derive(Debug)]
pub struct TokenizedDataset {
    df: DataFrame,
}

impl TokenizedDataset {
    pub fn build(
        df: DataFrame,
        tokenizer: &CoreBpe,
        category_column: &str,
        content_column: &str,
        padding_value: Option<u32>,
        truncate_encoding: Option<usize>,
    ) -> Result<Self, PolarsError> {
        let content = df.column(content_column)?.str()?;
        let mut tokens =
            ListPrimitiveChunkedBuilder::<UInt32Type>::new("token_ids".into(), content.len(), 0, DataType::UInt32);

        let mut max_len = 0usize;
        let mut encoded_content: Vec<Option<Vec<u32>>> = Vec::<Option<Vec<u32>>>::with_capacity(content.len());

        for row_content in content.iter() {
            match row_content {
                Some(text) => {
                    let encoded_row = tokenizer.encode(text);
                    max_len = usize::max(max_len, encoded_row.len());
                    encoded_content.push(Some(encoded_row));
                }
                None => encoded_content.push(None),
            }
        }

        if let Some(padding_char) = padding_value {
            let truncation_length = if let Some(truncate_encoding) = truncate_encoding {
                truncate_encoding
            } else {
                max_len
            };
            encoded_content = encoded_content
                .iter()
                .map(|enc_val| {
                    let truncated_value = match enc_val.clone() {
                        Some(mut encoded_vec) => {
                            if encoded_vec.len() < truncation_length {
                                let mut padding = vec![padding_char; truncation_length - encoded_vec.len()];
                                encoded_vec.append(&mut padding);
                                Some(encoded_vec)
                            } else if encoded_vec.len() > truncation_length {
                                return Some(encoded_vec[0..truncation_length].to_vec());
                            } else {
                                Some(encoded_vec[..].to_vec())
                            }
                        }
                        None => Some(vec![padding_char; truncation_length]),
                    };
                    truncated_value
                })
                .collect();
        }

        for text in encoded_content.iter() {
            match text {
                Some(text) => {
                    tokens.append_slice(&text);
                }
                None => tokens.append_null(),
            }
        }

        let mut df = df;
        df.with_column(tokens.finish().into_column())?;

        let tokenized_df = df.lazy().with_columns([col(category_column).to_physical()]).collect()?;

        Ok(Self { df: tokenized_df })
    }
}
