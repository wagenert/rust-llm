use polars::prelude::*;
use std::ops::Deref;
use tiktoken::CoreBpe;

#[derive(Debug)]
pub struct TokenizedDataset {
    df: DataFrame,
}

impl Deref for TokenizedDataset {
    type Target = DataFrame;
    fn deref(&self) -> &DataFrame {
        &self.df
    }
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

        let encoded_content = match (truncate_encoding, padding_value) {
            (None, None) => encoded_content,
            (Some(truncate_length), None) => encoded_content
                .iter()
                .map(|row_opt| {
                    if let Some(row) = row_opt {
                        if row.len() > truncate_length {
                            Some(row[0..truncate_length].to_vec())
                        } else {
                            Some(row.to_vec())
                        }
                    } else {
                        None
                    }
                })
                .collect(),
            (None, Some(padding_token)) => encoded_content
                .iter_mut()
                .map(|row_opt| {
                    if let Some(row) = row_opt {
                        if row.len() < max_len {
                            let mut padding = vec![padding_token; max_len - row.len()];
                            row.append(&mut padding);
                            Some(row.to_vec())
                        } else {
                            Some(row.to_vec())
                        }
                    } else {
                        Some(vec![padding_token; max_len])
                    }
                })
                .collect(),
            (Some(truncate_length), Some(padding_token)) => encoded_content
                .iter_mut()
                .map(|row_opt| {
                    if let Some(row) = row_opt {
                        if row.len() <= truncate_length {
                            let mut padding = vec![padding_token; truncate_length - row.len()];
                            row.append(&mut padding);
                            Some(row.to_vec())
                        } else {
                            Some(row[0..truncate_length].to_vec())
                        }
                    } else {
                        Some(vec![padding_token; truncate_length])
                    }
                })
                .collect(),
        };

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

#[cfg(test)]
mod test {
    use crate::TokenizedDataset;
    use polars::prelude::*;
    use std::collections::HashSet;

    #[test]
    fn test_tokenize_dataset_without_padding() {
        let df = df!("category" => [1, 1, 0], "content" => ["text1", "text2", "text3 and some"]).unwrap();
        let tokenizer = tiktoken::get_encoding("gpt2").unwrap();
        let tokenized_dataset = TokenizedDataset::build(df, tokenizer, "category", "content", None, None).unwrap();
        assert!(tokenized_dataset.df.height() > 0);

        let lists = tokenized_dataset.column("token_ids").unwrap().list().unwrap();
        let lengths: HashSet<usize> = (0..lists.len())
            .filter_map(|idx| lists.get_as_series(idx).map(|list| list.len()))
            .collect();
        assert!(lengths.len() > 1);
    }

    #[test]
    fn test_tokenize_dataset_with_padding() {
        let df = df!("category" => [1, 1, 0], "content" => ["text1", "text2", "text3 and some"]).unwrap();
        let tokenizer = tiktoken::get_encoding("gpt2").unwrap();
        let tokenized_dataset = TokenizedDataset::build(df, tokenizer, "category", "content", Some(0), None).unwrap();
        assert!(tokenized_dataset.df.height() > 0);

        let lists = tokenized_dataset.column("token_ids").unwrap().list().unwrap();
        let lengths: HashSet<usize> = (0..lists.len())
            .filter_map(|idx| lists.get_as_series(idx).map(|list| list.len()))
            .collect();
        assert!(lengths.len() == 1);
    }

    #[test]
    fn test_tokenize_dataset_with_truncation() {
        let max_list_len = 3;
        let df = df!("category" => [1, 1, 0], "content" => ["text1", "text2", "text3 and some"]).unwrap();
        let tokenizer = tiktoken::get_encoding("gpt2").unwrap();
        let tokenized_dataset =
            TokenizedDataset::build(df, tokenizer, "category", "content", None, Some(max_list_len)).unwrap();
        assert!(tokenized_dataset.df.height() > 0);

        let lists = tokenized_dataset.column("token_ids").unwrap().list().unwrap();
        let all_lengths_within_limit = (0..lists.len())
            .filter_map(|idx| lists.get_as_series(idx).map(|list| list.len()))
            .all(|list_len| list_len <= max_list_len);
        assert!(all_lengths_within_limit);
    }

    #[test]
    fn test_tokenize_dataset_with_padding_and_truncation() {
        let max_list_len = 3;
        let df = df!("category" => [1, 1, 0], "content" => ["text1", "text2", "text3 and some"]).unwrap();
        let tokenizer = tiktoken::get_encoding("gpt2").unwrap();
        let tokenized_dataset =
            TokenizedDataset::build(df, tokenizer, "category", "content", Some(0), Some(max_list_len)).unwrap();
        assert!(tokenized_dataset.df.height() > 0);

        let lists = tokenized_dataset.column("token_ids").unwrap().list().unwrap();
        let all_lengths_within_limit = (0..lists.len())
            .filter_map(|idx| lists.get_as_series(idx).map(|list| list.len()))
            .all(|list_len| list_len == max_list_len);
        assert!(all_lengths_within_limit);
    }
}
