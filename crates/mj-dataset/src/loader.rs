use std::fs::{self, File};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};

use serde_json::Value;

use crate::document::TextDocument;
use crate::error::{MjDatasetError, Result};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoaderConfig {
    pub text_field: String,
}

impl LoaderConfig {
    pub fn new(text_field: impl Into<String>) -> Self {
        Self {
            text_field: text_field.into(),
        }
    }

    pub fn with_text_field(mut self, text_field: impl Into<String>) -> Self {
        self.text_field = text_field.into();
        self
    }
}

impl Default for LoaderConfig {
    fn default() -> Self {
        Self::new("text")
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TextFormat {
    Txt,
    Jsonl,
}

impl TextFormat {
    pub fn from_path(path: &Path) -> Result<Self> {
        let extension = path
            .extension()
            .and_then(|extension| extension.to_str())
            .unwrap_or_default();

        if extension.eq_ignore_ascii_case("txt") {
            Ok(Self::Txt)
        } else if extension.eq_ignore_ascii_case("jsonl") {
            Ok(Self::Jsonl)
        } else {
            Err(MjDatasetError::UnsupportedFormat {
                path: path.to_path_buf(),
            })
        }
    }
}

pub fn load_documents(path: impl AsRef<Path>) -> Result<Vec<TextDocument>> {
    load_documents_with_config(path, &LoaderConfig::default())
}

pub fn load_documents_with_config(
    path: impl AsRef<Path>,
    config: &LoaderConfig,
) -> Result<Vec<TextDocument>> {
    let mut documents = Vec::new();
    visit_documents(path, config, |document| {
        documents.push(document);
        Ok(())
    })?;
    Ok(documents)
}

pub fn visit_documents(
    path: impl AsRef<Path>,
    config: &LoaderConfig,
    mut visitor: impl FnMut(TextDocument) -> Result<()>,
) -> Result<()> {
    let path = path.as_ref();
    match TextFormat::from_path(path)? {
        TextFormat::Txt => load_txt_with_visitor(path, &mut visitor),
        TextFormat::Jsonl => {
            for document in iter_jsonl(path, config)? {
                visitor(document?)?;
            }
            Ok(())
        }
    }
}

pub fn load_txt(path: impl AsRef<Path>) -> Result<Vec<TextDocument>> {
    let path = path.as_ref();
    let mut documents = Vec::new();
    load_txt_with_visitor(path, &mut |document| {
        documents.push(document);
        Ok(())
    })?;
    Ok(documents)
}

pub fn load_jsonl(path: impl AsRef<Path>, config: &LoaderConfig) -> Result<Vec<TextDocument>> {
    iter_jsonl(path, config)?.collect()
}

pub fn iter_jsonl(
    path: impl AsRef<Path>,
    config: &LoaderConfig,
) -> Result<JsonlDocumentIter<BufReader<File>>> {
    let path = path.as_ref();
    let file = File::open(path).map_err(|source| MjDatasetError::Io {
        operation: "open dataset file",
        path: path.to_path_buf(),
        source,
    })?;

    Ok(JsonlDocumentIter::new(
        BufReader::new(file),
        path.to_path_buf(),
        config.clone(),
    ))
}

pub struct JsonlDocumentIter<R> {
    reader: R,
    path: PathBuf,
    config: LoaderConfig,
    line_number: usize,
}

impl<R> JsonlDocumentIter<R> {
    pub fn new(reader: R, path: PathBuf, config: LoaderConfig) -> Self {
        Self {
            reader,
            path,
            config,
            line_number: 0,
        }
    }
}

impl<R: BufRead> Iterator for JsonlDocumentIter<R> {
    type Item = Result<TextDocument>;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            let mut buffer = Vec::new();
            let bytes_read = match self.reader.read_until(b'\n', &mut buffer) {
                Ok(bytes_read) => bytes_read,
                Err(source) => {
                    return Some(Err(MjDatasetError::Io {
                        operation: "read dataset file",
                        path: self.path.clone(),
                        source,
                    }));
                }
            };

            if bytes_read == 0 {
                return None;
            }

            self.line_number += 1;

            if buffer.last() == Some(&b'\n') {
                buffer.pop();
                if buffer.last() == Some(&b'\r') {
                    buffer.pop();
                }
            }

            if buffer.iter().all(|byte| byte.is_ascii_whitespace()) {
                continue;
            }

            return Some(self.parse_record(buffer));
        }
    }
}

impl<R> JsonlDocumentIter<R> {
    fn parse_record(&self, buffer: Vec<u8>) -> Result<TextDocument> {
        let line = match String::from_utf8(buffer) {
            Ok(line) => line,
            Err(error) => {
                let valid_up_to = error.utf8_error().valid_up_to();
                return Err(MjDatasetError::InvalidUtf8 {
                    path: self.path.clone(),
                    line: self.line_number,
                    valid_up_to,
                });
            }
        };

        let value: Value =
            serde_json::from_str(&line).map_err(|error| MjDatasetError::InvalidJson {
                path: self.path.clone(),
                line: self.line_number,
                message: error.to_string(),
            })?;

        let object = value
            .as_object()
            .ok_or_else(|| MjDatasetError::InvalidJson {
                path: self.path.clone(),
                line: self.line_number,
                message: format!("record must be a JSON object, got {}", json_type(&value)),
            })?;

        let text = object.get(&self.config.text_field).ok_or_else(|| {
            MjDatasetError::MissingTextField {
                path: self.path.clone(),
                line: self.line_number,
                field: self.config.text_field.clone(),
            }
        })?;

        let text = text
            .as_str()
            .ok_or_else(|| MjDatasetError::NonStringTextField {
                path: self.path.clone(),
                line: self.line_number,
                field: self.config.text_field.clone(),
                actual: json_type(text),
            })?;

        Ok(TextDocument::new(
            format!("{}:{}", self.path.display(), self.line_number),
            self.path.clone(),
            self.line_number,
            text,
        ))
    }
}

fn load_txt_with_visitor(
    path: &Path,
    visitor: &mut impl FnMut(TextDocument) -> Result<()>,
) -> Result<()> {
    let text = read_utf8_file(path)?;
    visitor(TextDocument::new(
        path.display().to_string(),
        path.to_path_buf(),
        1,
        text,
    ))
}

fn read_utf8_file(path: &Path) -> Result<String> {
    let bytes = fs::read(path).map_err(|source| MjDatasetError::Io {
        operation: "read dataset file",
        path: path.to_path_buf(),
        source,
    })?;

    match String::from_utf8(bytes) {
        Ok(text) => Ok(text),
        Err(error) => {
            let valid_up_to = error.utf8_error().valid_up_to();
            let line = error.as_bytes()[..valid_up_to]
                .iter()
                .filter(|byte| **byte == b'\n')
                .count()
                + 1;
            Err(MjDatasetError::InvalidUtf8 {
                path: path.to_path_buf(),
                line,
                valid_up_to,
            })
        }
    }
}

fn json_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}
