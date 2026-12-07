use std::path::{Path, PathBuf};

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct TextDocument {
    id: String,
    source: PathBuf,
    record: usize,
    text: String,
}

impl TextDocument {
    pub fn new(
        id: impl Into<String>,
        source: impl Into<PathBuf>,
        record: usize,
        text: impl Into<String>,
    ) -> Self {
        Self {
            id: id.into(),
            source: source.into(),
            record,
            text: text.into(),
        }
    }

    pub fn id(&self) -> &str {
        &self.id
    }

    pub fn source(&self) -> &Path {
        &self.source
    }

    pub fn record(&self) -> usize {
        self.record
    }

    pub fn text(&self) -> &str {
        &self.text
    }

    pub fn char_count(&self) -> usize {
        self.text.chars().count()
    }

    pub fn is_empty(&self) -> bool {
        self.text.is_empty()
    }

    pub fn into_text(self) -> String {
        self.text
    }
}

#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DocumentSplitConfig {
    pub separator: Option<String>,
    pub min_chars: usize,
}

impl DocumentSplitConfig {
    pub const fn none() -> Self {
        Self {
            separator: None,
            min_chars: 0,
        }
    }

    pub fn delimiter(separator: impl Into<String>) -> Self {
        Self {
            separator: Some(separator.into()),
            min_chars: 0,
        }
    }

    pub fn blank_line() -> Self {
        Self::delimiter("\n\n")
    }

    pub const fn with_min_chars(mut self, min_chars: usize) -> Self {
        self.min_chars = min_chars;
        self
    }

    pub fn split(&self, document: &TextDocument, text: &str) -> Vec<TextDocument> {
        let Some(separator) = self.separator.as_deref() else {
            return vec![TextDocument::new(
                document.id.clone(),
                document.source.clone(),
                document.record,
                text,
            )];
        };

        if separator.is_empty() {
            return vec![TextDocument::new(
                document.id.clone(),
                document.source.clone(),
                document.record,
                text,
            )];
        }

        text.split(separator)
            .enumerate()
            .filter(|(_, part)| part.chars().count() >= self.min_chars)
            .map(|(part_index, part)| {
                TextDocument::new(
                    format!("{}#{part_index}", document.id),
                    document.source.clone(),
                    document.record,
                    part,
                )
            })
            .collect()
    }
}
