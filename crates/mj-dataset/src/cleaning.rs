#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CleaningConfig {
    pub normalize_line_endings: bool,
    pub remove_control_chars: bool,
    pub collapse_whitespace: bool,
    pub trim: bool,
}

impl CleaningConfig {
    pub const fn preserve() -> Self {
        Self {
            normalize_line_endings: false,
            remove_control_chars: false,
            collapse_whitespace: false,
            trim: false,
        }
    }

    pub const fn normalize_whitespace() -> Self {
        Self {
            normalize_line_endings: true,
            remove_control_chars: true,
            collapse_whitespace: true,
            trim: true,
        }
    }

    pub const fn with_normalize_line_endings(mut self, enabled: bool) -> Self {
        self.normalize_line_endings = enabled;
        self
    }

    pub const fn with_remove_control_chars(mut self, enabled: bool) -> Self {
        self.remove_control_chars = enabled;
        self
    }

    pub const fn with_collapse_whitespace(mut self, enabled: bool) -> Self {
        self.collapse_whitespace = enabled;
        self
    }

    pub const fn with_trim(mut self, enabled: bool) -> Self {
        self.trim = enabled;
        self
    }

    pub fn clean(&self, text: &str) -> String {
        clean_text(text, self)
    }
}

impl Default for CleaningConfig {
    fn default() -> Self {
        Self::preserve()
    }
}

pub fn clean_text(text: &str, config: &CleaningConfig) -> String {
    let mut cleaned = if config.normalize_line_endings {
        text.replace("\r\n", "\n").replace('\r', "\n")
    } else {
        text.to_string()
    };

    if config.remove_control_chars {
        cleaned
            .retain(|character| !character.is_control() || character == '\n' || character == '\t');
    }

    if config.collapse_whitespace {
        cleaned = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    }

    if config.trim {
        cleaned = cleaned.trim().to_string();
    }

    cleaned
}
