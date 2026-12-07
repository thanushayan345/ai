use std::path::Path;

use crate::error::{MjTokenizerError, Result};
use crate::vocabulary::{parse_file, write_contents, SpecialTokens, Vocabulary};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TokenizerConfig {
    pub add_bos: bool,
    pub add_eos: bool,
}

impl TokenizerConfig {
    pub const fn new() -> Self {
        Self {
            add_bos: false,
            add_eos: false,
        }
    }

    pub const fn with_bos(mut self, add_bos: bool) -> Self {
        self.add_bos = add_bos;
        self
    }

    pub const fn with_eos(mut self, add_eos: bool) -> Self {
        self.add_eos = add_eos;
        self
    }
}

#[derive(Clone, Debug)]
pub struct Tokenizer {
    vocabulary: Vocabulary,
    config: TokenizerConfig,
}

impl Tokenizer {
    pub fn build_from_texts<I, S>(texts: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        Self::build_from_texts_with_config(texts, TokenizerConfig::default())
    }

    pub fn build_from_texts_with_config<I, S>(texts: I, config: TokenizerConfig) -> Self
    where
        I: IntoIterator<Item = S>,
        S: AsRef<str>,
    {
        let mut characters = Vec::new();
        for text in texts {
            characters.extend(text.as_ref().chars());
        }

        Self::new(Vocabulary::from_chars(characters), config)
    }

    pub fn new(vocabulary: Vocabulary, config: TokenizerConfig) -> Self {
        Self { vocabulary, config }
    }

    pub const fn with_config(mut self, config: TokenizerConfig) -> Self {
        self.config = config;
        self
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        self.encode_with_config(text, self.config)
    }

    pub fn encode_with_config(&self, text: &str, config: TokenizerConfig) -> Vec<u32> {
        let special_tokens = self.vocabulary.special_tokens();
        let mut ids = Vec::with_capacity(text.chars().count() + 2);

        if config.add_bos {
            ids.push(special_tokens.bos());
        }

        for character in text.chars() {
            let id = self
                .vocabulary
                .char_id(character)
                .unwrap_or(special_tokens.unk());
            ids.push(id);
        }

        if config.add_eos {
            ids.push(special_tokens.eos());
        }

        ids
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String> {
        let special_tokens = self.vocabulary.special_tokens();
        let mut text = String::new();

        for &id in ids {
            if id == special_tokens.pad()
                || id == special_tokens.bos()
                || id == special_tokens.eos()
            {
                continue;
            }

            if id == special_tokens.unk() {
                text.push('\u{FFFD}');
                continue;
            }

            let character =
                self.vocabulary
                    .id_to_char(id)
                    .ok_or(MjTokenizerError::InvalidTokenId {
                        id,
                        vocab_size: self.vocabulary.vocab_size(),
                    })?;
            text.push(character);
        }

        Ok(text)
    }

    pub fn save(&self, path: impl AsRef<Path>) -> Result<()> {
        let contents = self
            .vocabulary
            .render(Some((self.config.add_bos, self.config.add_eos)));
        write_contents(path.as_ref(), &contents)
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let parsed = parse_file(path.as_ref())?;
        let config = TokenizerConfig {
            add_bos: parsed.add_bos.unwrap_or(false),
            add_eos: parsed.add_eos.unwrap_or(false),
        };

        Ok(Self::new(parsed.vocabulary, config))
    }

    pub fn vocab_size(&self) -> usize {
        self.vocabulary.vocab_size()
    }

    pub fn vocabulary(&self) -> &Vocabulary {
        &self.vocabulary
    }

    pub fn config(&self) -> TokenizerConfig {
        self.config
    }

    pub fn special_tokens(&self) -> SpecialTokens {
        self.vocabulary.special_tokens()
    }
}
