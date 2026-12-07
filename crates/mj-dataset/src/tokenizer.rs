use std::fmt;

use mj_tokenizer::{ByteBpeTokenizer, SpecialTokens, Tokenizer};

/// Identifies which tokenizer produced a dataset's token ids.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub enum TokenizerKind {
    #[default]
    Character,
    ByteBpe,
}

impl TokenizerKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Character => "character",
            Self::ByteBpe => "byte_bpe",
        }
    }
}

impl fmt::Display for TokenizerKind {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(self.as_str())
    }
}

/// Text encoding contract used by dataset construction.
///
/// Implementations must return token ids smaller than [`vocab_size`], must not
/// mutate their vocabulary or merge rules during encoding, and must include
/// BOS/EOS only when their own configuration enables it. Dataset construction
/// never trains or fits a tokenizer.
///
/// [`vocab_size`]: DatasetTokenizer::vocab_size
pub trait DatasetTokenizer {
    fn kind(&self) -> TokenizerKind;

    fn vocab_size(&self) -> usize;

    fn encode(&self, text: &str) -> Vec<u32>;

    fn special_tokens(&self) -> SpecialTokens;

    fn add_bos(&self) -> bool;

    fn add_eos(&self) -> bool;
}

impl DatasetTokenizer for Tokenizer {
    fn kind(&self) -> TokenizerKind {
        TokenizerKind::Character
    }

    fn vocab_size(&self) -> usize {
        Tokenizer::vocab_size(self)
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        Tokenizer::encode(self, text)
    }

    fn special_tokens(&self) -> SpecialTokens {
        Tokenizer::special_tokens(self)
    }

    fn add_bos(&self) -> bool {
        self.config().add_bos
    }

    fn add_eos(&self) -> bool {
        self.config().add_eos
    }
}

impl DatasetTokenizer for ByteBpeTokenizer {
    fn kind(&self) -> TokenizerKind {
        TokenizerKind::ByteBpe
    }

    fn vocab_size(&self) -> usize {
        ByteBpeTokenizer::vocab_size(self)
    }

    fn encode(&self, text: &str) -> Vec<u32> {
        ByteBpeTokenizer::encode(self, text)
    }

    fn special_tokens(&self) -> SpecialTokens {
        ByteBpeTokenizer::special_tokens(self)
    }

    fn add_bos(&self) -> bool {
        self.config().add_bos
    }

    fn add_eos(&self) -> bool {
        self.config().add_eos
    }
}
