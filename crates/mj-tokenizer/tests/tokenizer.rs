use std::collections::BTreeSet;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use mj_tokenizer::{
    MjTokenizerError, Tokenizer, TokenizerConfig, Vocabulary, BOS_ID, EOS_ID, PAD_ID, UNK_ID,
};

fn temp_path(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock must be after the Unix epoch")
        .as_nanos();
    std::env::temp_dir().join(format!(
        "mj-tokenizer-{label}-{}-{nanos}.txt",
        std::process::id()
    ))
}

fn unique_char_count(text: &str) -> usize {
    text.chars().collect::<BTreeSet<_>>().len()
}

#[test]
fn round_trips_english_text() {
    let text = "Hello, world!";
    let tokenizer = Tokenizer::build_from_texts([text]);

    assert_eq!(tokenizer.decode(&tokenizer.encode(text)).unwrap(), text);
    assert_eq!(tokenizer.vocab_size(), 4 + unique_char_count(text));

    for character in text.chars() {
        assert!(tokenizer.vocabulary().char_id(character).is_some());
    }
}

#[test]
fn round_trips_tamil_text() {
    let text = "தமிழ் மொழி";
    let tokenizer = Tokenizer::build_from_texts([text]);

    assert_eq!(tokenizer.decode(&tokenizer.encode(text)).unwrap(), text);
    assert_eq!(tokenizer.vocab_size(), 4 + unique_char_count(text));

    for character in text.chars() {
        let id = tokenizer.vocabulary().char_id(character).unwrap();
        assert!(id >= 4);
    }
}

#[test]
fn round_trips_mixed_tamil_and_english() {
    let text = "Hello தமிழ், MiniJarvis 2026!";
    let tokenizer = Tokenizer::build_from_texts([text]);

    assert_eq!(tokenizer.decode(&tokenizer.encode(text)).unwrap(), text);
}

#[test]
fn round_trips_numbers_and_punctuation() {
    let text = "2026: +42.5% #1, (ok)?";
    let tokenizer = Tokenizer::build_from_texts([text]);

    assert_eq!(tokenizer.decode(&tokenizer.encode(text)).unwrap(), text);

    for character in ['0', ':', '+', '.', '%', '#', ',', '(', ')', '?'] {
        assert!(tokenizer.vocabulary().char_id(character).is_some());
    }
}

#[test]
fn round_trips_whitespace() {
    let text = " a b\tc\r\nd  \n";
    let tokenizer = Tokenizer::build_from_texts([text]);

    assert_eq!(tokenizer.decode(&tokenizer.encode(text)).unwrap(), text);

    for character in [' ', '\t', '\r', '\n'] {
        assert!(tokenizer.vocabulary().char_id(character).is_some());
    }
}

#[test]
fn round_trips_unicode_text() {
    let text = "café e\u{301} 😀 தமிழ்";
    let tokenizer = Tokenizer::build_from_texts([text]);

    assert_eq!(tokenizer.decode(&tokenizer.encode(text)).unwrap(), text);
}

#[test]
fn maps_unknown_characters_to_unk() {
    let tokenizer = Tokenizer::build_from_texts(["abc"]);
    let ids = tokenizer.encode("abz");

    assert_eq!(
        ids,
        vec![
            tokenizer.vocabulary().char_id('a').unwrap(),
            tokenizer.vocabulary().char_id('b').unwrap(),
            UNK_ID,
        ]
    );
    assert_eq!(tokenizer.decode(&ids).unwrap(), "ab\u{FFFD}");
}

#[test]
fn handles_empty_input() {
    let tokenizer = Tokenizer::build_from_texts(std::iter::empty::<&str>());

    assert!(tokenizer.encode("").is_empty());
    assert_eq!(tokenizer.decode(&[]).unwrap(), "");
    assert_eq!(tokenizer.vocab_size(), 4);

    let tokenizer = Tokenizer::build_from_texts_with_config(
        std::iter::empty::<&str>(),
        TokenizerConfig::new().with_bos(true).with_eos(true),
    );

    assert_eq!(tokenizer.encode(""), vec![BOS_ID, EOS_ID]);
    assert_eq!(tokenizer.decode(&[BOS_ID, EOS_ID]).unwrap(), "");
}

#[test]
fn saves_and_loads_vocabulary() {
    let text = "Hello\nதமிழ் 123!";
    let tokenizer = Tokenizer::build_from_texts_with_config(
        [text],
        TokenizerConfig::new().with_bos(true).with_eos(true),
    );

    let tokenizer_path = temp_path("tokenizer");
    tokenizer.save(&tokenizer_path).unwrap();
    let loaded = Tokenizer::load(&tokenizer_path).unwrap();

    assert_eq!(loaded.config(), tokenizer.config());
    assert_eq!(loaded.vocab_size(), tokenizer.vocab_size());
    assert_eq!(loaded.encode(text), tokenizer.encode(text));
    assert_eq!(loaded.decode(&loaded.encode(text)).unwrap(), text);

    let vocabulary_path = temp_path("vocabulary");
    tokenizer.vocabulary().save(&vocabulary_path).unwrap();
    let loaded_vocabulary = Vocabulary::load(&vocabulary_path).unwrap();

    assert_eq!(loaded_vocabulary.vocab_size(), tokenizer.vocab_size());
    for (id, character) in tokenizer.vocabulary().char_entries() {
        assert_eq!(loaded_vocabulary.id_to_char(id), Some(character));
        assert_eq!(loaded_vocabulary.char_id(character), Some(id));
    }

    let _ = std::fs::remove_file(tokenizer_path);
    let _ = std::fs::remove_file(vocabulary_path);
}

#[test]
fn handles_special_tokens() {
    let tokenizer = Tokenizer::build_from_texts_with_config(
        ["Hi"],
        TokenizerConfig::new().with_bos(true).with_eos(true),
    );
    let special = tokenizer.special_tokens();

    assert_eq!(
        (special.pad(), special.unk(), special.bos(), special.eos()),
        (PAD_ID, UNK_ID, BOS_ID, EOS_ID)
    );
    assert_eq!(special.name(PAD_ID), Some("<pad>"));
    assert_eq!(special.id("<eos>"), Some(EOS_ID));

    let ids = tokenizer.encode("Hi");
    assert_eq!(ids.first(), Some(&BOS_ID));
    assert_eq!(ids.last(), Some(&EOS_ID));
    assert_eq!(tokenizer.decode(&ids).unwrap(), "Hi");

    assert_eq!(
        tokenizer.decode(&[PAD_ID, BOS_ID, UNK_ID, EOS_ID]).unwrap(),
        "\u{FFFD}"
    );
}

#[test]
fn rejects_invalid_token_ids_on_decode() {
    let tokenizer = Tokenizer::build_from_texts(["ok"]);
    let invalid_id = tokenizer.vocab_size() as u32;

    let error = tokenizer.decode(&[invalid_id]).unwrap_err();

    match error {
        MjTokenizerError::InvalidTokenId { id, vocab_size } => {
            assert_eq!(id, invalid_id);
            assert_eq!(vocab_size, tokenizer.vocab_size());
        }
        other => panic!("unexpected error: {other}"),
    }
}
