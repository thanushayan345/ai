use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use mj_tokenizer::{
    BpeTrainConfig, ByteBpeConfig, ByteBpeTokenizer, MergeRule, MjTokenizerError, BOS_ID,
    BYTE_TOKEN_BASE, BYTE_VOCAB_SIZE, EOS_ID, PAD_ID, UNK_ID,
};

fn temp_path(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock")
        .as_nanos();
    std::env::temp_dir().join(format!("mj-bpe-{label}-{}-{nanos}.txt", std::process::id()))
}

fn sample_corpus() -> Vec<&'static str> {
    vec![
        "தமிழ் மொழி அழகானது.",
        "MiniJarvis learns Tamil and English.",
        "தமிழ் and English mix well: 2026!",
        "வணக்கம் world\nnext line\tend",
    ]
}

fn trained() -> ByteBpeTokenizer {
    ByteBpeTokenizer::train(
        sample_corpus(),
        BpeTrainConfig::new(320).with_min_pair_frequency(2),
    )
    .unwrap()
}

#[test]
fn encodes_all_256_byte_values() {
    let tokenizer =
        ByteBpeTokenizer::train(std::iter::empty::<&str>(), BpeTrainConfig::default()).unwrap();
    let bytes: Vec<u8> = (0u16..=255).map(|value| value as u8).collect();
    // Encode arbitrary bytes by splitting into valid UTF-8 chunks. For bytes that
    // cannot form UTF-8 (e.g. lone 0x80..0xFF in isolation), encode via lossy
    // representation is not acceptable; instead verify direct token-byte mapping
    // by decoding each byte token id individually and by encoding valid chunks.
    let mut ids = Vec::new();
    let mut start = 0;
    while start < bytes.len() {
        // find next valid UTF-8 chunk starting at start
        match std::str::from_utf8(&bytes[start..]) {
            Ok(s) => {
                ids.extend(tokenizer.encode(s));
                break;
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if valid > 0 {
                    let s = std::str::from_utf8(&bytes[start..start + valid]).unwrap();
                    ids.extend(tokenizer.encode(s));
                    start += valid;
                    // skip invalid byte(s) - they will be checked via token_bytes below
                    let err_len = e.error_len().unwrap_or(1);
                    // invalid bytes are still representable as token ids in vocab; verify mapping directly
                    for b in &bytes[start..start + err_len] {
                        ids.push(BYTE_TOKEN_BASE + u32::from(*b));
                    }
                    start += err_len;
                } else {
                    let err_len = e.error_len().unwrap_or(1);
                    for b in &bytes[start..start + err_len] {
                        ids.push(BYTE_TOKEN_BASE + u32::from(*b));
                    }
                    start += err_len;
                }
            }
        }
    }

    let mut sorted = ids.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert_eq!(sorted.len(), 256);
    assert_eq!(ids.len(), 256);
    assert_eq!(
        sorted,
        (0u32..256).map(|b| BYTE_TOKEN_BASE + b).collect::<Vec<_>>()
    );

    // Every byte token maps to the expected single byte in the vocabulary.
    for b in 0u16..=256 {
        let b = b as u8;
        assert_eq!(
            tokenizer.token_bytes(BYTE_TOKEN_BASE + u32::from(b)),
            Some([b].as_slice())
        );
    }

    // Round-trip all valid UTF-8 single-codepoint strings covering many byte patterns.
    let text = "A~\u{00A9}\u{0B85}\u{2603}\u{1F600}";
    assert_eq!(tokenizer.decode(&tokenizer.encode(text)).unwrap(), text);
}

#[test]
fn round_trips_tamil_english_and_mixed_text() {
    let tokenizer = trained();
    for text in [
        "தமிழ் வணக்கம்",
        "English sentence with punctuation.",
        "தமிழ் + English 2026: hello!",
    ] {
        let ids = tokenizer.encode(text);
        assert_eq!(tokenizer.decode(&ids).unwrap(), text);
    }
}

#[test]
fn round_trips_spaces_punctuation_newlines_numbers_and_combining_marks() {
    let tokenizer = trained();
    let text = "  line1\nline2\tதமிழ் கோபு\u{0307} 12345 !?.,:;#()[]{}+-*/= \r\n";
    let ids = tokenizer.encode(text);
    assert_eq!(tokenizer.decode(&ids).unwrap(), text);
}

#[test]
fn handles_unknown_unicode_without_unk_for_valid_utf8() {
    let tokenizer = ByteBpeTokenizer::train(["abc தமிழ்"], BpeTrainConfig::new(280)).unwrap();
    let text = "😀 Ω Привет தமிழ்";
    let ids = tokenizer.encode(text);
    assert!(!ids.contains(&UNK_ID));
    assert_eq!(tokenizer.decode(&ids).unwrap(), text);
}

#[test]
fn handles_bos_eos_and_empty_text() {
    let tokenizer = ByteBpeTokenizer::train_with_config(
        ["hello"],
        BpeTrainConfig::default(),
        ByteBpeConfig::new().with_bos(true).with_eos(true),
    )
    .unwrap();
    assert_eq!(tokenizer.encode(""), vec![BOS_ID, EOS_ID]);
    let ids = tokenizer.encode("hi");
    assert_eq!(ids.first().copied(), Some(BOS_ID));
    assert_eq!(ids.last().copied(), Some(EOS_ID));
    assert_eq!(tokenizer.decode(&ids).unwrap(), "hi");
    assert_eq!(tokenizer.decode(&[PAD_ID, BOS_ID, EOS_ID]).unwrap(), "");
}

#[test]
fn rejects_invalid_token_ids() {
    let tokenizer = trained();
    let err = tokenizer
        .decode(&[tokenizer.vocab_size() as u32])
        .unwrap_err();
    match err {
        MjTokenizerError::InvalidTokenId { id, vocab_size } => {
            assert_eq!(id, tokenizer.vocab_size() as u32);
            assert_eq!(vocab_size, tokenizer.vocab_size());
        }
        other => panic!("unexpected {other:?}"),
    }
}

#[test]
fn deterministic_training_and_serialization() {
    let corpus = sample_corpus();
    let config = BpeTrainConfig::new(320).with_min_pair_frequency(2);
    let a = ByteBpeTokenizer::train(corpus.clone(), config).unwrap();
    let b = ByteBpeTokenizer::train(corpus, config).unwrap();
    assert_eq!(a.merges(), b.merges());
    assert_eq!(a.vocab_size(), b.vocab_size());

    let path_a = temp_path("a");
    let path_b = temp_path("b");
    a.save(&path_a).unwrap();
    b.save(&path_b).unwrap();
    let bytes_a = fs::read(&path_a).unwrap();
    let bytes_b = fs::read(&path_b).unwrap();
    assert_eq!(bytes_a, bytes_b);
    let _ = fs::remove_file(path_a);
    let _ = fs::remove_file(path_b);
}

#[test]
fn save_load_round_trip() {
    let tokenizer = trained();
    let path = temp_path("roundtrip");
    tokenizer.save(&path).unwrap();
    let loaded = ByteBpeTokenizer::load(&path).unwrap();
    let text = "தமிழ் and English 123!\n";
    assert_eq!(loaded.encode(text), tokenizer.encode(text));
    assert_eq!(loaded.decode(&loaded.encode(text)).unwrap(), text);
    assert_eq!(loaded.vocab_size(), tokenizer.vocab_size());
    assert_eq!(loaded.merges(), tokenizer.merges());
    let _ = fs::remove_file(path);

    let configured = ByteBpeTokenizer::train_with_config(
        sample_corpus(),
        BpeTrainConfig::new(320),
        ByteBpeConfig::new().with_bos(true).with_eos(true),
    )
    .unwrap();
    let path = temp_path("config-roundtrip");
    configured.save(&path).unwrap();
    let loaded = ByteBpeTokenizer::load(&path).unwrap();
    assert_eq!(loaded.config(), configured.config());
    assert_eq!(loaded.encode("hello"), configured.encode("hello"));
    let _ = fs::remove_file(path);
}

#[test]
fn rejects_invalid_and_corrupted_files() {
    let tokenizer = trained();
    let path = temp_path("corrupt");
    tokenizer.save(&path).unwrap();
    let original = fs::read_to_string(&path).unwrap();

    let bad_version = original.replace("version 1", "version 99");
    fs::write(&path, bad_version).unwrap();
    assert!(ByteBpeTokenizer::load(&path).is_err());

    let bad_special = original.replace("special 0 <pad>", "special 9 <pad>");
    fs::write(&path, bad_special).unwrap();
    assert!(ByteBpeTokenizer::load(&path).is_err());

    let bad_byte = original.replace("byte 4 0", "byte 5 0");
    fs::write(&path, bad_byte).unwrap();
    assert!(ByteBpeTokenizer::load(&path).is_err());

    let corrupted = "minijarvis-bpe-tokenizer 1\nversion 1\nmerge nope\n";
    fs::write(&path, corrupted).unwrap();
    assert!(ByteBpeTokenizer::load(&path).is_err());

    let duplicate_version = original.replace("version 1\n", "version 1\nversion 1\n");
    fs::write(&path, duplicate_version).unwrap();
    assert!(ByteBpeTokenizer::load(&path).is_err());

    let mut duplicate = original.clone();
    if let Some(line) = original.lines().find(|line| line.starts_with("merge ")) {
        duplicate.push_str(line);
        duplicate.push('\n');
    }
    fs::write(&path, duplicate).unwrap();
    assert!(ByteBpeTokenizer::load(&path).is_err());

    let _ = fs::remove_file(path);
}

#[test]
fn deterministic_tie_break_prefers_lower_pair() {
    let tokenizer = ByteBpeTokenizer::train(
        ["ab", "cd"],
        BpeTrainConfig::new(261).with_min_pair_frequency(1),
    )
    .unwrap();
    assert_eq!(tokenizer.merges().len(), 1);
    let rule = tokenizer.merges()[0];
    assert_eq!(rule.left, BYTE_TOKEN_BASE + u32::from(b'a'));
    assert_eq!(rule.right, BYTE_TOKEN_BASE + u32::from(b'b'));
    assert_eq!(rule.merged, BYTE_TOKEN_BASE + BYTE_VOCAB_SIZE as u32);

    let reversed = ByteBpeTokenizer::train(
        ["cd", "ab"],
        BpeTrainConfig::new(261).with_min_pair_frequency(1),
    )
    .unwrap();
    assert_eq!(reversed.merges(), tokenizer.merges());
}

#[test]
fn no_merges_across_document_boundaries() {
    // "ab" appears across boundary if joined, but each document is separate.
    let tokenizer =
        ByteBpeTokenizer::train(["a", "b", "a", "b"], BpeTrainConfig::new(300)).unwrap();
    // No merge for 'a','b' should be learned because no adjacent pair exists inside any document.
    assert!(tokenizer.merges().is_empty());
    let with_pair = ByteBpeTokenizer::train(["ab", "ab"], BpeTrainConfig::new(300)).unwrap();
    assert!(!with_pair.merges().is_empty());
}

#[test]
fn respects_min_pair_frequency_and_vocab_limit() {
    let limited = ByteBpeTokenizer::train(
        ["ab ab ab"],
        BpeTrainConfig::new(300).with_min_pair_frequency(10),
    )
    .unwrap();
    assert_eq!(
        limited.vocab_size(),
        BYTE_TOKEN_BASE as usize + BYTE_VOCAB_SIZE
    );

    let vocab_limited =
        ByteBpeTokenizer::train(["abababababab"], BpeTrainConfig::new(261)).unwrap();
    assert_eq!(vocab_limited.vocab_size(), 261);
    assert_eq!(vocab_limited.merges().len(), 1);

    let err = ByteBpeTokenizer::train(["a"], BpeTrainConfig::new(10)).unwrap_err();
    assert!(matches!(err, MjTokenizerError::InvalidConfig(_)));
}

#[test]
fn special_tokens_are_never_merged() {
    let tokenizer = ByteBpeTokenizer::train(sample_corpus(), BpeTrainConfig::new(320)).unwrap();
    for rule in tokenizer.merges() {
        assert!(rule.left >= BYTE_TOKEN_BASE);
        assert!(rule.right >= BYTE_TOKEN_BASE);
        assert!(rule.merged >= BYTE_TOKEN_BASE);
        assert_ne!(rule.left, PAD_ID);
        assert_ne!(rule.left, UNK_ID);
        assert_ne!(rule.left, BOS_ID);
        assert_ne!(rule.left, EOS_ID);
    }
    // Ensure API rejects manual bad merges.
    let bad = ByteBpeTokenizer::new(
        ByteBpeConfig::default(),
        vec![MergeRule {
            left: PAD_ID,
            right: BYTE_TOKEN_BASE,
            merged: BYTE_TOKEN_BASE + BYTE_VOCAB_SIZE as u32,
        }],
    );
    assert!(bad.is_err());
}
