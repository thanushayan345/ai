use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use mj_tokenizer::{
    load_artifact, load_tokenizer_artifact, save_bpe_artifact, save_character_artifact,
    tokenizer_fingerprint_bpe, tokenizer_fingerprint_char, BpeTrainConfig, ByteBpeConfig,
    ByteBpeTokenizer, LoadedTokenizer, MjTokenizerError, Tokenizer, TokenizerArtifact,
    TokenizerConfig, TokenizerKind, TOKENIZER_ARTIFACT_VERSION,
};

fn temp_dir(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system time after unix epoch")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "minijarvis-part7a-{name}-{}-{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn recompute_checksum(body_without_checksum: &str) -> Vec<u8> {
    let mut hasher: u64 = 0xcbf2_9ce4_8422_2325;
    let prime: u64 = 0x0000_0100_0000_01b3;
    for byte in b"minijarvis-tokenizer-artifact-checksum-v1"
        .iter()
        .chain(body_without_checksum.as_bytes().iter())
    {
        hasher ^= u64::from(*byte);
        hasher = hasher.wrapping_mul(prime);
    }
    format!("{body_without_checksum}checksum {hasher:016x}\n").into_bytes()
}

fn strip_checksum(bytes: &[u8]) -> String {
    let text = std::str::from_utf8(bytes).expect("utf8");
    let trimmed = text.strip_suffix('\n').unwrap_or(text);
    let (body, _) = trimmed.rsplit_once('\n').expect("checksum line");
    format!("{body}\n")
}

#[test]
fn character_tokenizer_artifact_round_trip_and_determinism() {
    let corpus = [
        "வணக்கம் MiniJarvis!",
        "தமிழ் மற்றும் English code-switching 0123456789?+.",
    ];
    let config = TokenizerConfig::new().with_bos(true).with_eos(true);
    let original = Tokenizer::build_from_texts_with_config(corpus, config);
    let artifact = TokenizerArtifact::from_character(&original);

    let bytes1 = artifact.to_bytes();
    let bytes2 = TokenizerArtifact::from_character(&original).to_bytes();
    assert_eq!(bytes1, bytes2, "serialized bytes must be deterministic");

    let dir = temp_dir("char-roundtrip");
    let path = dir.join("tokenizer/artifact.txt");
    save_character_artifact(&original, &path).expect("save character artifact");
    assert_eq!(fs::read(&path).expect("read saved"), bytes1);

    let loaded_artifact = load_artifact(&path).expect("load artifact");
    assert_eq!(loaded_artifact.format_version(), TOKENIZER_ARTIFACT_VERSION);
    assert_eq!(loaded_artifact.kind(), TokenizerKind::Character);
    assert_eq!(loaded_artifact.vocab_size(), original.vocab_size());
    assert_eq!(
        loaded_artifact.tokenizer_fingerprint(),
        tokenizer_fingerprint_char(&original)
    );

    let loaded = load_tokenizer_artifact(&path).expect("reconstruct tokenizer");
    let LoadedTokenizer::Character(reconstructed) = loaded else {
        panic!("expected character tokenizer");
    };
    assert_eq!(reconstructed.config(), original.config());
    assert_eq!(reconstructed.special_tokens(), original.special_tokens());
    assert_eq!(reconstructed.vocab_size(), original.vocab_size());
    assert_eq!(
        tokenizer_fingerprint_char(&reconstructed),
        tokenizer_fingerprint_char(&original)
    );

    for sample in ["வணக்கம்", "MiniJarvis 2026", "தமிழ் + English?", ""] {
        assert_eq!(reconstructed.encode(sample), original.encode(sample));
        assert_eq!(
            reconstructed
                .decode(&reconstructed.encode(sample))
                .expect("decode"),
            sample
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn byte_bpe_tokenizer_artifact_round_trip_and_merge_order() {
    let corpus = [
        "வணக்கம் MiniJarvis வணக்கம் MiniJarvis",
        "தமிழ் English தமிழ் English 2026",
        "offline assistant on phone offline assistant",
    ];
    let bpe_config = ByteBpeConfig::new().with_bos(true).with_eos(false);
    let original =
        ByteBpeTokenizer::train_with_config(corpus, BpeTrainConfig::new(280), bpe_config)
            .expect("train bpe");
    let artifact = TokenizerArtifact::from_byte_bpe(&original);

    let bytes1 = artifact.to_bytes();
    let bytes2 = TokenizerArtifact::from_byte_bpe(&original).to_bytes();
    assert_eq!(bytes1, bytes2, "BPE serialized bytes must be deterministic");

    let dir = temp_dir("bpe-roundtrip");
    let path = dir.join("tokenizer/artifact.txt");
    save_bpe_artifact(&original, &path).expect("save bpe artifact");

    let loaded_artifact = load_artifact(&path).expect("load artifact");
    assert_eq!(loaded_artifact.kind(), TokenizerKind::ByteBpe);
    assert_eq!(loaded_artifact.vocab_size(), original.vocab_size());
    assert_eq!(loaded_artifact.bpe_merges(), original.merges());
    assert_eq!(
        loaded_artifact.tokenizer_fingerprint(),
        tokenizer_fingerprint_bpe(&original)
    );

    let loaded = load_tokenizer_artifact(&path).expect("reconstruct bpe");
    let LoadedTokenizer::ByteBpe(reconstructed) = loaded else {
        panic!("expected byte-BPE tokenizer");
    };
    assert_eq!(reconstructed.config(), original.config());
    assert_eq!(reconstructed.special_tokens(), original.special_tokens());
    assert_eq!(reconstructed.merges(), original.merges());
    assert_eq!(
        tokenizer_fingerprint_bpe(&reconstructed),
        tokenizer_fingerprint_bpe(&original)
    );

    for sample in ["வணக்கம் MiniJarvis", "offline தமிழ் 2026", ""] {
        assert_eq!(reconstructed.encode(sample), original.encode(sample));
        assert_eq!(
            reconstructed
                .decode(&reconstructed.encode(sample))
                .expect("decode"),
            sample
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn rejects_unsupported_artifact_version() {
    let tok = Tokenizer::build_from_texts(["abc"]);
    let body = strip_checksum(&TokenizerArtifact::from_character(&tok).to_bytes());
    let mutated = body
        .replace(
            "minijarvis-tokenizer-artifact 1",
            "minijarvis-tokenizer-artifact 99",
        )
        .replace("format_version 1", "format_version 99");
    let bytes = recompute_checksum(&mutated);
    let err = TokenizerArtifact::from_bytes(&bytes).expect_err("must reject future version");
    assert!(matches!(
        err,
        MjTokenizerError::UnsupportedArtifactVersion {
            version: 99,
            expected: 1
        }
    ));
}

#[test]
fn rejects_missing_required_fields() {
    let tok = Tokenizer::build_from_texts(["abc"]);
    let body = strip_checksum(&TokenizerArtifact::from_character(&tok).to_bytes());
    for field in [
        "format_version 1\n",
        "kind character\n",
        "add_bos false\n",
        "add_eos false\n",
    ] {
        let mutated = body.replace(field, "");
        let bytes = recompute_checksum(&mutated);
        let err = TokenizerArtifact::from_bytes(&bytes).expect_err("must reject missing field");
        assert!(matches!(err, MjTokenizerError::InvalidArtifact { .. }));
    }
}

#[test]
fn rejects_inconsistent_vocab_size_and_duplicate_ids_or_tokens() {
    let tok = Tokenizer::build_from_texts(["ab"]);
    let body = strip_checksum(&TokenizerArtifact::from_character(&tok).to_bytes());

    // Inconsistent vocab_size
    let bad_vocab = body.replace("vocab_size 6", "vocab_size 7");
    let err = TokenizerArtifact::from_bytes(&recompute_checksum(&bad_vocab))
        .expect_err("must reject bad vocab_size");
    assert!(matches!(err, MjTokenizerError::InvalidArtifact { .. }));

    // Duplicate token ID
    let dup_id = body.replace("char 5 98", "char 4 98");
    let err = TokenizerArtifact::from_bytes(&recompute_checksum(&dup_id))
        .expect_err("must reject duplicate id");
    assert!(matches!(err, MjTokenizerError::InvalidArtifact { .. }));

    // Duplicate character token
    let dup_char = body.replace("char 5 98", "char 5 97");
    let err = TokenizerArtifact::from_bytes(&recompute_checksum(&dup_char))
        .expect_err("must reject duplicate char");
    assert!(matches!(err, MjTokenizerError::InvalidArtifact { .. }));

    // Invalid special token ID
    let bad_special = body.replace("special 2 <bos>", "special 9 <bos>");
    let err = TokenizerArtifact::from_bytes(&recompute_checksum(&bad_special))
        .expect_err("must reject invalid special id");
    assert!(matches!(err, MjTokenizerError::InvalidArtifact { .. }));
}

#[test]
fn rejects_corrupted_data_and_incorrect_fingerprint() {
    let tok = Tokenizer::build_from_texts(["வணக்கம்"]);
    let mut bytes = TokenizerArtifact::from_character(&tok).to_bytes();

    // Corrupt a byte without updating checksum
    bytes[0] = b'X';
    let err = TokenizerArtifact::from_bytes(&bytes).expect_err("must reject bad checksum");
    assert!(matches!(err, MjTokenizerError::CorruptedArtifact { .. }));

    // Invalid UTF-8
    let err = TokenizerArtifact::from_bytes(&[0xff, 0xfe, 0xfd]).expect_err("must reject utf8");
    assert!(matches!(err, MjTokenizerError::CorruptedArtifact { .. }));

    // Wrong fingerprint even with valid checksum
    let body = strip_checksum(&TokenizerArtifact::from_character(&tok).to_bytes());
    let mut lines: Vec<String> = body.lines().map(ToString::to_string).collect();
    for line in &mut lines {
        if line.starts_with("tokenizer_fingerprint ") {
            *line = "tokenizer_fingerprint 0000000000000000".to_string();
        }
    }
    let mutated = format!("{}\n", lines.join("\n"));
    let err = TokenizerArtifact::from_bytes(&recompute_checksum(&mutated))
        .expect_err("must reject mismatched fingerprint");
    assert!(matches!(err, MjTokenizerError::CorruptedArtifact { .. }));
}

#[test]
fn rejects_invalid_bpe_merges() {
    let tok = ByteBpeTokenizer::train(["abababab"], BpeTrainConfig::new(262)).expect("train");
    let body = strip_checksum(&TokenizerArtifact::from_byte_bpe(&tok).to_bytes());

    // Wrong merge index
    let bad_idx = body.replace("merge 0 ", "merge 1 ");
    let err = TokenizerArtifact::from_bytes(&recompute_checksum(&bad_idx))
        .expect_err("must reject out-of-order merge index");
    assert!(matches!(err, MjTokenizerError::InvalidArtifact { .. }));

    // Wrong merged ID
    let bad_merged = body.replace("260\n", "261\n");
    let err = TokenizerArtifact::from_bytes(&recompute_checksum(&bad_merged))
        .expect_err("must reject wrong merged id");
    assert!(matches!(err, MjTokenizerError::InvalidArtifact { .. }));
}

#[test]
fn atomic_save_replaces_cleanly_and_rejects_parent_traversal() {
    let tok1 = Tokenizer::build_from_texts(["abc"]);
    let tok2 = Tokenizer::build_from_texts(["xyz"]);
    let dir = temp_dir("atomic");
    let path = dir.join("artifact.txt");

    save_character_artifact(&tok1, &path).expect("save 1");
    save_character_artifact(&tok2, &path).expect("overwrite 2");

    let loaded = load_tokenizer_artifact(&path).expect("load 2");
    assert_eq!(loaded.encode("xyz"), tok2.encode("xyz"));

    // Ensure no leftover temp files in directory
    let entries: Vec<_> = fs::read_dir(&dir)
        .expect("read dir")
        .map(|entry| {
            entry
                .expect("entry")
                .file_name()
                .to_string_lossy()
                .into_owned()
        })
        .collect();
    assert_eq!(entries, vec!["artifact.txt".to_string()]);

    let traversal_err =
        save_character_artifact(&tok1, dir.join("../escape.txt")).expect_err("reject ..");
    assert!(matches!(
        traversal_err,
        MjTokenizerError::InvalidArtifact { .. }
    ));

    let _ = fs::remove_dir_all(&dir);
}
