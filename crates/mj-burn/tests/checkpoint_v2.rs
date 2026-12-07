use mj_burn::{
    cpu_training_device, load_language_model_checkpoint_model, LanguageModelTokenizer,
    LanguageModelTrainer, LanguageModelTrainerConfig, MjBurnError, TokenizerIdentity, Transformer,
    TransformerConfig, LANGUAGE_MODEL_CHECKPOINT_VERSION, LANGUAGE_MODEL_METADATA_FILE,
};
use mj_dataset::NextTokenBatch;
use mj_tokenizer::{BpeTrainConfig, ByteBpeConfig, ByteBpeTokenizer, Tokenizer, TokenizerConfig};
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

const TEXTS: [&str; 6] = [
    "தமிழ் மொழி அழகானது.",
    "Tamil is a beautiful language.",
    "MiniJarvis learns locally.",
    "வணக்கம் உலகம்.",
    "Hello world.",
    "நான் தமிழ் கற்பேன்.",
];

fn device() -> burn::prelude::Device {
    cpu_training_device()
}

fn transformer_config(vocab_size: usize) -> TransformerConfig {
    TransformerConfig::new(vocab_size, 32, 2, 2, 64, 16).with_dropout(0.0)
}

fn training_config() -> LanguageModelTrainerConfig {
    LanguageModelTrainerConfig::new(2, 0.01)
        .with_grad_clip_norm(1.0)
        .with_batch_size(2)
}

fn character_tokenizer() -> Tokenizer {
    Tokenizer::build_from_texts_with_config(
        TEXTS,
        TokenizerConfig::new().with_bos(true).with_eos(true),
    )
}

fn character_tokenizer_with_characters(count: u32, offset: u32) -> Tokenizer {
    let text = (0..count)
        .map(|index| char::from_u32(0x4E00 + offset + index).expect("valid CJK scalar"))
        .collect::<String>();
    Tokenizer::build_from_texts_with_config(
        [text],
        TokenizerConfig::new().with_bos(true).with_eos(true),
    )
}

fn bpe_tokenizer() -> ByteBpeTokenizer {
    ByteBpeTokenizer::train_with_config(
        TEXTS,
        BpeTrainConfig::new(320),
        ByteBpeConfig::new().with_bos(true).with_eos(true),
    )
    .expect("BPE training must succeed")
}

fn tiny_batch() -> NextTokenBatch {
    NextTokenBatch {
        input: vec![
            vec![4, 5, 6, 7, 8, 9, 10, 11],
            vec![5, 6, 7, 8, 9, 10, 11, 4],
        ],
        target: vec![
            vec![5, 6, 7, 8, 9, 10, 11, 4],
            vec![6, 7, 8, 9, 10, 11, 4, 5],
        ],
    }
}

fn temp_directory(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock must be after the epoch")
        .as_nanos();
    std::env::temp_dir().join(format!("mj-6e-{label}-{}-{nanos}", std::process::id()))
}

fn save_checkpoint(
    label: &str,
    tokenizer: Option<&dyn mj_burn::LanguageModelTokenizer>,
) -> (PathBuf, usize) {
    let directory = temp_directory(label);
    let vocab_size = tokenizer.map_or(12, |tokenizer| tokenizer.vocab_size());
    let device = device();
    device.seed(41);
    let model = Transformer::new(transformer_config(vocab_size), &device).unwrap();
    let trainer = LanguageModelTrainer::new(model, training_config()).unwrap();
    let mut trainer = match tokenizer {
        Some(tokenizer) => trainer.with_tokenizer(tokenizer).unwrap(),
        None => trainer,
    };
    trainer.fit(&[tiny_batch()]).unwrap();
    let steps = trainer.steps();
    trainer.save_checkpoint(&directory).unwrap();
    (directory, steps)
}

fn metadata_text(directory: &Path) -> String {
    std::fs::read_to_string(directory.join(LANGUAGE_MODEL_METADATA_FILE)).unwrap()
}

fn rewrite_metadata(directory: &Path, mutate: impl FnOnce(String) -> String) {
    let path = directory.join(LANGUAGE_MODEL_METADATA_FILE);
    let text = std::fs::read_to_string(&path).unwrap();
    std::fs::write(&path, mutate(text)).unwrap();
}

fn rewrite_as_legacy_v1(directory: &Path) {
    rewrite_metadata(directory, |text| {
        let mut legacy = String::from("minijarvis-lm-checkpoint 1\n");
        for line in text.lines().skip(1) {
            if line.starts_with("tokenizer_") {
                continue;
            }
            legacy.push_str(line);
            legacy.push('\n');
        }
        legacy
    });
}

fn fresh_trainer(vocab_size: usize) -> LanguageModelTrainer {
    let device = device();
    device.seed(97);
    let model = Transformer::new(transformer_config(vocab_size), &device).unwrap();
    LanguageModelTrainer::new(model, LanguageModelTrainerConfig::new(1, 0.5)).unwrap()
}

#[test]
fn checkpoint_v2_round_trips_with_matching_tokenizer() {
    let tokenizer = character_tokenizer();
    let identity = TokenizerIdentity::of(&tokenizer);
    let (directory, steps) = save_checkpoint("v2-round-trip", Some(&tokenizer));

    let metadata = metadata_text(&directory);
    assert!(metadata.starts_with("minijarvis-lm-checkpoint 2\n"));
    assert!(metadata.contains("tokenizer_kind character\n"));
    assert!(metadata.contains(&format!(
        "tokenizer_vocab_size {}\n",
        tokenizer.vocab_size()
    )));
    assert!(metadata.contains(&format!("tokenizer_fingerprint {}\n", identity.fingerprint)));

    let loaded = fresh_trainer(tokenizer.vocab_size())
        .with_tokenizer(&tokenizer)
        .unwrap()
        .load_checkpoint(&directory)
        .unwrap();

    assert_eq!(loaded.steps(), steps);
    assert_eq!(loaded.tokenizer_identity(), Some(identity));
    assert_eq!(LANGUAGE_MODEL_CHECKPOINT_VERSION, 2);

    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn checkpoint_v2_rejects_wrong_tokenizer_kind() {
    // A 256-character vocabulary and an untrained byte-BPE vocabulary both
    // have 260 ids (4 special tokens + 256 content tokens).
    let character = character_tokenizer_with_characters(256, 0);
    assert_eq!(character.vocab_size(), 260);
    let bpe = ByteBpeTokenizer::new(
        ByteBpeConfig::new().with_bos(true).with_eos(true),
        Vec::new(),
    )
    .unwrap();
    assert_eq!(bpe.vocab_size(), 260);

    let (directory, _) = save_checkpoint("v2-kind", Some(&character));

    let error = fresh_trainer(260)
        .load_checkpoint_with_tokenizer(&directory, &bpe)
        .err()
        .expect("expected an error");
    assert!(
        matches!(&error, MjBurnError::TokenizerMismatch(message) if message.contains("kind")),
        "unexpected error: {error}"
    );

    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn checkpoint_v2_rejects_wrong_vocabulary_size() {
    let saved_tokenizer = character_tokenizer();
    let (directory, _) = save_checkpoint("v2-vocab", Some(&saved_tokenizer));

    let smaller_tokenizer = character_tokenizer_with_characters(4, 0x100);
    assert_ne!(smaller_tokenizer.vocab_size(), saved_tokenizer.vocab_size());

    let error = fresh_trainer(saved_tokenizer.vocab_size())
        .load_checkpoint_with_tokenizer(&directory, &smaller_tokenizer)
        .err()
        .expect("expected an error");
    assert!(
        matches!(&error, MjBurnError::TokenizerMismatch(message) if message.contains("vocabulary")),
        "unexpected error: {error}"
    );

    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn checkpoint_v2_rejects_wrong_fingerprint() {
    let saved_tokenizer = character_tokenizer_with_characters(8, 0);
    let other_tokenizer = character_tokenizer_with_characters(8, 0x100);

    assert_eq!(saved_tokenizer.kind(), other_tokenizer.kind());
    assert_eq!(saved_tokenizer.vocab_size(), other_tokenizer.vocab_size());
    assert_ne!(
        TokenizerIdentity::of(&saved_tokenizer).fingerprint,
        TokenizerIdentity::of(&other_tokenizer).fingerprint
    );

    let (directory, _) = save_checkpoint("v2-fingerprint", Some(&saved_tokenizer));

    let error = fresh_trainer(saved_tokenizer.vocab_size())
        .load_checkpoint_with_tokenizer(&directory, &other_tokenizer)
        .err()
        .expect("expected an error");
    assert!(
        matches!(&error, MjBurnError::TokenizerMismatch(message) if message.contains("fingerprint")),
        "unexpected error: {error}"
    );

    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn checkpoint_v2_without_tokenizer_identity_loads_but_is_not_guessed() {
    let (directory, steps) = save_checkpoint("v2-none", None);
    let metadata = metadata_text(&directory);
    assert!(metadata.contains("tokenizer_kind none\n"));
    assert!(!metadata.contains("tokenizer_vocab_size"));

    let loaded = fresh_trainer(12).load_checkpoint(&directory).unwrap();
    assert_eq!(loaded.steps(), steps);
    assert_eq!(loaded.tokenizer_identity(), None);

    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn checkpoint_recording_a_tokenizer_requires_an_explicit_tokenizer_on_load() {
    let tokenizer = character_tokenizer();
    let (directory, _) = save_checkpoint("v2-requires-tokenizer", Some(&tokenizer));

    let error = fresh_trainer(tokenizer.vocab_size())
        .load_checkpoint(&directory)
        .err()
        .expect("expected an error");
    assert!(
        matches!(&error, MjBurnError::Checkpoint { message, .. } if message.contains("with_tokenizer")),
        "unexpected error: {error}"
    );

    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn legacy_v1_metadata_requires_the_legacy_loading_path() {
    let tokenizer = character_tokenizer();
    let identity = TokenizerIdentity::of(&tokenizer);
    let (directory, steps) = save_checkpoint("v1-legacy", Some(&tokenizer));
    rewrite_as_legacy_v1(&directory);

    let metadata = metadata_text(&directory);
    assert!(metadata.starts_with("minijarvis-lm-checkpoint 1\n"));
    assert!(!metadata.contains("tokenizer_"));

    let error = fresh_trainer(tokenizer.vocab_size())
        .with_tokenizer(&tokenizer)
        .unwrap()
        .load_checkpoint(&directory)
        .err()
        .expect("expected an error");
    assert!(
        matches!(&error, MjBurnError::Checkpoint { message, .. } if message.contains("load_legacy_checkpoint")),
        "unexpected error: {error}"
    );

    let error = fresh_trainer(tokenizer.vocab_size())
        .load_checkpoint_with_tokenizer(&directory, &tokenizer)
        .err()
        .expect("expected an error");
    assert!(
        matches!(&error, MjBurnError::Checkpoint { message, .. } if message.contains("load_legacy_checkpoint")),
        "unexpected error: {error}"
    );

    let loaded = fresh_trainer(tokenizer.vocab_size())
        .load_legacy_checkpoint(&directory, &tokenizer)
        .unwrap();
    assert_eq!(loaded.steps(), steps);
    assert_eq!(loaded.tokenizer_identity(), Some(identity));

    // Re-saving migrates the checkpoint to v2 with the explicit identity.
    let migrated = temp_directory("v1-migrated");
    loaded.save_checkpoint(&migrated).unwrap();
    let migrated_metadata = metadata_text(&migrated);
    assert!(migrated_metadata.starts_with("minijarvis-lm-checkpoint 2\n"));
    assert!(
        migrated_metadata.contains(&format!("tokenizer_fingerprint {}\n", identity.fingerprint))
    );

    std::fs::remove_dir_all(directory).unwrap();
    std::fs::remove_dir_all(migrated).unwrap();
}

#[test]
fn legacy_v1_loading_rejects_a_tokenizer_vocabulary_mismatch() {
    let tokenizer = character_tokenizer();
    let (directory, _) = save_checkpoint("v1-vocab-mismatch", Some(&tokenizer));
    rewrite_as_legacy_v1(&directory);

    let smaller_tokenizer = character_tokenizer_with_characters(4, 0x200);
    let error = fresh_trainer(tokenizer.vocab_size())
        .load_legacy_checkpoint(&directory, &smaller_tokenizer)
        .err()
        .expect("expected an error");
    assert!(
        matches!(&error, MjBurnError::InvalidConfig(message) if message.contains("vocabulary")),
        "unexpected error: {error}"
    );

    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn legacy_loader_rejects_v2_checkpoints() {
    let tokenizer = character_tokenizer();
    let (directory, _) = save_checkpoint("legacy-rejects-v2", Some(&tokenizer));

    let error = fresh_trainer(tokenizer.vocab_size())
        .load_legacy_checkpoint(&directory, &tokenizer)
        .err()
        .expect("expected an error");
    assert!(
        matches!(&error, MjBurnError::Checkpoint { message, .. } if message.contains("v2")),
        "unexpected error: {error}"
    );

    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn invalid_metadata_is_rejected() {
    let tokenizer = character_tokenizer();

    let cases: [(&str, fn(String) -> String); 5] = [
        ("bad-version", |text| {
            text.replacen(
                "minijarvis-lm-checkpoint 2",
                "minijarvis-lm-checkpoint 3",
                1,
            )
        }),
        ("missing-steps", |text| {
            text.lines()
                .filter(|line| !line.starts_with("steps "))
                .map(|line| format!("{line}\n"))
                .collect()
        }),
        ("bad-kind", |text| {
            text.replace("tokenizer_kind character", "tokenizer_kind wordpiece")
        }),
        ("bad-fingerprint", |mut text| {
            let start =
                text.find("tokenizer_fingerprint ").unwrap() + "tokenizer_fingerprint ".len();
            let end = start + 16;
            text.replace_range(start..end, "0123456789abcdeg");
            text
        }),
        ("v1-with-tokenizer", |text| {
            text.replacen(
                "minijarvis-lm-checkpoint 2",
                "minijarvis-lm-checkpoint 1",
                1,
            )
        }),
    ];

    for (label, mutate) in cases {
        let (directory, _) = save_checkpoint(label, Some(&tokenizer));
        rewrite_metadata(&directory, mutate);

        let error = fresh_trainer(tokenizer.vocab_size())
            .load_checkpoint_with_tokenizer(&directory, &tokenizer)
            .err()
            .expect("expected an error");
        assert!(
            matches!(error, MjBurnError::Checkpoint { .. }),
            "{label} produced unexpected error: {error}"
        );

        std::fs::remove_dir_all(directory).unwrap();
    }
}

#[test]
fn v2_metadata_preserves_training_and_model_configuration() {
    let tokenizer = character_tokenizer();
    let (directory, steps) = save_checkpoint("v2-fields", Some(&tokenizer));
    let metadata = metadata_text(&directory);
    let config = training_config();

    assert!(metadata.contains(&format!("steps {steps}\n")));
    assert!(metadata.contains(&format!("epochs {}\n", config.epochs)));
    assert!(metadata.contains(&format!("learning_rate {}\n", config.learning_rate)));
    assert!(metadata.contains("grad_clip_norm 1\n"));
    assert!(metadata.contains(&format!("batch_size {}\n", config.batch_size)));
    assert!(metadata.contains(&format!("model_vocab_size {}\n", tokenizer.vocab_size())));
    assert!(metadata.contains("model_d_model 32\n"));
    assert!(metadata.contains("model_n_layers 2\n"));
    assert!(metadata.contains("model_n_heads 2\n"));
    assert!(metadata.contains("model_d_ff 64\n"));
    assert!(metadata.contains("model_max_seq_len 16\n"));
    assert!(metadata.contains("model_dropout 0\n"));

    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn model_only_loader_accepts_v1_and_v2_and_checks_model_configuration() {
    let tokenizer = character_tokenizer();
    let (v2_directory, _) = save_checkpoint("model-loader-v2", Some(&tokenizer));
    let v1_directory = temp_directory("model-loader-v1");
    std::fs::create_dir_all(&v1_directory).unwrap();
    for file in ["model.bpk", "optimizer.bpk"] {
        std::fs::copy(v2_directory.join(file), v1_directory.join(file)).unwrap();
    }
    std::fs::write(v1_directory.join(LANGUAGE_MODEL_METADATA_FILE), {
        let mut legacy = String::new();
        for (index, line) in metadata_text(&v2_directory).lines().enumerate() {
            if index == 0 {
                legacy.push_str("minijarvis-lm-checkpoint 1\n");
            } else if !line.starts_with("tokenizer_") {
                legacy.push_str(line);
                legacy.push('\n');
            }
        }
        legacy
    })
    .unwrap();

    let device = device();
    let v2_model = load_language_model_checkpoint_model(
        Transformer::new(transformer_config(tokenizer.vocab_size()), &device).unwrap(),
        &v2_directory,
    )
    .unwrap();
    let v1_model = load_language_model_checkpoint_model(
        Transformer::new(transformer_config(tokenizer.vocab_size()), &device).unwrap(),
        &v1_directory,
    )
    .unwrap();
    assert_eq!(v2_model.config(), v1_model.config());

    let error = load_language_model_checkpoint_model(
        Transformer::new(transformer_config(tokenizer.vocab_size() + 1), &device).unwrap(),
        &v2_directory,
    )
    .err()
    .expect("expected an error");
    assert!(matches!(error, MjBurnError::InvalidConfig(_)));

    std::fs::remove_dir_all(v2_directory).unwrap();
    std::fs::remove_dir_all(v1_directory).unwrap();
}

#[test]
fn checkpoint_metadata_records_bpe_identity() {
    let tokenizer = bpe_tokenizer();
    let identity = TokenizerIdentity::of(&tokenizer);
    let device = device();
    device.seed(53);
    let model = Transformer::new(transformer_config(tokenizer.vocab_size()), &device).unwrap();
    let mut trainer = LanguageModelTrainer::new(model, training_config())
        .unwrap()
        .with_tokenizer(&tokenizer)
        .unwrap();
    trainer.fit(&[tiny_batch()]).unwrap();

    let directory = temp_directory("v2-bpe");
    trainer.save_checkpoint(&directory).unwrap();
    let metadata = metadata_text(&directory);
    assert!(metadata.contains("tokenizer_kind byte_bpe\n"));
    assert!(metadata.contains(&format!("tokenizer_fingerprint {}\n", identity.fingerprint)));

    let loaded = fresh_trainer(tokenizer.vocab_size())
        .load_checkpoint_with_tokenizer(&directory, &tokenizer)
        .unwrap();
    assert_eq!(loaded.tokenizer_identity(), Some(identity));

    let error = fresh_trainer(tokenizer.vocab_size())
        .load_checkpoint_with_tokenizer(&directory, &character_tokenizer())
        .err()
        .expect("expected an error");
    assert!(matches!(error, MjBurnError::TokenizerMismatch(message) if message.contains("kind")));

    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn checkpoint_loading_preserves_model_and_optimizer_payloads() {
    let tokenizer = character_tokenizer();
    let device = device();
    device.seed(41);
    let model = Transformer::new(transformer_config(tokenizer.vocab_size()), &device).unwrap();
    let mut trainer = LanguageModelTrainer::new(model, training_config())
        .unwrap()
        .with_tokenizer(&tokenizer)
        .unwrap();
    trainer.fit(&[tiny_batch()]).unwrap();
    let expected_loss = trainer.evaluate_loss(&[tiny_batch()]).unwrap();

    let directory = temp_directory("payload-stability");
    trainer.save_checkpoint(&directory).unwrap();
    let model_bytes = std::fs::read(directory.join("model.bpk")).unwrap();
    let optimizer_bytes = std::fs::read(directory.join("optimizer.bpk")).unwrap();
    assert!(!model_bytes.is_empty());
    assert!(!optimizer_bytes.is_empty());

    let loaded = fresh_trainer(tokenizer.vocab_size())
        .load_checkpoint_with_tokenizer(&directory, &tokenizer)
        .unwrap();
    let loaded_loss = loaded.evaluate_loss(&[tiny_batch()]).unwrap();
    assert!((loaded_loss - expected_loss).abs() < 1e-9);
    assert_eq!(loaded.steps(), trainer.steps());

    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn checkpoint_error_messages_name_the_conflict() {
    // Guard the user-facing diagnostics: a mismatched fingerprint must mention
    // both the stored and the supplied fingerprint.
    let saved = character_tokenizer_with_characters(8, 0);
    let other = character_tokenizer_with_characters(8, 0x300);
    let saved_fingerprint = TokenizerIdentity::of(&saved).fingerprint;
    let other_fingerprint = TokenizerIdentity::of(&other).fingerprint;

    let (directory, _) = save_checkpoint("diagnostics", Some(&saved));
    let error = fresh_trainer(saved.vocab_size())
        .load_checkpoint_with_tokenizer(&directory, &other)
        .err()
        .expect("expected an error");
    let message = error.to_string();
    assert!(message.contains(&saved_fingerprint.to_string()));
    assert!(message.contains(&other_fingerprint.to_string()));

    std::fs::remove_dir_all(directory).unwrap();
}
