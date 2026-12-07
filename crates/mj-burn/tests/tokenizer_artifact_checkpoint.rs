use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use mj_burn::{
    cpu_training_device, identity_from_artifact, load_checkpoint_tokenizer,
    load_language_model_checkpoint_model, load_language_model_checkpoint_with_tokenizer,
    LanguageModelTrainer, LanguageModelTrainerConfig, MjBurnError, TokenizerIdentity, Transformer,
    TransformerConfig, LANGUAGE_MODEL_METADATA_FILE, LANGUAGE_MODEL_TOKENIZER_ARTIFACT_FILE,
    LANGUAGE_MODEL_TOKENIZER_DIR,
};
use mj_dataset::{DatasetConfig, TextDocument};
use mj_tokenizer::{
    BpeTrainConfig, ByteBpeConfig, ByteBpeTokenizer, LoadedTokenizer, MjTokenizerError, Tokenizer,
    TokenizerArtifact, TokenizerConfig,
};

fn temp_dir(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system time after unix epoch")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "minijarvis-burn-part7a-{name}-{}-{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn small_model(vocab_size: usize) -> Transformer {
    let device = cpu_training_device();
    let config = TransformerConfig::new(vocab_size, 16, 1, 2, 32, 16).with_dropout(0.0);
    Transformer::new(config, &device).expect("init transformer")
}

#[test]
fn character_checkpoint_packages_and_reconstructs_tokenizer() {
    let docs = [
        TextDocument::new("d1", "mem", 0, "வணக்கம் MiniJarvis offline assistant"),
        TextDocument::new("d2", "mem", 1, "தமிழ் English code switching 12345"),
    ];
    let tokenizer = Tokenizer::build_from_texts_with_config(
        docs.iter().map(|d| d.text()),
        TokenizerConfig::new().with_bos(true).with_eos(true),
    );
    let model = small_model(tokenizer.vocab_size());
    let mut trainer = LanguageModelTrainer::new(model, LanguageModelTrainerConfig::new(1, 1e-2))
        .expect("trainer")
        .with_tokenizer(&tokenizer)
        .expect("bind tokenizer");

    let dataset_cfg = DatasetConfig::new(4);
    trainer
        .fit_tokenized(&tokenizer, &docs, &dataset_cfg)
        .expect("train");

    let dir = temp_dir("char-ckpt");
    trainer.save_checkpoint(&dir).expect("save checkpoint");

    let artifact_path = dir
        .join(LANGUAGE_MODEL_TOKENIZER_DIR)
        .join(LANGUAGE_MODEL_TOKENIZER_ARTIFACT_FILE);
    assert!(
        artifact_path.exists(),
        "tokenizer artifact must be packaged"
    );

    // Reconstruct tokenizer standalone and verify exact token IDs
    let standalone = load_checkpoint_tokenizer(&dir).expect("load checkpoint tokenizer");
    assert_eq!(
        TokenizerIdentity::of(&standalone),
        TokenizerIdentity::of(&tokenizer)
    );
    assert_eq!(
        standalone.encode("வணக்கம் MiniJarvis"),
        tokenizer.encode("வணக்கம் MiniJarvis")
    );

    // Reconstruct full trainer + tokenizer
    let fresh_model = small_model(tokenizer.vocab_size());
    let fresh_trainer =
        LanguageModelTrainer::new(fresh_model, LanguageModelTrainerConfig::new(1, 1e-2))
            .expect("fresh trainer");
    let (loaded_trainer, loaded_tok) = fresh_trainer
        .load_checkpoint_with_artifact(&dir)
        .expect("load checkpoint with artifact");
    assert_eq!(
        loaded_trainer.tokenizer_identity(),
        Some(TokenizerIdentity::of(&tokenizer))
    );
    assert_eq!(
        loaded_tok.encode("தமிழ் English"),
        tokenizer.encode("தமிழ் English")
    );

    // Model-only + tokenizer reconstruction
    let (loaded_model, model_tok) =
        load_language_model_checkpoint_with_tokenizer(small_model(tokenizer.vocab_size()), &dir)
            .expect("load model with tokenizer");
    assert_eq!(loaded_model.vocab_size(), tokenizer.vocab_size());
    assert_eq!(model_tok.encode("12345"), tokenizer.encode("12345"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn byte_bpe_checkpoint_packages_and_reconstructs_tokenizer() {
    let docs = [
        TextDocument::new("d1", "mem", 0, "வணக்கம் MiniJarvis வணக்கம் MiniJarvis"),
        TextDocument::new("d2", "mem", 1, "offline தமிழ் English offline தமிழ் English"),
    ];
    let tokenizer = ByteBpeTokenizer::train_with_config(
        docs.iter().map(|d| d.text()),
        BpeTrainConfig::new(268),
        ByteBpeConfig::new().with_bos(true).with_eos(false),
    )
    .expect("train bpe");

    let model = small_model(tokenizer.vocab_size());
    let mut trainer = LanguageModelTrainer::new(model, LanguageModelTrainerConfig::new(1, 1e-2))
        .expect("trainer")
        .with_tokenizer(&tokenizer)
        .expect("bind bpe");

    trainer
        .fit_tokenized(&tokenizer, &docs, &DatasetConfig::new(4))
        .expect("train");

    let dir = temp_dir("bpe-ckpt");
    trainer.save_checkpoint(&dir).expect("save checkpoint");

    let fresh = LanguageModelTrainer::new(
        small_model(tokenizer.vocab_size()),
        LanguageModelTrainerConfig::new(1, 1e-2),
    )
    .expect("fresh");
    let (_, loaded) = fresh
        .load_checkpoint_with_artifact(&dir)
        .expect("load bpe checkpoint with artifact");

    let LoadedTokenizer::ByteBpe(reconstructed) = loaded else {
        panic!("expected byte-BPE tokenizer");
    };
    assert_eq!(reconstructed.merges(), tokenizer.merges());
    assert_eq!(
        reconstructed.encode("வணக்கம் MiniJarvis"),
        tokenizer.encode("வணக்கம் MiniJarvis")
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn rejects_artifact_metadata_mismatch_and_corrupted_artifact() {
    let docs = [TextDocument::new("d1", "mem", 0, "abcdef")];
    let tok1 = Tokenizer::build_from_texts(["abcdef"]);
    let tok2 = Tokenizer::build_from_texts(["ghijkl"]);
    assert_eq!(tok1.vocab_size(), tok2.vocab_size());

    let mut trainer = LanguageModelTrainer::new(
        small_model(tok1.vocab_size()),
        LanguageModelTrainerConfig::new(1, 1e-2),
    )
    .expect("trainer")
    .with_tokenizer(&tok1)
    .expect("bind");
    trainer
        .fit_tokenized(&tok1, &docs, &DatasetConfig::new(2))
        .expect("train");

    let dir = temp_dir("mismatch");
    trainer.save_checkpoint(&dir).expect("save");

    // Replace artifact with tok2's valid artifact (same vocab size, different fingerprint)
    let artifact_path = dir
        .join(LANGUAGE_MODEL_TOKENIZER_DIR)
        .join(LANGUAGE_MODEL_TOKENIZER_ARTIFACT_FILE);
    TokenizerArtifact::from_character(&tok2)
        .save(&artifact_path)
        .expect("overwrite with tok2 artifact");
    assert_eq!(
        identity_from_artifact(&TokenizerArtifact::load(&artifact_path).expect("load")).vocab_size,
        tok1.vocab_size()
    );

    let err = load_checkpoint_tokenizer(&dir).expect_err("must reject mismatched artifact");
    assert!(matches!(err, MjBurnError::TokenizerMismatch(_)));

    let fresh = LanguageModelTrainer::new(
        small_model(tok1.vocab_size()),
        LanguageModelTrainerConfig::new(1, 1e-2),
    )
    .expect("fresh");
    let err = match fresh.load_checkpoint_with_artifact(&dir) {
        Ok(_) => panic!("must reject mismatched artifact on trainer load"),
        Err(err) => err,
    };
    assert!(matches!(err, MjBurnError::TokenizerMismatch(_)));

    // Corrupt artifact bytes
    fs::write(&artifact_path, b"corrupted").expect("corrupt artifact");
    let err = load_checkpoint_tokenizer(&dir).expect_err("must reject corrupted artifact");
    assert!(matches!(
        err,
        MjBurnError::Tokenizer(MjTokenizerError::CorruptedArtifact { .. })
    ));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn missing_artifact_is_rejected_for_artifact_load_but_v2_and_model_only_stay_compatible() {
    let docs = [TextDocument::new("d1", "mem", 0, "abcdef")];
    let tok = Tokenizer::build_from_texts(["abcdef"]);
    let mut trainer = LanguageModelTrainer::new(
        small_model(tok.vocab_size()),
        LanguageModelTrainerConfig::new(1, 1e-2),
    )
    .expect("trainer")
    .with_tokenizer(&tok)
    .expect("bind");
    trainer
        .fit_tokenized(&tok, &docs, &DatasetConfig::new(2))
        .expect("train");

    let dir = temp_dir("missing-artifact");
    trainer.save_checkpoint(&dir).expect("save");

    // Remove tokenizer/ directory to simulate a Part 6E v2 checkpoint without artifact
    fs::remove_dir_all(dir.join(LANGUAGE_MODEL_TOKENIZER_DIR)).expect("remove tokenizer dir");

    let err = load_checkpoint_tokenizer(&dir).expect_err("must reject missing artifact");
    assert!(matches!(err, MjBurnError::Checkpoint { .. }));

    // Existing v2 compatibility: load_checkpoint_with_tokenizer still succeeds
    let fresh = LanguageModelTrainer::new(
        small_model(tok.vocab_size()),
        LanguageModelTrainerConfig::new(1, 1e-2),
    )
    .expect("fresh");
    let loaded = fresh
        .load_checkpoint_with_tokenizer(&dir, &tok)
        .expect("v2 without artifact remains compatible");
    assert_eq!(
        loaded.tokenizer_identity(),
        Some(TokenizerIdentity::of(&tok))
    );

    // Model-only loading remains compatible
    let model_only = load_language_model_checkpoint_model(small_model(tok.vocab_size()), &dir)
        .expect("model-only load remains compatible");
    assert_eq!(model_only.vocab_size(), tok.vocab_size());

    // Sanity check metadata file exists
    assert!(dir.join(LANGUAGE_MODEL_METADATA_FILE).exists());

    let _ = fs::remove_dir_all(&dir);
}
