use burn::prelude::*;
use mj_burn::{
    build_tokenized_dataset, causal_language_model_loss, cpu_training_device,
    LanguageModelTokenizer, LanguageModelTrainer, LanguageModelTrainerConfig, MjBurnError,
    TokenizerFingerprint, Transformer, TransformerConfig, LANGUAGE_MODEL_METADATA_FILE,
};
use mj_dataset::{DatasetConfig, NextTokenBatch, SplitConfig, TextDocument};
use mj_tokenizer::{
    BpeTrainConfig, ByteBpeConfig, ByteBpeTokenizer, SpecialTokens, Tokenizer, TokenizerConfig,
    BOS_ID, EOS_ID,
};
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

const TEXTS: [&str; 10] = [
    "தமிழ் மொழி அழகானது.",
    "Tamil is a beautiful language.",
    "MiniJarvis learns locally from text.",
    "வணக்கம் உலகம். இது ஒரு சிறிய சோதனை.",
    "The model trains on a CPU.",
    "நான் தமிழ் மற்றும் ஆங்கிலம் கற்பேன்.",
    "Local training keeps the assistant private.",
    "இது ஒரு சோதனை. தமிழ் ஆங்கிலம் கலந்த உரை.",
    "Random weights are fine for a smoke test.",
    "தமிழ் எங்கள் மொழி.",
];

const TAMIL_TEXTS: [&str; 5] = [
    "தமிழ் மொழி அழகானது.",
    "வணக்கம் உலகம்.",
    "நான் தமிழ் கற்பேன்.",
    "இது ஒரு சிறிய சோதனை.",
    "தமிழ் எங்கள் மொழி.",
];

const ENGLISH_TEXTS: [&str; 5] = [
    "Tamil is a beautiful language.",
    "Hello world.",
    "MiniJarvis learns locally.",
    "The model trains on a CPU.",
    "Local text stays private.",
];

fn documents(texts: &[&str]) -> Vec<TextDocument> {
    texts
        .iter()
        .enumerate()
        .map(|(index, text)| TextDocument::new(format!("doc-{index}"), "part-6e", index, *text))
        .collect()
}

fn character_tokenizer(texts: &[&str]) -> Tokenizer {
    Tokenizer::build_from_texts_with_config(
        texts,
        TokenizerConfig::new().with_bos(true).with_eos(true),
    )
}

fn bpe_tokenizer(texts: &[&str]) -> ByteBpeTokenizer {
    ByteBpeTokenizer::train_with_config(
        texts,
        BpeTrainConfig::new(320),
        ByteBpeConfig::new().with_bos(true).with_eos(true),
    )
    .expect("BPE training must succeed")
}

fn dataset_config(validation_fraction: f64) -> DatasetConfig {
    DatasetConfig::new(8)
        .with_stride(4)
        .with_split(SplitConfig::new(validation_fraction, 42))
}

fn training_config() -> LanguageModelTrainerConfig {
    LanguageModelTrainerConfig::new(12, 0.02)
        .with_grad_clip_norm(1.0)
        .with_batch_size(4)
}

fn trainer(vocab_size: usize, seed: u64) -> LanguageModelTrainer {
    let device = cpu_training_device();
    device.seed(seed);
    let model = Transformer::new(
        TransformerConfig::new(vocab_size, 32, 2, 2, 64, 8).with_dropout(0.0),
        &device,
    )
    .unwrap();
    LanguageModelTrainer::new(model, training_config()).unwrap()
}

fn temp_directory(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock must be after the epoch")
        .as_nanos();
    std::env::temp_dir().join(format!("mj-6e-{label}-{}-{nanos}", std::process::id()))
}

#[test]
fn character_tokenizer_training_reduces_loss() {
    let tokenizer = character_tokenizer(&TEXTS);
    let mut trainer = trainer(tokenizer.vocab_size(), 11);

    let report = trainer
        .fit_tokenized(&tokenizer, &documents(&TEXTS), &dataset_config(0.0))
        .unwrap();

    assert!(report.steps > 0);
    assert!(report.train_tokens > 0);
    assert!(report.initial_loss.is_finite());
    assert!(report.final_loss.is_finite());
    assert!(report.final_loss < report.initial_loss);
    assert_eq!(
        trainer.tokenizer_identity(),
        Some(mj_burn::TokenizerIdentity::of(&tokenizer))
    );
}

#[test]
fn bpe_tokenizer_training_reduces_loss() {
    let tokenizer = bpe_tokenizer(&TEXTS);
    let mut trainer = trainer(tokenizer.vocab_size(), 12);

    let report = trainer
        .fit_tokenized(&tokenizer, &documents(&TEXTS), &dataset_config(0.0))
        .unwrap();

    assert!(report.steps > 0);
    assert!(report.train_tokens > 0);
    assert!(report.final_loss < report.initial_loss);
    assert_eq!(
        trainer.tokenizer_identity(),
        Some(mj_burn::TokenizerIdentity::of(&tokenizer))
    );
}

#[test]
fn tamil_only_training_uses_the_character_tokenizer() {
    let tokenizer = character_tokenizer(&TAMIL_TEXTS);
    let mut trainer = trainer(tokenizer.vocab_size(), 13);

    let report = trainer
        .fit_tokenized(&tokenizer, &documents(&TAMIL_TEXTS), &dataset_config(0.0))
        .unwrap();

    assert!(report.train_tokens > 0);
    assert!(report.final_loss.is_finite());
    assert!(report.final_loss < report.initial_loss);
}

#[test]
fn english_only_training_uses_the_character_tokenizer() {
    let tokenizer = character_tokenizer(&ENGLISH_TEXTS);
    let mut trainer = trainer(tokenizer.vocab_size(), 14);

    let report = trainer
        .fit_tokenized(&tokenizer, &documents(&ENGLISH_TEXTS), &dataset_config(0.0))
        .unwrap();

    assert!(report.train_tokens > 0);
    assert!(report.final_loss.is_finite());
    assert!(report.final_loss < report.initial_loss);
}

#[test]
fn mixed_language_training_produces_a_finite_loss() {
    let tokenizer = character_tokenizer(&TEXTS);
    let mut trainer = trainer(tokenizer.vocab_size(), 15);

    let report = trainer
        .fit_tokenized(&tokenizer, &documents(&TEXTS), &dataset_config(0.25))
        .unwrap();

    assert!(report.steps > 0);
    assert!(report.initial_loss.is_finite());
    assert!(report.final_loss.is_finite());
    assert!(
        report.final_validation_loss.is_none() || report.final_validation_loss.unwrap().is_finite()
    );
}

#[test]
fn bos_and_eos_are_preserved_in_tokenized_datasets() {
    let with_boundaries = character_tokenizer(&TEXTS);
    let without_boundaries = Tokenizer::build_from_texts_with_config(
        TEXTS,
        TokenizerConfig::new().with_bos(false).with_eos(false),
    );
    let docs = documents(&TEXTS);

    let bounded = build_tokenized_dataset(
        &with_boundaries,
        &docs,
        &DatasetConfig::new(8)
            .with_stride(1)
            .with_split(SplitConfig::new(0.0, 42)),
    )
    .unwrap();
    assert!(bounded.metadata().add_bos);
    assert!(bounded.metadata().add_eos);
    assert_eq!(bounded.train()[0].input[0], BOS_ID);
    assert!(bounded
        .train()
        .iter()
        .any(|sample| sample.target.last() == Some(&EOS_ID)));

    let unbounded = build_tokenized_dataset(
        &without_boundaries,
        &docs,
        &DatasetConfig::new(8)
            .with_stride(1)
            .with_split(SplitConfig::new(0.0, 42)),
    )
    .unwrap();
    assert!(!unbounded.metadata().add_bos);
    assert!(!unbounded.metadata().add_eos);
    assert!(unbounded
        .train()
        .iter()
        .all(|sample| !sample.input.contains(&BOS_ID) && !sample.target.contains(&EOS_ID)));
}

#[test]
fn tokenizer_vocabulary_mismatch_is_rejected_before_training() {
    let tokenizer = character_tokenizer(&TEXTS);
    let docs = documents(&TEXTS);
    let mut trainer = trainer(character_tokenizer(&ENGLISH_TEXTS).vocab_size(), 16);

    let error = trainer
        .fit_tokenized(&tokenizer, &docs, &dataset_config(0.0))
        .unwrap_err();

    assert!(
        matches!(&error, MjBurnError::InvalidConfig(message) if message.contains("vocabulary")),
        "unexpected error: {error}"
    );
    assert_eq!(trainer.tokenizer_identity(), None);
}

#[test]
fn invalid_token_ids_are_rejected_by_dataset_construction() {
    struct OutOfRangeTokenizer {
        inner: Tokenizer,
    }

    impl LanguageModelTokenizer for OutOfRangeTokenizer {
        fn kind(&self) -> mj_dataset::TokenizerKind {
            self.inner.kind()
        }

        fn vocab_size(&self) -> usize {
            self.inner.vocab_size()
        }

        fn encode(&self, text: &str) -> Vec<u32> {
            let mut ids = self.inner.encode(text);
            if let Some(first) = ids.first_mut() {
                *first = self.inner.vocab_size() as u32 + 9;
            }
            ids
        }

        fn encode_with_boundaries(&self, text: &str, add_bos: bool, add_eos: bool) -> Vec<u32> {
            let mut ids = self.inner.encode_with_boundaries(text, add_bos, add_eos);
            if let Some(first) = ids.first_mut() {
                *first = self.inner.vocab_size() as u32 + 9;
            }
            ids
        }

        fn decode(&self, ids: &[u32]) -> mj_burn::Result<String> {
            LanguageModelTokenizer::decode(&self.inner, ids)
        }

        fn special_tokens(&self) -> SpecialTokens {
            LanguageModelTokenizer::special_tokens(&self.inner)
        }

        fn add_bos(&self) -> bool {
            LanguageModelTokenizer::add_bos(&self.inner)
        }

        fn add_eos(&self) -> bool {
            LanguageModelTokenizer::add_eos(&self.inner)
        }

        fn token_byte_len(&self, id: u32) -> mj_burn::Result<Option<usize>> {
            LanguageModelTokenizer::token_byte_len(&self.inner, id)
        }

        fn fingerprint(&self) -> TokenizerFingerprint {
            LanguageModelTokenizer::fingerprint(&self.inner)
        }
    }

    let inner = character_tokenizer(&TEXTS);
    let broken = OutOfRangeTokenizer { inner };

    let error =
        build_tokenized_dataset(&broken, &documents(&TEXTS), &dataset_config(0.0)).unwrap_err();
    assert!(
        matches!(error, MjBurnError::Dataset(_)),
        "unexpected error: {error}"
    );
}

#[test]
fn training_rejects_out_of_range_batch_ids() {
    let tokenizer = character_tokenizer(&TEXTS);
    let mut trainer = trainer(tokenizer.vocab_size(), 17);
    let vocab_size = tokenizer.vocab_size() as u32;
    let batch = NextTokenBatch {
        input: vec![vec![4, 5, vocab_size + 3, 7]],
        target: vec![vec![5, vocab_size + 3, 7, 8]],
    };

    let error = trainer.fit(&[batch]).unwrap_err();
    assert!(matches!(
        error,
        MjBurnError::InvalidTokenId { vocab_size: reported, .. } if reported == tokenizer.vocab_size()
    ));
}

#[test]
fn evaluation_loss_matches_manual_forward_pass() {
    let tokenizer = character_tokenizer(&TEXTS);
    let docs = documents(&TEXTS);
    let dataset = build_tokenized_dataset(&tokenizer, &docs, &dataset_config(0.0)).unwrap();
    let batches = dataset.train_batches(4).unwrap();

    let device = cpu_training_device();
    device.seed(18);
    let config = TransformerConfig::new(tokenizer.vocab_size(), 32, 2, 2, 64, 8).with_dropout(0.0);
    let model = Transformer::new(config, &device).unwrap();
    let manual_model = model.clone().valid();
    let trainer = LanguageModelTrainer::new(model, training_config()).unwrap();

    let reported = trainer.evaluate_loss(&batches).unwrap();

    let mut weighted = 0.0;
    let mut tokens = 0usize;
    for batch in &batches {
        let batch_size = batch.batch_size();
        let sequence_length = batch.input[0].len();
        let inputs = batch
            .input
            .iter()
            .flatten()
            .map(|&token| token as i64)
            .collect::<Vec<_>>();
        let targets = batch
            .target
            .iter()
            .flatten()
            .map(|&token| token as i64)
            .collect::<Vec<_>>();
        let input = Tensor::<2, Int>::from_data(
            TensorData::new(inputs, [batch_size, sequence_length]),
            &device,
        );
        let target = Tensor::<2, Int>::from_data(
            TensorData::new(targets, [batch_size, sequence_length]),
            &device,
        );
        let logits = manual_model.forward(input).unwrap();
        let loss = causal_language_model_loss(logits, target)
            .unwrap()
            .into_scalar::<f32>() as f64;
        weighted += loss * (batch_size * sequence_length) as f64;
        tokens += batch_size * sequence_length;
    }
    let manual = weighted / tokens as f64;

    assert!(
        (reported - manual).abs() < 1e-5,
        "reported {reported} vs manual {manual}"
    );
}

#[test]
fn empty_document_list_is_rejected() {
    let tokenizer = character_tokenizer(&TEXTS);
    let mut trainer = trainer(tokenizer.vocab_size(), 19);

    let error = trainer
        .fit_tokenized(&tokenizer, &[], &dataset_config(0.0))
        .unwrap_err();

    assert!(matches!(error, MjBurnError::EmptyDataset));
}

#[test]
fn tokenized_training_records_identity_for_checkpoint_saving() {
    let tokenizer = bpe_tokenizer(&TEXTS);
    let identity = mj_burn::TokenizerIdentity::of(&tokenizer);
    let mut trainer = trainer(tokenizer.vocab_size(), 20);
    trainer
        .fit_tokenized(&tokenizer, &documents(&TEXTS), &dataset_config(0.0))
        .unwrap();
    assert_eq!(trainer.tokenizer_identity(), Some(identity));

    let directory = temp_directory("training-identity");
    trainer.save_checkpoint(&directory).unwrap();
    let metadata = std::fs::read_to_string(directory.join(LANGUAGE_MODEL_METADATA_FILE)).unwrap();
    assert!(metadata.contains("tokenizer_kind byte_bpe\n"));
    assert!(metadata.contains(&format!("tokenizer_fingerprint {}\n", identity.fingerprint)));

    let reloaded = trainer.into_model();
    let device = cpu_training_device();
    let fresh = LanguageModelTrainer::new(
        Transformer::new(
            TransformerConfig::new(tokenizer.vocab_size(), 32, 2, 2, 64, 8).with_dropout(0.0),
            &device,
        )
        .unwrap(),
        training_config(),
    )
    .unwrap()
    .load_checkpoint_with_tokenizer(&directory, &tokenizer)
    .unwrap();
    assert_eq!(fresh.tokenizer_identity(), Some(identity));
    assert!(reloaded.config().vocab_size == tokenizer.vocab_size());

    std::fs::remove_dir_all(directory).unwrap();
}
