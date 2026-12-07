use mj_burn::{
    cpu_device, cpu_training_device, evaluate_bits_per_byte, BitsPerByteConfig,
    LanguageModelTokenizer, LanguageModelTrainer, LanguageModelTrainerConfig, MjBurnError,
    Transformer, TransformerConfig,
};
use mj_dataset::{NextTokenBatch, TokenizerKind};
use mj_tokenizer::{BpeTrainConfig, ByteBpeConfig, ByteBpeTokenizer, Tokenizer, TokenizerConfig};
use std::collections::BTreeSet;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

const TAMIL: &str = "தமிழ் மொழி அழகானது.";
const ENGLISH: &str = "The quick brown fox jumps over the lazy dog.";
const MIXED: &str = "நான் Rust code எழுதுகிறேன், it is fast!";
const CORPUS: [&str; 3] = [TAMIL, ENGLISH, MIXED];

fn character_tokenizer() -> Tokenizer {
    Tokenizer::build_from_texts(CORPUS)
}

fn bpe_tokenizer() -> ByteBpeTokenizer {
    ByteBpeTokenizer::train(CORPUS, BpeTrainConfig::new(320).with_min_pair_frequency(1))
        .expect("BPE training should succeed on the built-in test corpus")
}

fn tiny_model(vocab_size: usize, max_seq_len: usize) -> Transformer {
    let device = cpu_device();
    Transformer::new(
        TransformerConfig::new(vocab_size, 32, 2, 2, 64, max_seq_len).with_dropout(0.0),
        &device,
    )
    .expect("tiny transformer construction should succeed")
}

fn unique_directory(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system clock must be after the epoch")
        .as_nanos();
    std::env::temp_dir().join(format!("mj-burn-{label}-{}-{nanos}", std::process::id()))
}

fn both_tokenizers() -> Vec<Box<dyn LanguageModelTokenizer>> {
    vec![Box::new(character_tokenizer()), Box::new(bpe_tokenizer())]
}

fn assert_byte_accounting(tokenizer: &dyn LanguageModelTokenizer) {
    for text in CORPUS {
        let tokens = tokenizer.encode_with_boundaries(text, true, false);
        let special = tokenizer.special_tokens();
        assert_eq!(
            tokens.first().copied(),
            Some(special.bos()),
            "BOS must be prepended when requested"
        );

        let mut total_bytes = 0usize;
        for &id in &tokens[1..] {
            assert!(
                !special.is_special(id),
                "content sequence must not contain special token {id}"
            );
            let byte_len = tokenizer
                .token_byte_len(id)
                .expect("content token ids must be valid")
                .expect("content token ids must report a byte length");
            assert!(
                byte_len > 0,
                "content token {id} must cover at least one byte"
            );
            total_bytes += byte_len;
        }

        assert_eq!(
            total_bytes,
            text.len(),
            "token byte lengths must cover the source UTF-8 bytes exactly"
        );
        assert_eq!(
            tokenizer.decode(&tokens[1..]).expect("decode must succeed"),
            text,
            "content tokens must decode losslessly"
        );
    }
}

#[test]
fn character_tokenizer_reports_character_kind_and_round_trips() {
    let tokenizer = character_tokenizer();
    assert_eq!(tokenizer.kind(), TokenizerKind::Character);

    let unique_chars: BTreeSet<char> = CORPUS.iter().flat_map(|text| text.chars()).collect();
    assert_eq!(tokenizer.vocab_size(), 4 + unique_chars.len());

    for text in CORPUS {
        let ids = tokenizer.encode(text);
        assert_eq!(tokenizer.decode(&ids).expect("decode must succeed"), text);
    }
}

#[test]
fn byte_bpe_tokenizer_reports_bpe_kind_and_round_trips() {
    let tokenizer = bpe_tokenizer();
    assert_eq!(tokenizer.kind(), TokenizerKind::ByteBpe);
    assert_eq!(
        tokenizer.vocab_size(),
        4 + 256 + tokenizer.merges().len(),
        "BPE vocabulary is specials + raw bytes + merges"
    );

    for text in CORPUS {
        let ids = tokenizer.encode(text);
        assert_eq!(tokenizer.decode(&ids).expect("decode must succeed"), text);
    }
}

#[test]
fn unicode_tamil_text_round_trips_with_combining_marks() {
    let text = "தமிழ்";

    let character = character_tokenizer();
    assert!(!character.encode(text).is_empty());
    assert_eq!(
        character
            .decode(&character.encode(text))
            .expect("decode must succeed"),
        text
    );

    let bpe = bpe_tokenizer();
    assert!(!bpe.encode(text).is_empty());
    assert_eq!(
        bpe.decode(&bpe.encode(text)).expect("decode must succeed"),
        text
    );

    // Tamil characters are multi-byte in UTF-8; byte accounting must reflect that.
    let mut bytes = 0usize;
    for id in character.encode(text) {
        bytes += character
            .token_byte_len(id)
            .expect("valid id")
            .expect("content token");
    }
    assert_eq!(bytes, text.len());
    assert!(text.len() > text.chars().count());
}

#[test]
fn english_text_round_trips() {
    let tokenizer = character_tokenizer();
    assert_eq!(
        tokenizer
            .decode(&tokenizer.encode(ENGLISH))
            .expect("decode must succeed"),
        ENGLISH
    );
}

#[test]
fn mixed_tamil_english_text_round_trips() {
    let tokenizer = bpe_tokenizer();
    assert_eq!(
        tokenizer
            .decode(&tokenizer.encode(MIXED))
            .expect("decode must succeed"),
        MIXED
    );
}

#[test]
fn special_tokens_have_no_source_byte_length() {
    for tokenizer in both_tokenizers() {
        let special = tokenizer.special_tokens();
        for id in [special.pad(), special.unk(), special.bos(), special.eos()] {
            assert!(special.is_special(id));
            assert_eq!(
                tokenizer
                    .token_byte_len(id)
                    .expect("special id is in range"),
                None,
                "special token {id} must not report a byte length"
            );
        }
    }
}

#[test]
fn invalid_token_ids_are_rejected() {
    for tokenizer in both_tokenizers() {
        let out_of_range = tokenizer.vocab_size() as u32 + 17;
        assert!(matches!(
            tokenizer.token_byte_len(out_of_range),
            Err(MjBurnError::InvalidTokenId { .. })
        ));
        assert!(tokenizer.decode(&[out_of_range]).is_err());
    }
}

#[test]
fn fingerprints_are_stable_and_distinguish_tokenizers() {
    let character_a = character_tokenizer();
    let character_b = character_tokenizer();
    assert_eq!(character_a.fingerprint(), character_b.fingerprint());

    let bpe_a = bpe_tokenizer();
    let bpe_b = bpe_tokenizer();
    assert_eq!(bpe_a.fingerprint(), bpe_b.fingerprint());

    assert_ne!(character_a.fingerprint(), bpe_a.fingerprint());
    assert_eq!(
        character_a.fingerprint().value(),
        character_a.fingerprint().0
    );
    assert_eq!(format!("{}", character_a.fingerprint()).len(), 16);
}

#[test]
fn fingerprint_changes_with_boundary_configuration() {
    let plain = character_tokenizer();
    let with_bos =
        Tokenizer::build_from_texts_with_config(CORPUS, TokenizerConfig::new().with_bos(true));
    assert_ne!(plain.fingerprint(), with_bos.fingerprint());

    let bpe_plain = bpe_tokenizer();
    let bpe_with_eos = ByteBpeTokenizer::train_with_config(
        CORPUS,
        BpeTrainConfig::new(320).with_min_pair_frequency(1),
        ByteBpeConfig::new().with_eos(true),
    )
    .expect("BPE training should succeed");
    assert_ne!(bpe_plain.fingerprint(), bpe_with_eos.fingerprint());
}

#[test]
fn byte_accounting_is_exact_for_both_tokenizers() {
    assert_byte_accounting(&character_tokenizer());
    assert_byte_accounting(&bpe_tokenizer());
}

#[test]
fn bits_per_byte_denominators_match_the_corpus() {
    let tokenizer = character_tokenizer();
    let model = tiny_model(tokenizer.vocab_size(), 16);
    let report = evaluate_bits_per_byte(&model, &tokenizer, &CORPUS, BitsPerByteConfig::new(16))
        .expect("bits-per-byte evaluation should succeed");

    let expected_bytes: usize = CORPUS.iter().map(|text| text.len()).sum();
    let expected_tokens: usize = CORPUS.iter().map(|text| text.chars().count()).sum();

    assert_eq!(report.documents, CORPUS.len());
    assert_eq!(report.utf8_bytes, expected_bytes);
    assert_eq!(report.content_tokens, expected_tokens);
    assert!(report.windows >= CORPUS.len());
    assert_eq!(report.tokenizer_kind, TokenizerKind::Character);
    assert_eq!(report.tokenizer_vocab_size, tokenizer.vocab_size());
    assert_eq!(report.tokenizer_fingerprint, tokenizer.fingerprint());

    assert!(report.bits_per_byte.is_finite());
    assert!(report.bits_per_byte > 0.0);
    assert!(
        (report.bits_per_token - report.mean_loss / std::f64::consts::LN_2).abs() < 1e-9,
        "bits per token must equal nats per token divided by ln(2)"
    );
    assert!(
        (report.bits_per_byte - report.total_nll_bits / report.utf8_bytes as f64).abs() < 1e-9,
        "bits per byte must equal total NLL bits divided by UTF-8 bytes"
    );
    assert!(
        (report.total_nll_bits - report.bits_per_token * report.content_tokens as f64).abs() < 1e-9
    );
}

#[test]
fn bits_per_byte_supports_the_bpe_tokenizer() {
    let tokenizer = bpe_tokenizer();
    let model = tiny_model(tokenizer.vocab_size(), 16);
    let report = evaluate_bits_per_byte(&model, &tokenizer, &CORPUS, BitsPerByteConfig::new(16))
        .expect("bits-per-byte evaluation should succeed for BPE");

    assert_eq!(report.tokenizer_kind, TokenizerKind::ByteBpe);
    assert_eq!(
        report.utf8_bytes,
        CORPUS.iter().map(|text| text.len()).sum::<usize>()
    );
    assert!(
        report.content_tokens <= report.utf8_bytes,
        "BPE tokens can never exceed UTF-8 bytes for this corpus"
    );
    assert!(report.bits_per_byte.is_finite());
}

#[test]
fn empty_documents_are_skipped_but_all_empty_is_an_error() {
    let tokenizer = character_tokenizer();
    let model = tiny_model(tokenizer.vocab_size(), 16);

    let report = evaluate_bits_per_byte(
        &model,
        &tokenizer,
        &[TAMIL, "", ENGLISH],
        BitsPerByteConfig::new(16),
    )
    .expect("empty documents must be skipped");
    assert_eq!(report.documents, 2);

    assert!(matches!(
        evaluate_bits_per_byte(&model, &tokenizer, &["", ""], BitsPerByteConfig::new(16)),
        Err(MjBurnError::EmptyDataset)
    ));
}

#[test]
fn context_length_configuration_is_validated() {
    let tokenizer = character_tokenizer();
    let model = tiny_model(tokenizer.vocab_size(), 16);

    assert!(matches!(
        BitsPerByteConfig::new(0).validate(&model),
        Err(MjBurnError::InvalidConfig(_))
    ));
    assert!(matches!(
        BitsPerByteConfig::new(17).validate(&model),
        Err(MjBurnError::ContextLengthExceeded {
            requested: 17,
            max: 16
        })
    ));
    assert!(BitsPerByteConfig::new(16).validate(&model).is_ok());
    assert_eq!(BitsPerByteConfig::default(), BitsPerByteConfig::new(128));
}

#[test]
fn vocabulary_mismatch_is_rejected() {
    let tokenizer = character_tokenizer();
    let mismatched = tiny_model(tokenizer.vocab_size() + 1, 16);

    assert!(matches!(
        evaluate_bits_per_byte(
            &mismatched,
            &tokenizer,
            &[TAMIL],
            BitsPerByteConfig::new(16)
        ),
        Err(MjBurnError::InvalidConfig(_))
    ));
}

#[test]
fn checkpoint_round_trip_preserves_step_count() {
    let tokenizer = character_tokenizer();
    let device = cpu_training_device();
    let model = Transformer::new(
        TransformerConfig::new(tokenizer.vocab_size(), 32, 2, 2, 64, 16).with_dropout(0.0),
        &device,
    )
    .expect("model construction should succeed");

    let mut trainer = LanguageModelTrainer::new(model, LanguageModelTrainerConfig::new(1, 0.01))
        .expect("trainer construction should succeed");

    let ids = tokenizer.encode(ENGLISH);
    let sequence = 8usize;
    assert!(ids.len() > sequence);
    let batch = NextTokenBatch {
        input: vec![ids[..sequence].to_vec()],
        target: vec![ids[1..=sequence].to_vec()],
    };

    trainer.fit(&[batch]).expect("training step should succeed");
    assert!(trainer.steps() > 0);

    let directory = unique_directory("part6d-checkpoint");
    let info = trainer
        .save_checkpoint(&directory)
        .expect("checkpoint save should succeed");
    assert_eq!(info.steps, trainer.steps());
    assert!(info.model_bytes > 0);
    assert!(info.optimizer_bytes > 0);
    assert!(info.metadata_bytes > 0);

    let loaded = trainer
        .load_checkpoint(&directory)
        .expect("checkpoint load should succeed");
    assert_eq!(loaded.steps(), info.steps);
    assert_eq!(loaded.config(), LanguageModelTrainerConfig::new(1, 0.01));

    std::fs::remove_dir_all(&directory).expect("temporary checkpoint cleanup should succeed");
}
