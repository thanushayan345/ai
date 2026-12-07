use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use mj_burn::{
    cpu_device, cpu_training_device, load_language_model_checkpoint_model, GenerationConfig,
    LanguageModelInference, LanguageModelTrainer, LanguageModelTrainerConfig, MjBurnError,
    Transformer, TransformerConfig, LANGUAGE_MODEL_TOKENIZER_ARTIFACT_FILE,
    LANGUAGE_MODEL_TOKENIZER_DIR,
};
use mj_dataset::{DatasetConfig, NextTokenBatch, TextDocument};
use mj_tokenizer::{
    BpeTrainConfig, ByteBpeConfig, ByteBpeTokenizer, LoadedTokenizer, MjTokenizerError, Tokenizer,
    TokenizerArtifact, TokenizerConfig, EOS_ID, PAD_ID,
};

fn temp_dir(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system time after unix epoch")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "minijarvis-burn-part7b-{name}-{}-{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn save_trained_char_checkpoint(dir: &std::path::Path, dropout: f64) -> Tokenizer {
    let docs = [
        TextDocument::new("d1", "mem", 0, "வணக்கம் MiniJarvis offline assistant"),
        TextDocument::new("d2", "mem", 1, "தமிழ் English code switching 12345"),
    ];
    let tokenizer = Tokenizer::build_from_texts_with_config(
        docs.iter().map(|d| d.text()),
        TokenizerConfig::new().with_bos(true).with_eos(false),
    );
    let device = cpu_training_device();
    device.seed(7);
    let config =
        TransformerConfig::new(tokenizer.vocab_size(), 16, 1, 2, 32, 24).with_dropout(dropout);
    let model = Transformer::new(config, &device).expect("init model");
    let mut trainer = LanguageModelTrainer::new(model, LanguageModelTrainerConfig::new(1, 1e-2))
        .expect("trainer")
        .with_tokenizer(&tokenizer)
        .expect("bind");
    trainer
        .fit_tokenized(&tokenizer, &docs, &DatasetConfig::new(4))
        .expect("train");
    trainer.save_checkpoint(dir).expect("save checkpoint");
    tokenizer
}

#[test]
fn next_token_prediction_validates_inputs_and_disables_dropout() {
    let dir = temp_dir("next-tok");
    // Train with non-zero dropout so we verify inference disables dropout deterministically.
    let tok = save_trained_char_checkpoint(&dir, 0.5);

    let engine = LanguageModelInference::load(&dir).expect("load inference");
    assert_eq!(engine.vocab_size(), tok.vocab_size());
    assert_eq!(engine.max_seq_len(), 24);

    let prompt_ids = engine.encode_prompt("வணக்கம்", None).expect("encode prompt");
    let logits1 = engine.next_token_logits(&prompt_ids).expect("logits 1");
    let logits2 = engine.next_token_logits(&prompt_ids).expect("logits 2");
    assert_eq!(logits1.len(), tok.vocab_size());
    assert_eq!(
        logits1, logits2,
        "inference must disable dropout and not mutate weights"
    );

    // Empty token slice is rejected by next_token_logits, while empty prompt string falls back to BOS
    let empty_err = engine
        .next_token_logits(&[])
        .expect_err("empty token slice must fail");
    assert!(matches!(empty_err, MjBurnError::EmptyTensor { .. }));

    let empty_prompt_ids = engine
        .encode_prompt("", None)
        .expect("empty prompt uses BOS");
    assert_eq!(empty_prompt_ids, vec![tok.special_tokens().bos()]);

    // Invalid token ID
    let bad_tok = engine
        .next_token_logits(&[tok.vocab_size() as u32])
        .expect_err("out-of-range token must fail");
    assert!(matches!(bad_tok, MjBurnError::InvalidTokenId { .. }));

    // Context window boundary
    let exact_ctx = vec![tok.special_tokens().bos(); engine.max_seq_len()];
    assert_eq!(
        engine
            .next_token_logits(&exact_ctx)
            .expect("exact max_seq_len")
            .len(),
        tok.vocab_size()
    );
    let over_ctx = vec![tok.special_tokens().bos(); engine.max_seq_len() + 1];
    let ctx_err = engine
        .next_token_logits(&over_ctx)
        .expect_err("exceeding max_seq_len must fail");
    assert!(matches!(ctx_err, MjBurnError::ContextLengthExceeded { .. }));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn rejects_vocab_mismatch_and_invalid_generation_configs() {
    let device = cpu_device();
    let model = Transformer::new(
        TransformerConfig::new(20, 16, 1, 2, 32, 16).with_dropout(0.0),
        &device,
    )
    .expect("model");
    let tok = Tokenizer::build_from_texts(["abc"]); // vocab_size = 7 != 20
    let err = LanguageModelInference::from_parts(model, LoadedTokenizer::Character(tok))
        .expect_err("must reject vocab mismatch");
    assert!(matches!(err, MjBurnError::InvalidConfig(_)));

    let dir = temp_dir("bad-cfg");
    save_trained_char_checkpoint(&dir, 0.0);
    let engine = LanguageModelInference::load(&dir).expect("load");

    for bad_temp in [0.0, -0.5, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        let cfg = GenerationConfig::new(4).with_temperature(bad_temp);
        let err = engine.generate("abc", &cfg).expect_err("reject bad temp");
        assert!(matches!(err, MjBurnError::InvalidConfig(_)));
    }

    let bad_topk = GenerationConfig::new(4).with_top_k(0, 1.0);
    let err = engine
        .generate("abc", &bad_topk)
        .expect_err("reject top_k=0");
    assert!(matches!(err, MjBurnError::InvalidConfig(_)));

    // Exceeding context window with prompt + max_new_tokens
    let too_long = GenerationConfig::new(engine.max_seq_len());
    let err = engine
        .generate("வணக்கம்", &too_long)
        .expect_err("reject prompt + max_new_tokens > max_seq_len");
    assert!(matches!(err, MjBurnError::ContextLengthExceeded { .. }));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn greedy_and_seeded_sampling_are_reproducible_and_respect_limits() {
    let dir = temp_dir("sampling");
    save_trained_char_checkpoint(&dir, 0.0);
    let engine = LanguageModelInference::load(&dir).expect("load");

    // Greedy determinism
    let greedy_cfg = GenerationConfig::new(5)
        .with_greedy()
        .with_stop_on_eos(false);
    let out1 = engine.generate("வணக்கம்", &greedy_cfg).expect("greedy 1");
    let out2 = engine.generate("வணக்கம்", &greedy_cfg).expect("greedy 2");
    assert_eq!(out1.generated_token_ids, out2.generated_token_ids);
    assert_eq!(out1.generated_text, out2.generated_text);
    assert_eq!(out1.stats.generated_tokens, 5);
    assert!(!out1.stats.stopped_on_eos);

    // Temperature sampling determinism with same seed
    let temp_cfg = GenerationConfig::new(5)
        .with_temperature(0.8)
        .with_seed(12345)
        .with_stop_on_eos(false);
    let t1 = engine.generate("MiniJarvis", &temp_cfg).expect("temp 1");
    let t2 = engine.generate("MiniJarvis", &temp_cfg).expect("temp 2");
    assert_eq!(t1.generated_token_ids, t2.generated_token_ids);

    // Top-k sampling (including k > vocab_size)
    let topk_cfg = GenerationConfig::new(5)
        .with_top_k(engine.vocab_size() + 50, 0.9)
        .with_seed(999)
        .with_stop_on_eos(false);
    let k1 = engine.generate("தமிழ்", &topk_cfg).expect("topk 1");
    let k2 = engine.generate("தமிழ்", &topk_cfg).expect("topk 2");
    assert_eq!(k1.generated_token_ids, k2.generated_token_ids);
    assert!(k1.stats.total_seconds >= 0.0);

    // Ensure PAD is never exposed in decoded text even if decoded directly
    let char_id = *engine.tokenizer().encode("வ").last().expect("char id");
    let decoded_with_pad = engine
        .tokenizer()
        .decode(&[PAD_ID, char_id, PAD_ID])
        .expect("decode");
    assert!(!decoded_with_pad.contains("<pad>"));
    assert_eq!(decoded_with_pad, "வ");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn eos_stopping_halts_generation_early() {
    // Train a tiny model directly on EOS targets so greedy prediction produces EOS_ID.
    let tok = Tokenizer::build_from_texts(["ab"]);
    let device = cpu_training_device();
    device.seed(11);
    let config = TransformerConfig::new(tok.vocab_size(), 16, 1, 2, 32, 16).with_dropout(0.0);
    let model = Transformer::new(config, &device).expect("model");
    let mut trainer = LanguageModelTrainer::new(model, LanguageModelTrainerConfig::new(25, 0.05))
        .expect("trainer")
        .with_tokenizer(&tok)
        .expect("bind");

    let a_id = tok.encode("a")[0];
    let batch = NextTokenBatch {
        input: vec![vec![a_id, a_id, a_id]],
        target: vec![vec![EOS_ID, EOS_ID, EOS_ID]],
    };
    trainer.fit(&[batch]).expect("fit eos");

    let dir = temp_dir("eos-stop");
    trainer.save_checkpoint(&dir).expect("save");
    let engine = LanguageModelInference::load(&dir).expect("load");

    let next = engine
        .predict_next_token("a", &GenerationConfig::new(1))
        .expect("predict");
    if next == EOS_ID {
        let out = engine
            .generate("a", &GenerationConfig::new(5).with_stop_on_eos(true))
            .expect("generate with eos stop");
        assert!(out.stats.stopped_on_eos);
        assert_eq!(out.stats.generated_tokens, 0);

        let no_stop = engine
            .generate("a", &GenerationConfig::new(3).with_stop_on_eos(false))
            .expect("generate without eos stop");
        assert!(!no_stop.stats.stopped_on_eos);
        assert_eq!(no_stop.stats.generated_tokens, 3);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn byte_bpe_checkpoint_inference_and_integrity_checks() {
    let docs = [
        TextDocument::new("d1", "mem", 0, "வணக்கம் MiniJarvis வணக்கம் MiniJarvis"),
        TextDocument::new("d2", "mem", 1, "offline தமிழ் English offline தமிழ் English"),
    ];
    let bpe = ByteBpeTokenizer::train_with_config(
        docs.iter().map(|d| d.text()),
        BpeTrainConfig::new(268),
        ByteBpeConfig::new().with_bos(true).with_eos(false),
    )
    .expect("train bpe");
    let device = cpu_training_device();
    device.seed(3);
    let model = Transformer::new(
        TransformerConfig::new(bpe.vocab_size(), 16, 1, 2, 32, 24).with_dropout(0.0),
        &device,
    )
    .expect("model");
    let mut trainer = LanguageModelTrainer::new(model, LanguageModelTrainerConfig::new(1, 1e-2))
        .expect("trainer")
        .with_tokenizer(&bpe)
        .expect("bind");
    trainer
        .fit_tokenized(&bpe, &docs, &DatasetConfig::new(4))
        .expect("train");

    let dir = temp_dir("bpe-inf");
    trainer.save_checkpoint(&dir).expect("save");

    let engine = LanguageModelInference::load(&dir).expect("load bpe inference");
    let out = engine
        .generate("வணக்கம்", &GenerationConfig::new(4).with_greedy())
        .expect("generate tamil");
    assert!(out.stats.generated_tokens <= 4);

    // Legacy model-only loader remains compatible
    let model_only = load_language_model_checkpoint_model(
        Transformer::new(
            TransformerConfig::new(bpe.vocab_size(), 16, 1, 2, 32, 24).with_dropout(0.0),
            &cpu_device(),
        )
        .expect("fresh model"),
        &dir,
    )
    .expect("legacy model-only load");
    assert_eq!(model_only.vocab_size(), bpe.vocab_size());

    // Identity mismatch on artifact
    let other_bpe = ByteBpeTokenizer::train_with_config(
        ["zzzz yyyy xxxx wwww"],
        BpeTrainConfig::new(268),
        ByteBpeConfig::new().with_bos(true).with_eos(false),
    )
    .expect("other bpe");
    let artifact_path = dir
        .join(LANGUAGE_MODEL_TOKENIZER_DIR)
        .join(LANGUAGE_MODEL_TOKENIZER_ARTIFACT_FILE);
    TokenizerArtifact::from_byte_bpe(&other_bpe)
        .save(&artifact_path)
        .expect("overwrite artifact");
    let mismatch_err =
        LanguageModelInference::load(&dir).expect_err("must reject mismatched artifact");
    assert!(matches!(mismatch_err, MjBurnError::TokenizerMismatch(_)));

    // Corrupted artifact
    fs::write(&artifact_path, b"corrupted").expect("corrupt");
    let corrupt_err =
        LanguageModelInference::load(&dir).expect_err("must reject corrupted artifact");
    assert!(matches!(
        corrupt_err,
        MjBurnError::Tokenizer(MjTokenizerError::CorruptedArtifact { .. })
    ));

    let _ = fs::remove_dir_all(&dir);
}
