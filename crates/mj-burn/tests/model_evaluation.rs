use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use mj_burn::{
    analyze_repetition, cpu_training_device, EvaluationPrompt, LanguageModelTrainer,
    LanguageModelTrainerConfig, MjBurnError, ModelEvaluationConfig, ModelEvaluator,
    RepetitionConfig, SamplingStrategy, Transformer, TransformerConfig,
};
use mj_dataset::{DatasetConfig, TextDocument};
use mj_tokenizer::{BpeTrainConfig, ByteBpeConfig, ByteBpeTokenizer, Tokenizer, TokenizerConfig};

fn temp_dir(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system time after unix epoch")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "minijarvis-burn-part8-{name}-{}-{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn snapshot_dir(dir: &std::path::Path) -> BTreeMap<PathBuf, Vec<u8>> {
    fn walk(base: &std::path::Path, cur: &std::path::Path, out: &mut BTreeMap<PathBuf, Vec<u8>>) {
        for entry in fs::read_dir(cur).expect("read dir") {
            let entry = entry.expect("entry");
            let path = entry.path();
            if path.is_dir() {
                walk(base, &path, out);
            } else {
                let rel = path.strip_prefix(base).expect("rel").to_path_buf();
                out.insert(rel, fs::read(&path).expect("read file"));
            }
        }
    }
    let mut map = BTreeMap::new();
    walk(dir, dir, &mut map);
    map
}

#[test]
fn repetition_detection_flags_degenerate_sequences_and_accepts_varied_tokens() {
    let cfg = RepetitionConfig::default();

    // Varied sequence
    let varied = analyze_repetition(&[4, 5, 6, 7, 8, 9, 10, 11], &cfg).expect("varied");
    assert!(!varied.is_degenerate);
    assert!(varied.degeneracy_reasons.is_empty());
    assert_eq!(varied.max_consecutive_repeat, 1);
    assert!((varied.distinct_1 - 1.0).abs() < 1e-12);
    assert!((varied.distinct_2 - 1.0).abs() < 1e-12);

    // Consecutive identical token loop
    let stuck = analyze_repetition(&[4, 4, 4, 4, 4, 4], &cfg).expect("stuck");
    assert!(stuck.is_degenerate);
    assert!(stuck.max_consecutive_repeat >= cfg.max_consecutive_repeat_limit);

    // Cyclic 2-token repetition (a, b, a, b, a, b, a, b) -> low distinct-1/2 and high 3-gram repeat
    let cyclic = analyze_repetition(&[4, 5, 4, 5, 4, 5, 4, 5, 4, 5], &cfg).expect("cyclic");
    assert!(cyclic.is_degenerate);
    assert!(cyclic.repeated_3gram_rate > cfg.max_repeated_3gram_rate);

    // Empty sequence
    let empty = analyze_repetition(&[], &cfg).expect("empty");
    assert!(empty.is_degenerate);
}

#[test]
fn evaluates_tamil_and_english_checkpoint_deterministically_without_mutation() {
    let train_docs = [
        TextDocument::new("tr1", "mem", 0, "வணக்கம் MiniJarvis தமிழ் மற்றும் ஆங்கிலம்"),
        TextDocument::new(
            "tr2",
            "mem",
            1,
            "MiniJarvis learns Tamil and English locally",
        ),
    ];
    let tokenizer = Tokenizer::build_from_texts_with_config(
        train_docs.iter().map(|d| d.text()),
        TokenizerConfig::new().with_bos(true).with_eos(false),
    );
    let device = cpu_training_device();
    device.seed(42);
    let model = Transformer::new(
        TransformerConfig::new(tokenizer.vocab_size(), 16, 1, 2, 32, 24).with_dropout(0.0),
        &device,
    )
    .expect("model");
    let mut trainer = LanguageModelTrainer::new(model, LanguageModelTrainerConfig::new(1, 1e-2))
        .expect("trainer")
        .with_tokenizer(&tokenizer)
        .expect("bind");
    trainer
        .fit_tokenized(&tokenizer, &train_docs, &DatasetConfig::new(4))
        .expect("train");

    let dir = temp_dir("eval-char");
    trainer.save_checkpoint(&dir).expect("save checkpoint");
    let before_snapshot = snapshot_dir(&dir);

    let tamil_heldout = [
        TextDocument::new("ta1", "heldout", 0, "வணக்கம் தமிழ்"),
        TextDocument::new("ta2", "heldout", 1, "தமிழ் ஆங்கிலம்"),
    ];
    let english_heldout = [
        TextDocument::new("en1", "heldout", 0, "MiniJarvis Tamil"),
        TextDocument::new("en2", "heldout", 1, "English locally"),
    ];
    let prompts = [
        EvaluationPrompt::new("tamil", "வணக்கம்"),
        EvaluationPrompt::new("english", "MiniJarvis"),
    ];
    let eval_cfg = ModelEvaluationConfig {
        batch_size: 2,
        sequence_length: 4,
        stride: 2,
        max_new_tokens: 6,
        sampling: SamplingStrategy::TopK {
            k: 4,
            temperature: 0.8,
        },
        seed: 77,
        compute_bpb: true,
        repetition: RepetitionConfig::default(),
    };

    let evaluator = ModelEvaluator::from_checkpoint(&dir).expect("load evaluator");
    let report1 = evaluator
        .evaluate(&tamil_heldout, &english_heldout, &prompts, &eval_cfg)
        .expect("eval 1");
    let report2 = evaluator
        .evaluate(&tamil_heldout, &english_heldout, &prompts, &eval_cfg)
        .expect("eval 2");

    // Checkpoint must be completely unmodified
    let after_snapshot = snapshot_dir(&dir);
    assert_eq!(before_snapshot, after_snapshot);

    // Deterministic metrics and generation outputs for same seed
    assert_eq!(report1.overall.loss_report, report2.overall.loss_report);
    assert_eq!(report1.overall.bpb_report, report2.overall.bpb_report);
    assert!(report1.tamil.is_some());
    assert!(report1.english.is_some());
    assert!(report1.overall.loss_report.mean_loss.is_finite());
    assert!(report1.overall.loss_report.perplexity.is_some());
    assert!(report1
        .overall
        .bpb_report
        .as_ref()
        .expect("bpb present")
        .bits_per_byte
        .is_finite());

    let gen1 = report1.generation.as_ref().expect("gen summary");
    let gen2 = report2.generation.as_ref().expect("gen summary");
    assert_eq!(gen1.prompts_evaluated, 2);
    assert_eq!(
        gen1.prompt_results[0].generated_text,
        gen2.prompt_results[0].generated_text
    );
    assert_eq!(
        gen1.prompt_results[1].generated_text,
        gen2.prompt_results[1].generated_text
    );

    let rendered = report1.render_summary();
    assert!(rendered.contains("MiniJarvis Model Evaluation Report"));
    assert!(rendered.contains("[tamil"));
    assert!(rendered.contains("[english"));
    assert!(rendered.contains("[overall"));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn evaluates_bpe_checkpoint_and_rejects_invalid_configs() {
    let docs = [
        TextDocument::new("d1", "mem", 0, "வணக்கம் MiniJarvis வணக்கம் MiniJarvis"),
        TextDocument::new("d2", "mem", 1, "Tamil English Tamil English"),
    ];
    let bpe = ByteBpeTokenizer::train_with_config(
        docs.iter().map(|d| d.text()),
        BpeTrainConfig::new(268),
        ByteBpeConfig::new().with_bos(true).with_eos(false),
    )
    .expect("train bpe");
    let device = cpu_training_device();
    device.seed(9);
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

    let dir = temp_dir("eval-bpe");
    trainer.save_checkpoint(&dir).expect("save");
    let evaluator = ModelEvaluator::from_checkpoint(&dir).expect("load bpe evaluator");

    let bad_cfg = ModelEvaluationConfig {
        batch_size: 0,
        ..ModelEvaluationConfig::default()
    };
    let err = evaluator
        .evaluate(&docs, &[], &[], &bad_cfg)
        .expect_err("reject batch_size=0");
    assert!(matches!(err, MjBurnError::InvalidConfig(_)));

    let empty_err = evaluator
        .evaluate(&[], &[], &[], &ModelEvaluationConfig::default())
        .expect_err("reject empty docs");
    assert!(matches!(empty_err, MjBurnError::EmptyDataset));

    let ok_report = evaluator
        .evaluate(
            &[docs[0].clone()],
            &[docs[1].clone()],
            &[EvaluationPrompt::new("tamil", "வணக்கம்")],
            &ModelEvaluationConfig {
                batch_size: 1,
                sequence_length: 4,
                stride: 2,
                max_new_tokens: 4,
                ..ModelEvaluationConfig::default()
            },
        )
        .expect("bpe evaluation");
    assert!(ok_report.overall.bpb_report.is_some());

    let _ = fs::remove_dir_all(&dir);
}
