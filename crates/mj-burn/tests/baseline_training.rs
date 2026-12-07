use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use mj_burn::{
    resume_baseline_training, run_baseline_training, safe_checkpoint_dir, BaselineConfig,
    MjBurnError,
};
use mj_dataset::{
    CorpusPreparationConfig, PreparedCorpus, TextDocument, ThreeWaySplitConfig, TokenizerKind,
};

fn temp_dir(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system time after unix epoch")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "minijarvis-burn-part9-{name}-{}-{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

fn starter_corpus() -> PreparedCorpus {
    let lines = [
        "வணக்கம்! நான் உங்கள் MiniJarvis தனிப்பட்ட உதவியாளர்.",
        "தமிழ் மொழி மிகவும் இனிமையானது மற்றும் தொன்மையானது.",
        "இன்று வானிலை மிகவும் குளிர்ச்சியாக உள்ளது.",
        "நான் தினமும் காலையில் தமிழ் செய்திகள் படிப்பேன்.",
        "கணினி மற்றும் செயற்கை நுண்ணறிவு பற்றிய புத்தகங்கள் படிக்கிறேன்.",
        "எனது அலைபேசியில் இணைய இணைப்பு இல்லாமல் இது இயங்குகிறது.",
        "நேரம் காலை 7 மணி. உங்கள் அட்டவணையைப் பார்க்கலாமா?",
        "தமிழ் எழுத்துக்கள் உயிர், மெய், உயிர்மெய் என வகைப்படுத்தப்படும்.",
        "MiniJarvis is a fully offline personal assistant running locally on CPU.",
        "Small language models can run efficiently within four gigabytes of memory.",
        "Deterministic tokenization ensures reproducible training and evaluation results.",
        "Clean datasets without duplicate documents prevent validation data leakage.",
        "Byte-level BPE encodes any valid UTF-8 text without unknown token loss.",
        "Checkpoints store model weights, optimizer state, metadata, and tokenizer artifacts.",
        "Evaluation measures cross-entropy loss, perplexity, and bits per byte.",
        "Good morning! Your local schedule has three reminders for today.",
        "வணக்கம் MiniJarvis, today's meeting is at 10 AM in the office.",
        "தமிழ் மற்றும் English code-switching is natural in daily conversation.",
        "எனது phone battery low ஆக உள்ளது, please enable power saving mode.",
        "இந்த document-ஐ summary செய்து தமிழ்-ல் explain செய்யவும்.",
        "Local AI assistant உங்கள் data-வை cloud-க்கு அனுப்பாது, fully private.",
        "நாளை morning 6:30-க்கு alarm set செய்யவும், thank you.",
        "Python மற்றும் Rust programming languages-ஐ பற்றி notes எழுதுங்கள்.",
        "MiniJarvis-ன் tokenizer தமிழ் Unicode மற்றும் English words-ஐ support செய்கிறது.",
    ];
    let docs: Vec<TextDocument> = lines
        .iter()
        .enumerate()
        .map(|(i, text)| TextDocument::new(format!("doc-{i}"), "inline", i, *text))
        .collect();
    let cfg = CorpusPreparationConfig {
        split: ThreeWaySplitConfig::new(0.15, 0.15, 42),
        ..CorpusPreparationConfig::default()
    };
    PreparedCorpus::from_documents(docs, Vec::new(), 1, cfg).expect("prepare starter corpus")
}

#[test]
fn safe_checkpoint_dir_prevents_overwrites_and_traversal() {
    let dir = temp_dir("safe-ckpt");
    let first = safe_checkpoint_dir(&dir, "run1", 10).expect("valid dir");
    fs::create_dir_all(&first).expect("create dir");

    let collision = safe_checkpoint_dir(&dir, "run1", 10).expect_err("must refuse overwrite");
    assert!(matches!(collision, MjBurnError::Checkpoint { .. }));

    let traversal = safe_checkpoint_dir(&dir, "../escape", 10).expect_err("must reject ..");
    assert!(matches!(traversal, MjBurnError::InvalidConfig(_)));

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn baseline_training_is_reproducible_and_resumable_on_starter_corpus() {
    let corpus = starter_corpus();
    assert!(corpus.stats().kept_documents >= 20);
    assert!(corpus.stats().tamil_only_documents > 0);
    assert!(corpus.stats().english_only_documents > 0);
    assert!(corpus.stats().code_switched_documents > 0);

    let cfg = BaselineConfig {
        tokenizer_kind: TokenizerKind::ByteBpe,
        vocab_size: 270,
        min_pair_frequency: 2,
        d_model: 16,
        n_layers: 1,
        n_heads: 2,
        d_ff: 32,
        sequence_length: 32,
        stride: 16,
        batch_size: 2,
        learning_rate: 1e-2,
        grad_clip_norm: Some(1.0),
        epochs: 1,
        max_steps: Some(3),
        seed: 123,
        eval_max_new_tokens: 4,
    };

    let dir1 = temp_dir("repro-1");
    let dir2 = temp_dir("repro-2");
    let r1 = run_baseline_training(&corpus, &cfg, &dir1, "base").expect("run 1");
    let r2 = run_baseline_training(&corpus, &cfg, &dir2, "base").expect("run 2");

    assert_eq!(r1.training_report.steps, 3);
    assert!(
        (r1.training_report.final_loss - r2.training_report.final_loss).abs() < 1e-9,
        "training loss must be reproducible with same seed"
    );
    assert_eq!(
        r1.evaluation_report.overall.loss_report,
        r2.evaluation_report.overall.loss_report
    );
    assert!(r1.render_summary().contains("Baseline Training Report"));

    // Resume from r1's checkpoint into a new checkpoint directory
    let resume_cfg = BaselineConfig {
        max_steps: Some(2),
        ..cfg
    };
    let resumed =
        resume_baseline_training(&r1.checkpoint_dir, &corpus, &resume_cfg, &dir1, "resumed")
            .expect("resume");
    assert_eq!(resumed.training_report.steps, 5);
    assert_ne!(resumed.checkpoint_dir, r1.checkpoint_dir);
    assert!(r1.checkpoint_dir.exists(), "original checkpoint preserved");
    assert!(resumed.checkpoint_dir.exists(), "resumed checkpoint saved");

    let _ = fs::remove_dir_all(&dir1);
    let _ = fs::remove_dir_all(&dir2);
}
