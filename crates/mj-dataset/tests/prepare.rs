use std::fs;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

use mj_dataset::{
    CorpusLanguageCategory, CorpusPreparationConfig, PreparedCorpus, TextDocument, ThreeWaySplit,
    ThreeWaySplitConfig,
};
use mj_tokenizer::{BpeTrainConfig, ByteBpeTokenizer};

fn temp_dir(name: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("system time after unix epoch")
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "minijarvis-dataset-part9-{name}-{}-{nanos}",
        std::process::id()
    ));
    fs::create_dir_all(&dir).expect("create temp dir");
    dir
}

#[test]
fn cleans_deduplicates_filters_empty_and_splits_deterministically() {
    let docs = vec![
        TextDocument::new("1", "mem", 0, "  வணக்கம்   தமிழ் \r\n "),
        TextDocument::new("2", "mem", 1, "வணக்கம் தமிழ்"), // duplicate after cleaning
        TextDocument::new("3", "mem", 2, "   \t\n "),   // empty/whitespace
        TextDocument::new("4", "mem", 3, "Hello   MiniJarvis!"),
        TextDocument::new("5", "mem", 4, "தமிழ் and English mixed"),
        TextDocument::new("6", "mem", 5, "Another English line for testing"),
        TextDocument::new("7", "mem", 6, "இன்னொரு தமிழ் வாக்கியம்"),
        TextDocument::new("8", "mem", 7, "Code-switching தமிழ் sentence 2"),
    ];

    let cfg = CorpusPreparationConfig {
        split: ThreeWaySplitConfig::new(0.2, 0.2, 42),
        ..CorpusPreparationConfig::default()
    };

    let prep1 = PreparedCorpus::from_documents(docs.clone(), Vec::new(), 1, cfg.clone())
        .expect("prepare 1");
    let prep2 = PreparedCorpus::from_documents(docs, Vec::new(), 1, cfg).expect("prepare 2");

    assert_eq!(prep1, prep2, "corpus preparation must be deterministic");
    let stats = prep1.stats();
    assert_eq!(stats.source_documents, 8);
    assert_eq!(stats.filtered_empty_or_whitespace, 1);
    assert_eq!(stats.removed_duplicates, 1);
    assert_eq!(stats.kept_documents, 6);
    assert_eq!(
        stats.train_documents + stats.validation_documents + stats.test_documents,
        6
    );
    assert!(stats.tamil_only_documents >= 2);
    assert!(stats.english_only_documents >= 2);
    assert!(stats.code_switched_documents >= 2);

    // Token statistics with ByteBpeTokenizer
    let train_texts: Vec<String> = prep1
        .documents_for(ThreeWaySplit::Train)
        .into_iter()
        .map(|d| d.text().to_string())
        .collect();
    let bpe = ByteBpeTokenizer::train(&train_texts, BpeTrainConfig::new(270)).expect("train bpe");
    let tok_stats = prep1.token_statistics(&bpe);
    assert_eq!(
        tok_stats.train_tokens + tok_stats.validation_tokens + tok_stats.test_tokens,
        tok_stats.total_tokens
    );
    assert!(tok_stats.total_tokens > 0);
}

#[test]
fn handles_invalid_utf8_and_classifies_scripts_from_disk() {
    let dir = temp_dir("prep-disk");
    fs::write(
        dir.join("good.jsonl"),
        "{\"text\":\"வணக்கம் உலகம்.\"}\n{\"text\":\"Hello world.\"}\n{\"text\":\"தமிழ் English mix.\"}\n",
    )
    .expect("write good");
    fs::write(dir.join("bad.txt"), [0xff, 0xfe, 0x00]).expect("write bad utf8");

    let prep =
        PreparedCorpus::from_path(&dir, CorpusPreparationConfig::default()).expect("from_path");
    assert_eq!(prep.stats().input_files, 2);
    assert_eq!(prep.stats().invalid_records, 1);
    assert_eq!(prep.stats().kept_documents, 3);
    assert_eq!(
        CorpusLanguageCategory::classify("வணக்கம்"),
        CorpusLanguageCategory::TamilOnly
    );
    assert_eq!(
        CorpusLanguageCategory::classify("Hello"),
        CorpusLanguageCategory::EnglishOnly
    );
    assert_eq!(
        CorpusLanguageCategory::classify("வணக்கம் Hello"),
        CorpusLanguageCategory::CodeSwitched
    );

    let _ = fs::remove_dir_all(&dir);
}
