use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use mj_dataset::{
    length_stats, BenchmarkConfig, CleaningConfig, Corpus, CorpusBenchmark, CorpusConfig,
    CorpusIssueKind, DatasetSplit, LoaderConfig, SplitConfig, TextDocument, TokenizerKind,
};
use mj_tokenizer::{BpeTrainConfig, ByteBpeTokenizer};

struct TestDirectory {
    path: PathBuf,
}

impl TestDirectory {
    fn new(label: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock must be after the Unix epoch")
            .as_nanos();
        let path = std::env::temp_dir().join(format!(
            "mj-corpus-benchmark-{label}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&path).unwrap();
        Self { path }
    }

    fn write(&self, name: &str, contents: impl AsRef<[u8]>) -> PathBuf {
        let path = self.path.join(name);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(&path, contents).unwrap();
        path
    }

    fn path(&self) -> &Path {
        &self.path
    }
}

impl Drop for TestDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.path);
    }
}

fn document(id: &str, text: &str) -> TextDocument {
    TextDocument::new(id, "memory", 1, text)
}

fn corpus_config(validation_fraction: f64, seed: u64) -> CorpusConfig {
    CorpusConfig::new().with_split(SplitConfig::new(validation_fraction, seed))
}

fn benchmark_config() -> BenchmarkConfig {
    BenchmarkConfig::new(8, 4).with_bpe_target_vocab_size(320)
}

fn representative_corpus() -> Corpus {
    let mut documents = Vec::new();
    for index in 0..36 {
        let tamil = match index % 4 {
            0 => "தமிழ் மொழி அழகானது.",
            1 => "வணக்கம் உலகம்!",
            2 => "இன்று நாம் உள்ளூர் கணினியில் பயிற்சி செய்கிறோம்.",
            _ => "தமிழ் எழுத்துகள் பாதுகாக்கப்படுகின்றன.",
        };
        let english = match index % 3 {
            0 => "MiniJarvis runs locally on a small offline CPU.",
            1 => "The corpus stays on the device and never leaves it.",
            _ => "Tamil and English sentences share one document.",
        };
        documents.push(document(
            &format!("doc-{index:03}"),
            &format!("{tamil} {english} Document {index} keeps numbers 2026 and punctuation !?., together."),
        ));
    }
    Corpus::from_documents(documents, corpus_config(0.25, 42)).unwrap()
}

fn assert_close(left: f64, right: f64) {
    assert!((left - right).abs() < 1e-9, "{left} != {right}");
}

#[test]
fn counts_tamil_unicode_statistics() {
    let corpus =
        Corpus::from_documents([document("tamil", "தமிழ் மொழி")], corpus_config(0.0, 42)).unwrap();
    let audit = corpus.audit();

    assert_eq!(audit.documents, 1);
    assert_eq!(audit.tamil_codepoints, 9);
    assert_eq!(audit.latin_codepoints, 0);
    assert_eq!(audit.whitespace_codepoints, 1);
    assert_eq!(audit.documents_with_tamil, 1);
    assert_eq!(audit.documents_with_latin, 0);
    assert_eq!(audit.mixed_tamil_latin_documents, 0);
    assert_eq!(audit.lengths.total, 10);
}

#[test]
fn counts_latin_characters_without_claiming_english() {
    let corpus =
        Corpus::from_documents([document("latin", "Rust 2026!")], corpus_config(0.0, 42)).unwrap();
    let audit = corpus.audit();

    assert_eq!(audit.tamil_codepoints, 0);
    assert_eq!(audit.latin_codepoints, 4);
    assert_eq!(audit.digit_codepoints, 4);
    assert_eq!(audit.punctuation_codepoints, 1);
    assert_eq!(audit.whitespace_codepoints, 1);
    assert_eq!(audit.documents_with_latin, 1);
    assert_eq!(audit.mixed_tamil_latin_documents, 0);
}

#[test]
fn flags_mixed_tamil_and_latin_script_documents() {
    let corpus = Corpus::from_documents(
        [
            document("mixed", "தமிழ் English"),
            document("tamil", "தமிழ்"),
            document("latin", "English"),
        ],
        corpus_config(0.0, 42),
    )
    .unwrap();
    let audit = corpus.audit();

    assert_eq!(audit.tamil_codepoints, 10);
    assert_eq!(audit.latin_codepoints, 14);
    assert_eq!(audit.documents_with_tamil, 2);
    assert_eq!(audit.documents_with_latin, 2);
    assert_eq!(audit.mixed_tamil_latin_documents, 1);
}

#[test]
fn retains_empty_and_whitespace_only_documents() {
    let corpus = Corpus::from_documents(
        [
            document("empty", ""),
            document("space", " \t\n"),
            document("text", "abc"),
        ],
        corpus_config(0.0, 42),
    )
    .unwrap();
    let audit = corpus.audit();

    assert_eq!(audit.documents, 3);
    assert_eq!(audit.empty_documents, 1);
    assert_eq!(audit.whitespace_only_documents, 1);
    assert_eq!(audit.original_empty_documents, 1);
    assert_eq!(audit.original_whitespace_only_documents, 1);
    assert_eq!(audit.lengths.count, 3);
    assert_eq!(audit.lengths.total, 6);
    assert_eq!(audit.lengths.min, 0);
    assert_eq!(audit.lengths.median, 3.0);
    assert_eq!(audit.lengths.max, 3);
    assert_close(audit.lengths.average, 2.0);
}

#[test]
fn groups_exact_duplicate_documents() {
    let corpus = Corpus::from_documents(
        [
            document("a", "same"),
            document("b", "same"),
            document("c", "other"),
            document("d", "same"),
        ],
        corpus_config(0.0, 42),
    )
    .unwrap();
    let audit = corpus.audit();

    assert_eq!(audit.duplicate_groups, 1);
    assert_eq!(audit.duplicate_documents, 2);
    assert_eq!(audit.documents_in_duplicate_groups, 3);
    assert_eq!(corpus.duplicate_groups().len(), 2);
    let duplicate = corpus
        .duplicate_groups()
        .iter()
        .find(|group| group.is_duplicate_group())
        .unwrap();
    assert_eq!(duplicate.members().len(), 3);
    assert!(duplicate
        .members()
        .iter()
        .all(|&member| { corpus.documents()[member].duplicate_group() == duplicate.index() }));
}

#[test]
fn cleaning_can_create_exact_duplicates_without_losing_originals() {
    let original = "  Hello\tதமிழ்\r\nworld  ";
    let corpus = Corpus::from_documents(
        [
            TextDocument::new("raw", "source.txt", 7, original),
            document("clean", "Hello தமிழ் world"),
        ],
        corpus_config(0.0, 42).with_cleaning(CleaningConfig::normalize_whitespace()),
    )
    .unwrap();

    assert_eq!(corpus.original_documents()[0].text(), original);
    let prepared = corpus
        .documents()
        .iter()
        .find(|document| document.id() == "raw")
        .unwrap();
    assert_eq!(prepared.text(), "Hello தமிழ் world");
    assert_eq!(prepared.document().source(), Path::new("source.txt"));
    assert_eq!(prepared.record(), 7);
    assert_eq!(corpus.audit().duplicate_groups, 1);
    assert_eq!(corpus.audit().duplicate_documents, 1);
}

#[test]
fn loads_directory_deterministically() {
    let directory = TestDirectory::new("directory-order");
    directory.write("b.txt", "bravo தமிழ் text");
    directory.write("a.txt", "alpha English text");
    directory.write(
        "nested/c.jsonl",
        "{\"text\":\"charlie mixed தமிழ் English\"}\n",
    );

    let config = corpus_config(0.5, 9);
    let first = Corpus::from_directory(directory.path(), config.clone()).unwrap();
    let second = Corpus::from_directory(directory.path(), config).unwrap();

    let sources = first
        .documents()
        .iter()
        .map(|document| {
            document
                .source()
                .file_name()
                .unwrap()
                .to_string_lossy()
                .to_string()
        })
        .collect::<Vec<_>>();
    assert_eq!(sources, ["a.txt", "b.txt", "c.jsonl"]);
    assert_eq!(first.audit(), second.audit());
    assert_eq!(first.documents(), second.documents());
    assert_eq!(first.duplicate_groups(), second.duplicate_groups());
}

#[test]
fn duplicate_groups_stay_in_the_same_split() {
    let mut documents = Vec::new();
    for index in 0..40 {
        let text = format!("group {index} contains Tamil தமிழ் and English text");
        documents.push(document(&format!("left-{index}"), &text));
        documents.push(document(&format!("right-{index}"), &text));
    }
    let corpus = Corpus::from_documents(documents, corpus_config(0.5, 7)).unwrap();

    assert!(corpus.duplicate_groups().len() >= 40);
    for group in corpus.duplicate_groups() {
        let split = group.split();
        assert!(group
            .members()
            .iter()
            .all(|&member| corpus.documents()[member].split() == split));
    }
    assert_eq!(corpus.audit().duplicate_documents_crossing_final_split, 0);
}

#[test]
fn reports_duplicates_that_a_naive_per_document_split_would_separate() {
    let mut selected = None;
    for seed in 0..10_000 {
        let split = SplitConfig::new(0.5, seed);
        if split.assign("a") != split.assign("b") {
            selected = Some(split);
            break;
        }
    }
    let split = selected.expect("expected a seed that separates a and b");
    assert_ne!(split.assign("a"), split.assign("b"));

    let corpus = Corpus::from_documents(
        [
            document("a", "same duplicate text"),
            document("b", "same duplicate text"),
        ],
        CorpusConfig::new().with_split(split),
    )
    .unwrap();
    let audit = corpus.audit();

    assert_eq!(audit.duplicate_groups, 1);
    assert_eq!(audit.duplicate_groups_spanning_naive_split, 1);
    assert_eq!(audit.duplicate_documents_spanning_naive_split, 2);
    assert_eq!(audit.duplicate_documents_crossing_final_split, 0);
    assert_eq!(corpus.documents()[0].split(), corpus.documents()[1].split());
}

#[test]
fn reports_invalid_utf8_and_keeps_valid_files() {
    let directory = TestDirectory::new("invalid-utf8");
    directory.write("bad.txt", [b'g', b'o', b'o', b'd', b'\n', 0xFF]);
    directory.write("good.txt", "valid தமிழ் text");

    let corpus = Corpus::from_directory(directory.path(), corpus_config(0.0, 42)).unwrap();
    assert_eq!(corpus.documents().len(), 1);
    assert_eq!(corpus.audit().invalid_records, 1);
    assert!(corpus.issues().iter().any(|issue| {
        issue.kind == CorpusIssueKind::InvalidUtf8
            && issue.line == Some(2)
            && issue.path == Path::new("bad.txt")
    }));
}

#[test]
fn reports_malformed_jsonl_and_continues_reading() {
    let directory = TestDirectory::new("bad-jsonl");
    directory.write(
        "corpus.jsonl",
        "{\"text\":\n{\"text\":\"good தமிழ்\"}\n{\"body\":\"missing field\"}\n",
    );

    let corpus = Corpus::from_directory(directory.path(), corpus_config(0.0, 42)).unwrap();
    assert_eq!(corpus.documents().len(), 1);
    assert_eq!(corpus.documents()[0].text(), "good தமிழ்");
    assert_eq!(corpus.audit().invalid_records, 2);
    assert!(corpus
        .issues()
        .iter()
        .any(|issue| { issue.kind == CorpusIssueKind::InvalidJson && issue.line == Some(1) }));
    assert!(corpus
        .issues()
        .iter()
        .any(|issue| { issue.kind == CorpusIssueKind::MissingTextField && issue.line == Some(3) }));
}

#[test]
fn supports_custom_jsonl_text_fields() {
    let directory = TestDirectory::new("custom-jsonl");
    directory.write("corpus.jsonl", "{\"content\":\"custom தமிழ் text\"}\n");
    let config = corpus_config(0.0, 42).with_loader(LoaderConfig::new("content"));

    let corpus = Corpus::from_directory(directory.path(), config).unwrap();
    assert_eq!(corpus.documents().len(), 1);
    assert_eq!(corpus.documents()[0].text(), "custom தமிழ் text");
}

#[test]
fn character_and_bpe_benchmark_metrics_are_consistent() {
    let corpus = representative_corpus();
    let report = CorpusBenchmark::run(&corpus, benchmark_config(), "test-corpus", false).unwrap();

    assert_eq!(report.character.kind, TokenizerKind::Character);
    assert_eq!(report.byte_bpe.kind, TokenizerKind::ByteBpe);
    assert!(report.character.vocab_size > 4);
    assert!(report.byte_bpe.vocab_size > 260);
    assert!(report.byte_bpe.merge_count.unwrap() > 0);
    assert_eq!(
        report.character.tokens,
        report.character.token_lengths.total
    );
    assert_eq!(report.byte_bpe.tokens, report.byte_bpe.token_lengths.total);
    assert_eq!(
        report.character.train_tokens + report.character.validation_tokens,
        report.character.tokens
    );
    assert_eq!(
        report.byte_bpe.train_tokens + report.byte_bpe.validation_tokens,
        report.byte_bpe.tokens
    );
    assert!(report.byte_bpe.tokens < report.character.tokens);
    assert_eq!(report.comparison.character_tokens, report.character.tokens);
    assert_eq!(report.comparison.byte_bpe_tokens, report.byte_bpe.tokens);
    assert_close(
        report.comparison.character_to_bpe_token_ratio,
        report.character.tokens as f64 / report.byte_bpe.tokens as f64,
    );
    assert_eq!(
        report.character.samples,
        report.character.train_samples + report.character.validation_samples
    );
    assert_eq!(
        report.byte_bpe.samples,
        report.byte_bpe.train_samples + report.byte_bpe.validation_samples
    );
    assert!(report.character.samples > 0);
    assert!(report.byte_bpe.samples > 0);
    assert!(report.train_validation_document_ids_disjoint);
    assert!(report.duplicate_groups_kept_together);

    let json = report.to_json_value();
    assert_eq!(json["format"], mj_dataset::BENCHMARK_REPORT_FORMAT);
    assert_eq!(json["version"], mj_dataset::BENCHMARK_REPORT_VERSION);
}

#[test]
fn bpe_tokenizer_is_fitted_only_on_the_training_split() {
    let training_ids = (0..6).map(|index| format!("t-{index}")).collect::<Vec<_>>();
    let mut selected = None;
    for seed in 0..10_000 {
        let split = SplitConfig::new(0.5, seed);
        if split.assign("z-0") == DatasetSplit::Validation
            && training_ids
                .iter()
                .all(|id| split.assign(id) == DatasetSplit::Train)
        {
            selected = Some(seed);
            break;
        }
    }
    let seed = selected.expect("expected a seed with six training docs and z-0 validation");
    let mut documents = training_ids
        .iter()
        .map(|id| document(id, "abcabcabcabc"))
        .collect::<Vec<_>>();
    for index in 0..4 {
        documents.push(document(&format!("z-{index}"), "ZZZZZZZZZZZZ"));
    }
    let corpus = Corpus::from_documents(documents, corpus_config(0.5, seed)).unwrap();

    let validation_texts = corpus.validation_texts().collect::<Vec<_>>();
    assert!(!validation_texts.is_empty());
    assert!(validation_texts.iter().all(|text| text.contains('Z')));
    assert!(corpus.training_texts().all(|text| !text.contains('Z')));

    let train_texts = corpus.training_texts().collect::<Vec<_>>();
    let train_only =
        ByteBpeTokenizer::train(train_texts.iter().copied(), BpeTrainConfig::new(320)).unwrap();
    let all_texts = corpus.documents().iter().map(|document| document.text());
    let all_documents = ByteBpeTokenizer::train(all_texts, BpeTrainConfig::new(320)).unwrap();
    assert!(
        all_documents.merges().len() > train_only.merges().len(),
        "test corpus must distinguish train-only from all-document BPE fitting"
    );

    let report = CorpusBenchmark::run(&corpus, benchmark_config(), "leakage-test", false).unwrap();
    assert_eq!(report.byte_bpe.merge_count, Some(train_only.merges().len()));
    assert_eq!(report.byte_bpe.vocab_size, train_only.vocab_size());
    assert!(report.train_validation_document_ids_disjoint);
}

#[test]
fn validation_documents_are_isolated_in_the_benchmark_split() {
    let corpus = representative_corpus();
    let train_ids = corpus
        .train_documents()
        .map(|document| document.id())
        .collect::<BTreeSet<_>>();
    let validation_ids = corpus
        .validation_documents()
        .map(|document| document.id())
        .collect::<BTreeSet<_>>();

    assert!(!train_ids.is_empty());
    assert!(!validation_ids.is_empty());
    assert!(train_ids.is_disjoint(&validation_ids));
    let report = CorpusBenchmark::run(&corpus, benchmark_config(), "split-test", false).unwrap();
    assert!(report.train_validation_document_ids_disjoint);
    assert_eq!(report.split.train_documents, train_ids.len());
    assert_eq!(report.split.validation_documents, validation_ids.len());
}

#[test]
fn benchmark_reports_are_reproducible_except_for_timings() {
    let corpus = representative_corpus();
    let first = CorpusBenchmark::run(&corpus, benchmark_config(), "repeatable", false).unwrap();
    let second = CorpusBenchmark::run(&corpus, benchmark_config(), "repeatable", false).unwrap();

    assert_eq!(first.corpus, second.corpus);
    assert_eq!(first.split, second.split);
    assert_eq!(first.character.kind, second.character.kind);
    assert_eq!(first.character.vocab_size, second.character.vocab_size);
    assert_eq!(first.character.tokens, second.character.tokens);
    assert_eq!(first.character.samples, second.character.samples);
    assert_eq!(
        first.character.token_lengths,
        second.character.token_lengths
    );
    assert_eq!(first.byte_bpe.vocab_size, second.byte_bpe.vocab_size);
    assert_eq!(first.byte_bpe.merge_count, second.byte_bpe.merge_count);
    assert_eq!(first.byte_bpe.tokens, second.byte_bpe.tokens);
    assert_eq!(first.byte_bpe.samples, second.byte_bpe.samples);
    assert_eq!(first.byte_bpe.token_lengths, second.byte_bpe.token_lengths);
    assert_eq!(first.comparison, second.comparison);
    assert_eq!(
        first.to_json_value()["configuration"],
        second.to_json_value()["configuration"]
    );
}

#[test]
fn computes_average_percentile_and_median_lengths() {
    let stats = length_stats(&[1, 2, 3, 4]);
    assert_eq!(stats.count, 4);
    assert_eq!(stats.total, 10);
    assert_close(stats.average, 2.5);
    assert_eq!(stats.min, 1);
    assert_eq!(stats.median, 2.5);
    assert_eq!(stats.p90, 4);
    assert_eq!(stats.p99, 4);
    assert_eq!(stats.max, 4);

    let values = (1..=100).collect::<Vec<_>>();
    let stats = length_stats(&values);
    assert_close(stats.average, 50.5);
    assert_eq!(stats.median, 50.5);
    assert_eq!(stats.p90, 90);
    assert_eq!(stats.p99, 99);

    let empty = length_stats(&[]);
    assert_eq!(empty.count, 0);
    assert_eq!(empty.total, 0);
    assert_eq!(empty.median, 0.0);
}

#[test]
fn handles_an_empty_corpus() {
    let corpus =
        Corpus::from_documents(Vec::<TextDocument>::new(), corpus_config(0.5, 42)).unwrap();
    assert_eq!(corpus.audit().documents, 0);
    assert_eq!(corpus.audit().lengths.count, 0);
    assert_eq!(corpus.documents().len(), 0);

    let report = CorpusBenchmark::run(&corpus, benchmark_config(), "empty", false).unwrap();
    assert_eq!(report.character.vocab_size, 4);
    assert_eq!(report.byte_bpe.vocab_size, 260);
    assert_eq!(report.byte_bpe.merge_count, Some(0));
    assert_eq!(report.character.tokens, 0);
    assert_eq!(report.byte_bpe.tokens, 0);
    assert_eq!(report.character.samples, 0);
    assert_eq!(report.byte_bpe.samples, 0);
    assert_eq!(report.comparison.character_to_bpe_token_ratio, 0.0);
    assert!(report.train_validation_document_ids_disjoint);
}

#[test]
fn handles_large_documents() {
    let mut text = String::new();
    for index in 0..40 {
        text.push_str(&format!(
            "Segment {index} contains Tamil தமிழ் and English words with number 2026. "
        ));
    }
    let char_count = text.chars().count();
    let corpus =
        Corpus::from_documents([document("large", &text)], corpus_config(0.0, 42)).unwrap();
    assert_eq!(corpus.audit().lengths.max, char_count);

    let report = CorpusBenchmark::run(&corpus, benchmark_config(), "large", false).unwrap();
    assert_eq!(report.character.tokens, char_count);
    assert!(report.byte_bpe.tokens > 0);
    assert!(report.byte_bpe.tokens < report.character.tokens);
    assert_eq!(report.character.token_lengths.max, char_count);
    assert!(report.character.samples > 0);
    assert!(report.byte_bpe.samples > 0);
}

#[test]
fn benchmark_json_does_not_contain_raw_corpus_text() {
    let secret = "PRIVATE_CORPUS_SENTINEL_9f1c தமிழ் English";
    let corpus =
        Corpus::from_documents([document("secret", secret)], corpus_config(0.0, 42)).unwrap();
    let report = CorpusBenchmark::run(&corpus, benchmark_config(), "privacy", false).unwrap();
    let json = report.to_json_string().unwrap();

    assert!(!json.contains("PRIVATE_CORPUS_SENTINEL_9f1c"));
    assert!(!json.contains(secret));
    assert!(json.contains(mj_dataset::BENCHMARK_REPORT_FORMAT));
}
