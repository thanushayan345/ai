use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use mj_dataset::{
    clean_text, load_documents, load_jsonl, load_txt, CleaningConfig, Dataset, DatasetConfig,
    DatasetSplit, DocumentSplitConfig, LoaderConfig, MjDatasetError, NextTokenSample, SplitConfig,
    TextDocument, TextFormat,
};
use mj_tokenizer::Tokenizer;

struct TestDirectory {
    path: PathBuf,
}

impl TestDirectory {
    fn new(label: &str) -> Self {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock must be after the Unix epoch")
            .as_nanos();
        let path =
            std::env::temp_dir().join(format!("mj-dataset-{label}-{}-{nanos}", std::process::id()));
        fs::create_dir_all(&path).unwrap();
        Self { path }
    }

    fn file(&self, name: &str) -> PathBuf {
        self.path.join(name)
    }

    fn write(&self, name: &str, contents: impl AsRef<[u8]>) -> PathBuf {
        let path = self.file(name);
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

fn tokenizer_for(texts: &[&str]) -> Tokenizer {
    Tokenizer::build_from_texts(texts.iter().copied())
}

fn document(id: &str, text: &str) -> TextDocument {
    TextDocument::new(id, "memory", 1, text)
}

fn train_only_config(sequence_length: usize) -> DatasetConfig {
    DatasetConfig::new(sequence_length).with_split(SplitConfig::new(0.0, 42))
}

#[test]
fn loads_txt_documents() {
    let directory = TestDirectory::new("txt");
    let text = "Hello\nதமிழ்";
    let path = directory.write("corpus.txt", text);

    assert_eq!(TextFormat::from_path(&path).unwrap(), TextFormat::Txt);

    let documents = load_documents(&path).unwrap();
    assert_eq!(documents.len(), 1);
    assert_eq!(documents[0].text(), text);
    assert_eq!(documents[0].source(), path);
    assert_eq!(documents[0].record(), 1);
}

#[test]
fn loads_jsonl_documents_with_default_and_custom_fields() {
    let directory = TestDirectory::new("jsonl");
    let path = directory.write(
        "corpus.jsonl",
        "{\"text\":\"Hello\"}\n\n{\"text\":\"தமிழ்\",\"id\":2}\n",
    );

    assert_eq!(TextFormat::from_path(&path).unwrap(), TextFormat::Jsonl);

    let documents = load_jsonl(&path, &LoaderConfig::default()).unwrap();
    assert_eq!(documents.len(), 2);
    assert_eq!(documents[0].text(), "Hello");
    assert_eq!(documents[1].text(), "தமிழ்");
    assert_eq!(documents[1].record(), 3);

    let custom_path = directory.write("custom.jsonl", "{\"content\":\"Mixed தமிழ்\"}\n");
    let custom = load_jsonl(&custom_path, &LoaderConfig::new("content")).unwrap();
    assert_eq!(custom.len(), 1);
    assert_eq!(custom[0].text(), "Mixed தமிழ்");
}

#[test]
fn reports_invalid_jsonl_records() {
    let directory = TestDirectory::new("jsonl-errors");
    let malformed = directory.write("malformed.jsonl", "{\"text\":\n");
    let missing = directory.write("missing.jsonl", "{\"body\":\"Hello\"}\n");
    let wrong_type = directory.write("wrong-type.jsonl", "{\"text\":42}\n");

    match load_jsonl(&malformed, &LoaderConfig::default()).unwrap_err() {
        MjDatasetError::InvalidJson { line, .. } => assert_eq!(line, 1),
        other => panic!("unexpected error: {other}"),
    }

    match load_jsonl(&missing, &LoaderConfig::default()).unwrap_err() {
        MjDatasetError::MissingTextField { field, line, .. } => {
            assert_eq!(field, "text");
            assert_eq!(line, 1);
        }
        other => panic!("unexpected error: {other}"),
    }

    match load_jsonl(&wrong_type, &LoaderConfig::default()).unwrap_err() {
        MjDatasetError::NonStringTextField { actual, .. } => assert_eq!(actual, "number"),
        other => panic!("unexpected error: {other}"),
    }
}

#[test]
fn preserves_tamil_and_mixed_language_text() {
    let text = "Hello தமிழ் மொழி MiniJarvis 2026";
    let tokenizer = tokenizer_for(&[text]);
    let encoded = tokenizer.encode(text);
    assert_eq!(tokenizer.decode(&encoded).unwrap(), text);
    assert_eq!(clean_text(text, &CleaningConfig::preserve()), text);

    let dataset = Dataset::from_documents(
        [document("mixed", text)],
        &tokenizer,
        &train_only_config(10),
    )
    .unwrap();

    let sample = &dataset.train()[0];
    let input_with_target = sample
        .input
        .iter()
        .chain(std::iter::once(sample.target.last().unwrap()))
        .copied()
        .collect::<Vec<_>>();
    assert_eq!(tokenizer.decode(&input_with_target).unwrap(), "Hello தமிழ்");
}

#[test]
fn configures_cleaning_without_removing_combining_marks() {
    let text = "  Hello\tதமிழ்\r\nworld  \u{0007}";
    let cleaned = CleaningConfig::normalize_whitespace().clean(text);

    assert_eq!(cleaned, "Hello தமிழ் world");
    assert!(cleaned.contains('\u{0BCD}'));
    assert_eq!(
        clean_text(
            "a\r\nb\rc",
            &CleaningConfig::preserve().with_normalize_line_endings(true)
        ),
        "a\nb\nc"
    );
}

#[test]
fn rejects_invalid_utf8() {
    let directory = TestDirectory::new("invalid-utf8");
    let txt = directory.write("bad.txt", [b'g', b'o', b'o', b'd', b'\n', 0xFF]);

    match load_txt(&txt).unwrap_err() {
        MjDatasetError::InvalidUtf8 {
            line, valid_up_to, ..
        } => {
            assert_eq!(line, 2);
            assert_eq!(valid_up_to, 5);
        }
        other => panic!("unexpected error: {other}"),
    }

    let jsonl_bytes = b"{\"text\":\"ok\"}\n{\"text\":\"\xFF\"}\n";
    let jsonl = directory.write("bad.jsonl", jsonl_bytes);
    match load_jsonl(&jsonl, &LoaderConfig::default()).unwrap_err() {
        MjDatasetError::InvalidUtf8 { line, .. } => assert_eq!(line, 2),
        other => panic!("unexpected error: {other}"),
    }
}

#[test]
fn splits_documents_with_minimum_length() {
    let source = document("doc", "first\r\n\r\nsecond தமிழ்\r\n\r\nx");
    let cleaned = CleaningConfig::preserve()
        .with_normalize_line_endings(true)
        .clean(source.text());
    let parts = DocumentSplitConfig::delimiter("\n\n")
        .with_min_chars(2)
        .split(&source, &cleaned);

    assert_eq!(parts.len(), 2);
    assert_eq!(parts[0].id(), "doc#0");
    assert_eq!(parts[0].text(), "first");
    assert_eq!(parts[1].id(), "doc#1");
    assert_eq!(parts[1].text(), "second தமிழ்");
}

#[test]
fn deterministic_document_splitting_is_stable() {
    let documents = (0..32)
        .map(|index| {
            TextDocument::new(
                format!("doc-{index}"),
                "memory",
                index,
                format!("document {index} contains enough text for several chunks"),
            )
        })
        .collect::<Vec<_>>();
    let texts = documents.iter().map(TextDocument::text).collect::<Vec<_>>();
    let tokenizer = tokenizer_for(&texts);
    let config = DatasetConfig::new(4)
        .with_stride(1)
        .with_split(SplitConfig::new(0.5, 1234));

    let first = Dataset::from_documents(documents.clone(), &tokenizer, &config).unwrap();
    let second = Dataset::from_documents(documents, &tokenizer, &config).unwrap();

    assert_eq!(first.train(), second.train());
    assert_eq!(first.validation(), second.validation());
    assert_eq!(first.statistics(), second.statistics());
}

#[test]
fn prevents_document_leakage_between_splits() {
    let documents = (0..64)
        .map(|index| {
            TextDocument::new(
                format!("doc-{index}"),
                "memory",
                index,
                format!("document {index} has enough Tamil தமிழ் and English text for chunks"),
            )
        })
        .collect::<Vec<_>>();
    let texts = documents.iter().map(TextDocument::text).collect::<Vec<_>>();
    let tokenizer = tokenizer_for(&texts);
    let config = DatasetConfig::new(4)
        .with_stride(1)
        .with_split(SplitConfig::new(0.5, 7));
    let dataset = Dataset::from_documents(documents, &tokenizer, &config).unwrap();

    let train_ids = dataset
        .train()
        .iter()
        .map(|sample| sample.document_id.as_str())
        .collect::<BTreeSet<_>>();
    let validation_ids = dataset
        .validation()
        .iter()
        .map(|sample| sample.document_id.as_str())
        .collect::<BTreeSet<_>>();

    assert!(!train_ids.is_empty());
    assert!(!validation_ids.is_empty());
    assert!(train_ids.is_disjoint(&validation_ids));
    assert!(dataset
        .train()
        .iter()
        .all(|sample| sample.split == DatasetSplit::Train));
    assert!(dataset
        .validation()
        .iter()
        .all(|sample| sample.split == DatasetSplit::Validation));
}

#[test]
fn chunks_token_sequences_with_configured_stride() {
    let text = "abcdefgh";
    let tokenizer = tokenizer_for(&[text]);
    let config = train_only_config(4).with_stride(2);
    let dataset = Dataset::from_documents([document("doc", text)], &tokenizer, &config).unwrap();

    assert_eq!(dataset.train().len(), 2);
    assert_eq!(dataset.train()[0].input.len(), 4);
    assert_eq!(dataset.train()[0].target.len(), 4);
    assert_eq!(tokenizer.decode(&dataset.train()[0].input).unwrap(), "abcd");
    assert_eq!(tokenizer.decode(&dataset.train()[1].input).unwrap(), "cdef");
}

#[test]
fn aligns_next_token_inputs_and_targets() {
    let text = "abcde";
    let tokenizer = tokenizer_for(&[text]);
    let dataset =
        Dataset::from_documents([document("doc", text)], &tokenizer, &train_only_config(4))
            .unwrap();

    let sample = &dataset.train()[0];
    assert_eq!(tokenizer.decode(&sample.input).unwrap(), "abcd");
    assert_eq!(tokenizer.decode(&sample.target).unwrap(), "bcde");
    assert_eq!(
        sample.target,
        sample.input[1..]
            .iter()
            .copied()
            .chain(std::iter::once(
                tokenizer.vocabulary().char_id('e').unwrap()
            ))
            .collect::<Vec<_>>()
    );
}

#[test]
fn handles_empty_documents() {
    let tokenizer = tokenizer_for(&["", "abcde"]);
    let dataset = Dataset::from_documents(
        [document("empty", ""), document("text", "abcde")],
        &tokenizer,
        &train_only_config(4),
    )
    .unwrap();

    assert_eq!(dataset.statistics().input_documents, 2);
    assert_eq!(dataset.statistics().documents, 1);
    assert_eq!(dataset.statistics().empty_documents, 1);
    assert_eq!(dataset.train().len(), 1);
}

#[test]
fn reports_dataset_statistics() {
    let texts = ["abcdefgh", "xy"];
    let tokenizer = tokenizer_for(&texts);
    let documents = texts
        .iter()
        .enumerate()
        .map(|(index, text)| document(&format!("doc-{index}"), text));
    let dataset = Dataset::from_documents(documents, &tokenizer, &train_only_config(4)).unwrap();
    let statistics = dataset.statistics();

    assert_eq!(statistics.input_documents, 2);
    assert_eq!(statistics.split_documents, 2);
    assert_eq!(statistics.documents, 2);
    assert_eq!(statistics.empty_documents, 0);
    assert_eq!(statistics.train_documents, 2);
    assert_eq!(statistics.validation_documents, 0);
    assert_eq!(statistics.skipped_short_documents, 1);
    assert_eq!(statistics.token_count, 10);
    assert_eq!(statistics.train_tokens, 10);
    assert_eq!(statistics.train_sequences, 4);
    assert_eq!(statistics.total_sequences(), 4);
    assert_eq!(statistics.total_tokens(), 10);
}

#[test]
fn generates_small_batches() {
    let text = "abcdefghij";
    let tokenizer = tokenizer_for(&[text]);
    let dataset =
        Dataset::from_documents([document("doc", text)], &tokenizer, &train_only_config(4))
            .unwrap();

    assert_eq!(dataset.train().len(), 6);

    let batches = dataset.train_batches(4).unwrap();
    assert_eq!(batches.len(), 2);
    assert_eq!(batches[0].batch_size(), 4);
    assert_eq!(batches[1].batch_size(), 2);
    assert_eq!(batches[0].sequence_length(), Some(4));
    assert_eq!(batches[0].input[0], dataset.train()[0].input);
    assert_eq!(batches[0].target[0], dataset.train()[0].target);
    assert!(dataset.validation_batches(2).unwrap().is_empty());
    assert!(dataset.batches(DatasetSplit::Train, 0).is_err());
}

#[test]
fn builds_dataset_from_local_paths() {
    let directory = TestDirectory::new("paths");
    let txt = directory.write("corpus.txt", "abcdefgh");
    let jsonl = directory.write("corpus.jsonl", "{\"text\":\"ijklmnop\"}\n");
    let tokenizer = tokenizer_for(&["abcdefgh", "ijklmnop"]);
    let paths = vec![txt, jsonl];
    let dataset = Dataset::from_paths(paths, &tokenizer, &train_only_config(4)).unwrap();

    assert_eq!(dataset.statistics().input_documents, 2);
    assert_eq!(dataset.statistics().documents, 2);
    assert!(!dataset.train().is_empty());
    assert_eq!(dataset.statistics().validation_documents, 0);
    assert!(directory.path().exists());
}

#[test]
fn validates_dataset_configuration_and_samples() {
    let tokenizer = tokenizer_for(&["abcd"]);
    let documents = [document("doc", "abcd")];

    assert!(DatasetConfig::new(0)
        .with_split(SplitConfig::new(0.0, 42))
        .validate()
        .is_err());
    assert!(DatasetConfig::new(4)
        .with_stride(0)
        .with_split(SplitConfig::new(0.0, 42))
        .validate()
        .is_err());
    assert!(SplitConfig::new(1.5, 42).validate().is_err());
    assert!(Dataset::from_documents(documents, &tokenizer, &DatasetConfig::new(4)).is_ok());

    assert!(NextTokenSample::new("doc", DatasetSplit::Train, vec![1], vec![]).is_err());
}
