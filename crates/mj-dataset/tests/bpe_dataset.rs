use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use mj_dataset::{
    Dataset, DatasetConfig, DatasetSplit, DatasetTokenizer, DocumentSplitConfig, MjDatasetError,
    SplitConfig, TextDocument, TokenizerKind,
};
use mj_tokenizer::{
    BpeTrainConfig, ByteBpeConfig, ByteBpeTokenizer, SpecialTokens, Tokenizer, TokenizerConfig,
    BOS_ID, EOS_ID,
};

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
            "mj-bpe-dataset-{label}-{}-{nanos}",
            std::process::id()
        ));
        fs::create_dir_all(&path).unwrap();
        Self { path }
    }

    fn write(&self, name: &str, contents: impl AsRef<[u8]>) -> PathBuf {
        let path = self.path.join(name);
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

fn train_only_config(sequence_length: usize) -> DatasetConfig {
    DatasetConfig::new(sequence_length).with_split(SplitConfig::new(0.0, 42))
}

fn bpe_tokenizer(texts: &[&str], target_vocab_size: usize) -> ByteBpeTokenizer {
    ByteBpeTokenizer::train(
        texts.iter().copied(),
        BpeTrainConfig::new(target_vocab_size).with_min_pair_frequency(2),
    )
    .unwrap()
}

fn encoded_documents(
    tokenizer: &ByteBpeTokenizer,
    documents: &[TextDocument],
) -> BTreeMap<String, Vec<u32>> {
    documents
        .iter()
        .map(|document| (document.id().to_string(), tokenizer.encode(document.text())))
        .collect()
}

fn assert_sample_matches_encoding(sample: &mj_dataset::NextTokenSample, encoded: &[u32]) {
    let mut window = sample.input.clone();
    window.push(*sample.target.last().unwrap());
    assert!(
        encoded
            .windows(window.len())
            .any(|candidate| candidate == window),
        "sample for {} is not a contiguous window of its document",
        sample.document_id
    );
}

#[test]
fn bpe_encodes_tamil_documents() {
    let text = "தமிழ் மொழி அழகானது. வணக்கம் உலகம்!";
    let tokenizer = bpe_tokenizer(&[text], 260);
    let dataset = Dataset::from_documents_with_bpe(
        [document("tamil", text)],
        &tokenizer,
        &train_only_config(4),
    )
    .unwrap();

    let encoded = tokenizer.encode(text);
    let sample = &dataset.train()[0];
    assert_eq!(sample.input, encoded[..4]);
    assert_eq!(sample.target, encoded[1..5]);
    assert_eq!(dataset.metadata().tokenizer_kind, TokenizerKind::ByteBpe);
    assert_eq!(dataset.tokenizer_vocab_size(), tokenizer.vocab_size());
    assert!(dataset
        .train()
        .iter()
        .flat_map(|sample| sample.input.iter().chain(&sample.target))
        .all(|&id| (id as usize) < tokenizer.vocab_size()));
}

#[test]
fn bpe_encodes_english_documents() {
    let text = "MiniJarvis runs locally on a small offline CPU device.";
    let tokenizer = bpe_tokenizer(&[text], 260);
    let dataset = Dataset::from_documents_with_bpe(
        [document("english", text)],
        &tokenizer,
        &train_only_config(5),
    )
    .unwrap();

    let encoded = tokenizer.encode(text);
    assert!(!dataset.train().is_empty());
    let sample = &dataset.train()[0];
    assert_eq!(sample.input, encoded[..5]);
    assert_eq!(sample.target, encoded[1..6]);
}

#[test]
fn bpe_encodes_mixed_tamil_english_documents() {
    let text = "தமிழ் and English mix in one sentence with MiniJarvis.";
    let tokenizer = bpe_tokenizer(&[text], 260);
    let dataset = Dataset::from_documents_with_bpe(
        [document("mixed", text)],
        &tokenizer,
        &train_only_config(4),
    )
    .unwrap();

    let encoded = tokenizer.encode(text);
    assert!(!dataset.train().is_empty());
    for (index, sample) in dataset.train().iter().enumerate() {
        assert_eq!(sample.input, encoded[index..index + 4]);
        assert_eq!(sample.target, encoded[index + 1..index + 5]);
        assert_eq!(sample.split, DatasetSplit::Train);
    }
}

#[test]
fn bpe_handles_empty_and_short_documents() {
    let tokenizer = bpe_tokenizer(&["abcd", "abcdef"], 260);
    let dataset = Dataset::from_documents_with_bpe(
        [
            document("empty", ""),
            document("short", "abc"),
            document("usable", "abcdef"),
        ],
        &tokenizer,
        &train_only_config(8),
    )
    .unwrap();

    let statistics = dataset.statistics();
    assert_eq!(statistics.input_documents, 3);
    assert_eq!(statistics.documents, 2);
    assert_eq!(statistics.empty_documents, 1);
    assert_eq!(statistics.skipped_short_documents, 2);
    assert_eq!(statistics.total_sequences(), 0);
    assert!(dataset.is_empty());

    let metadata = dataset.metadata();
    assert_eq!(metadata.documents, 2);
    assert_eq!(metadata.samples, 0);
    assert_eq!(metadata.tokens, 9);
}

#[test]
fn bpe_aligns_next_token_inputs_and_targets() {
    let text = "abcdefghij";
    let tokenizer = bpe_tokenizer(&[text], 260);
    let dataset = Dataset::from_documents_with_bpe(
        [document("doc", text)],
        &tokenizer,
        &train_only_config(4),
    )
    .unwrap();
    let encoded = tokenizer.encode(text);

    assert_eq!(dataset.train().len(), 6);
    for (start, sample) in dataset.train().iter().enumerate() {
        assert_eq!(sample.input, encoded[start..start + 4]);
        assert_eq!(sample.target, encoded[start + 1..start + 5]);
    }
}

#[test]
fn bpe_respects_sequence_length_and_stride() {
    let text = "abcdefghij";
    let tokenizer = bpe_tokenizer(&[text], 260);
    let encoded = tokenizer.encode(text);

    let stride_two = Dataset::from_documents_with_bpe(
        [document("doc", text)],
        &tokenizer,
        &train_only_config(4).with_stride(2),
    )
    .unwrap();
    assert_eq!(stride_two.sequence_length(), 4);
    assert_eq!(stride_two.stride(), 2);
    assert_eq!(stride_two.train().len(), 3);
    for (sample, start) in stride_two.train().iter().zip([0, 2, 4]) {
        assert_eq!(sample.input, encoded[start..start + 4]);
    }

    let stride_three = Dataset::from_documents_with_bpe(
        [document("doc", text)],
        &tokenizer,
        &train_only_config(4).with_stride(3),
    )
    .unwrap();
    assert_eq!(stride_three.train().len(), 2);
}

#[test]
fn bpe_preserves_partial_final_batches() {
    let text = "abcdefghi";
    let tokenizer = bpe_tokenizer(&[text], 260);
    let dataset = Dataset::from_documents_with_bpe(
        [document("doc", text)],
        &tokenizer,
        &train_only_config(4),
    )
    .unwrap();

    assert_eq!(dataset.train().len(), 5);
    let batches = dataset.train_batches(2).unwrap();
    assert_eq!(batches.len(), 3);
    assert_eq!(batches[0].batch_size(), 2);
    assert_eq!(batches[1].batch_size(), 2);
    assert_eq!(batches[2].batch_size(), 1);
    assert_eq!(batches[2].input[0], dataset.train()[4].input);
    assert_eq!(batches[2].target[0], dataset.train()[4].target);
}

#[test]
fn bpe_separates_train_and_validation_documents() {
    let documents = (0..64)
        .map(|index| {
            document(
                &format!("doc-{index}"),
                &format!("document {index} has Tamil தமிழ் and English text for windows"),
            )
        })
        .collect::<Vec<_>>();
    let config = DatasetConfig::new(4)
        .with_stride(1)
        .with_split(SplitConfig::new(0.5, 7));
    let training_texts = documents
        .iter()
        .filter(|document| config.split.assign(document.id()) == DatasetSplit::Train)
        .map(|document| document.text().to_string())
        .collect::<Vec<_>>();
    let tokenizer = bpe_tokenizer(
        &training_texts
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        260,
    );
    let dataset = Dataset::from_documents_with_bpe(documents, &tokenizer, &config).unwrap();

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
    assert_eq!(dataset.metadata().train_documents, train_ids.len());
    assert_eq!(
        dataset.metadata().validation_documents,
        validation_ids.len()
    );
}

#[test]
fn bpe_does_not_cross_document_windows() {
    let documents = (0..12)
        .map(|index| {
            document(
                &format!("doc-{index}"),
                &format!("document {index} contains a Tamil தமிழ் and English window"),
            )
        })
        .collect::<Vec<_>>();
    let tokenizer = bpe_tokenizer(
        &documents.iter().map(TextDocument::text).collect::<Vec<_>>(),
        260,
    );
    let encoded = encoded_documents(&tokenizer, &documents);
    let dataset = Dataset::from_documents_with_bpe(
        documents,
        &tokenizer,
        &train_only_config(4).with_stride(1),
    )
    .unwrap();

    assert!(!dataset.train().is_empty());
    for sample in dataset.train() {
        assert_sample_matches_encoding(sample, &encoded[&sample.document_id]);
    }
}

#[test]
fn bpe_construction_does_not_mutate_tokenizer() {
    let documents = (0..16)
        .map(|index| {
            document(
                &format!("doc-{index}"),
                &format!("document {index} Tamil தமிழ் English MiniJarvis 2026"),
            )
        })
        .collect::<Vec<_>>();
    let tokenizer = bpe_tokenizer(
        &documents.iter().map(TextDocument::text).collect::<Vec<_>>(),
        320,
    );
    let before = tokenizer.clone();
    let before_merges = tokenizer.merges().to_vec();
    let before_vocab = tokenizer.vocab_size();
    let before_encoding = tokenizer.encode("தமிழ் and English");

    let _dataset = Dataset::from_documents_with_bpe(
        documents,
        &tokenizer,
        &train_only_config(4).with_stride(2),
    )
    .unwrap();

    assert_eq!(tokenizer, before);
    assert_eq!(tokenizer.merges(), before_merges);
    assert_eq!(tokenizer.vocab_size(), before_vocab);
    assert_eq!(tokenizer.encode("தமிழ் and English"), before_encoding);
}

#[test]
fn bpe_with_learned_merges_produces_valid_windows() {
    let documents = (0..16)
        .map(|index| {
            document(
                &format!("doc-{index}"),
                &format!(
                    "The quick brown fox jumps over the lazy dog near document {index}. Tamil தமிழ் and English stay mixed while MiniJarvis processes local text."
                ),
            )
        })
        .collect::<Vec<_>>();
    let tokenizer = bpe_tokenizer(
        &documents.iter().map(TextDocument::text).collect::<Vec<_>>(),
        300,
    );
    assert!(!tokenizer.merges().is_empty());
    assert!(tokenizer.vocab_size() > 260);

    let encoded = encoded_documents(&tokenizer, &documents);
    assert!(encoded["doc-0"].len() > 5);
    let dataset = Dataset::from_documents_with_bpe(
        documents,
        &tokenizer,
        &train_only_config(4).with_stride(2),
    )
    .unwrap();
    assert!(!dataset.train().is_empty());
    for sample in dataset.train() {
        assert_sample_matches_encoding(sample, &encoded[&sample.document_id]);
    }
}

#[test]
fn bpe_validation_documents_are_not_used_for_training() {
    let documents = (0..48)
        .map(|index| {
            document(
                &format!("doc-{index}"),
                &format!("document {index} Tamil தமிழ் English text for tokenizer training"),
            )
        })
        .collect::<Vec<_>>();
    let config = DatasetConfig::new(4)
        .with_stride(1)
        .with_split(SplitConfig::new(0.5, 99));

    let mut training_ids = BTreeSet::new();
    let mut validation_ids = BTreeSet::new();
    let mut training_texts = Vec::new();
    for document in &documents {
        match config.split.assign(document.id()) {
            DatasetSplit::Train => {
                training_ids.insert(document.id().to_string());
                training_texts.push(document.text().to_string());
            }
            DatasetSplit::Validation => {
                validation_ids.insert(document.id().to_string());
            }
        }
    }
    assert!(!training_ids.is_empty());
    assert!(!validation_ids.is_empty());
    assert!(training_ids.is_disjoint(&validation_ids));

    let tokenizer = bpe_tokenizer(
        &training_texts
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>(),
        260,
    );
    let before = tokenizer.clone();
    let dataset = Dataset::from_documents_with_bpe(documents, &tokenizer, &config).unwrap();

    assert_eq!(tokenizer, before);
    let dataset_validation_ids = dataset
        .validation()
        .iter()
        .map(|sample| sample.document_id.as_str())
        .collect::<BTreeSet<_>>();
    assert!(dataset_validation_ids
        .iter()
        .all(|id| validation_ids.contains(*id)));
    assert!(dataset_validation_ids
        .iter()
        .all(|id| !training_ids.contains(*id)));
}

#[derive(Clone, Debug)]
struct CustomTokenizer {
    vocab_size: usize,
    tokens: Vec<u32>,
}

impl DatasetTokenizer for CustomTokenizer {
    fn kind(&self) -> TokenizerKind {
        TokenizerKind::Character
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn encode(&self, _text: &str) -> Vec<u32> {
        self.tokens.clone()
    }

    fn special_tokens(&self) -> SpecialTokens {
        SpecialTokens::default()
    }

    fn add_bos(&self) -> bool {
        false
    }

    fn add_eos(&self) -> bool {
        false
    }
}

#[test]
fn bpe_rejects_invalid_token_ids_and_vocabulary_mismatch() {
    let invalid_id = CustomTokenizer {
        vocab_size: 4,
        tokens: vec![4, 5],
    };
    let error = Dataset::from_documents_with_tokenizer(
        [document("bad", "text")],
        &invalid_id,
        &train_only_config(1),
    )
    .unwrap_err();
    match error {
        MjDatasetError::InvalidTokenId {
            token_id,
            vocab_size,
            document_id,
        } => {
            assert_eq!(token_id, 4);
            assert_eq!(vocab_size, 4);
            assert_eq!(document_id, "bad");
        }
        other => panic!("unexpected error: {other}"),
    }

    let too_small_vocab = CustomTokenizer {
        vocab_size: 3,
        tokens: vec![0, 1],
    };
    let error = Dataset::from_documents_with_tokenizer(
        [document("bad", "text")],
        &too_small_vocab,
        &train_only_config(1),
    )
    .unwrap_err();
    assert!(matches!(error, MjDatasetError::InvalidConfig { .. }));

    let empty_vocab = CustomTokenizer {
        vocab_size: 0,
        tokens: vec![],
    };
    let error = Dataset::from_documents_with_tokenizer(
        [document("bad", "text")],
        &empty_vocab,
        &train_only_config(1),
    )
    .unwrap_err();
    assert!(matches!(error, MjDatasetError::InvalidConfig { .. }));
}

#[test]
fn character_tokenizer_dataset_compatibility_is_preserved() {
    let text = "abcde";
    let tokenizer = Tokenizer::build_from_texts([text]);
    let config = train_only_config(4);
    let dataset = Dataset::from_documents([document("doc", text)], &tokenizer, &config).unwrap();

    let sample = &dataset.train()[0];
    assert_eq!(tokenizer.decode(&sample.input).unwrap(), "abcd");
    assert_eq!(tokenizer.decode(&sample.target).unwrap(), "bcde");
    assert_eq!(dataset.tokenizer_kind(), TokenizerKind::Character);
    assert_eq!(dataset.tokenizer_vocab_size(), tokenizer.vocab_size());
    assert_eq!(dataset.metadata().tokenizer_kind, TokenizerKind::Character);
    assert!(!dataset.metadata().add_bos);
    assert!(!dataset.metadata().add_eos);

    let via_trait =
        Dataset::from_documents_with_tokenizer([document("doc", text)], &tokenizer, &config)
            .unwrap();
    assert_eq!(via_trait.train(), dataset.train());
    assert_eq!(via_trait.statistics(), dataset.statistics());
}

#[test]
fn bpe_dataset_construction_is_deterministic() {
    let documents = (0..32)
        .map(|index| {
            document(
                &format!("doc-{index}"),
                &format!("document {index} Tamil தமிழ் English text for deterministic chunks"),
            )
        })
        .collect::<Vec<_>>();
    let tokenizer = bpe_tokenizer(
        &documents.iter().map(TextDocument::text).collect::<Vec<_>>(),
        384,
    );
    let config = DatasetConfig::new(4)
        .with_stride(1)
        .with_split(SplitConfig::new(0.5, 1234));

    let first = Dataset::from_documents_with_bpe(documents.clone(), &tokenizer, &config).unwrap();
    let second = Dataset::from_documents_with_bpe(documents, &tokenizer, &config).unwrap();

    assert_eq!(first.train(), second.train());
    assert_eq!(first.validation(), second.validation());
    assert_eq!(first.statistics(), second.statistics());
    assert_eq!(first.metadata(), second.metadata());
}

#[test]
fn bpe_dataset_statistics_and_metadata_are_correct() {
    let tokenizer = bpe_tokenizer(&["abcdefghij", "xy"], 260);
    let dataset = Dataset::from_documents_with_bpe(
        [
            document("long", "abcdefghij"),
            document("short", "xy"),
            document("empty", ""),
        ],
        &tokenizer,
        &train_only_config(4).with_stride(2),
    )
    .unwrap();

    let statistics = dataset.statistics();
    assert_eq!(statistics.input_documents, 3);
    assert_eq!(statistics.split_documents, 3);
    assert_eq!(statistics.documents, 2);
    assert_eq!(statistics.empty_documents, 1);
    assert_eq!(statistics.train_documents, 2);
    assert_eq!(statistics.validation_documents, 0);
    assert_eq!(statistics.skipped_short_documents, 1);
    assert_eq!(statistics.token_count, 12);
    assert_eq!(statistics.train_tokens, 12);
    assert_eq!(statistics.train_sequences, 3);
    assert_eq!(statistics.total_sequences(), 3);
    assert_eq!(statistics.total_tokens(), 12);

    let metadata = dataset.metadata();
    assert_eq!(metadata.tokenizer_kind, TokenizerKind::ByteBpe);
    assert_eq!(metadata.tokenizer_vocab_size, tokenizer.vocab_size());
    assert_eq!(metadata.sequence_length, 4);
    assert_eq!(metadata.stride, 2);
    assert_eq!(metadata.documents, 2);
    assert_eq!(metadata.train_documents, 2);
    assert_eq!(metadata.validation_documents, 0);
    assert_eq!(metadata.samples, 3);
    assert_eq!(metadata.train_samples, 3);
    assert_eq!(metadata.validation_samples, 0);
    assert_eq!(metadata.tokens, 12);
    assert_eq!(metadata.train_tokens, 12);
    assert_eq!(metadata.validation_tokens, 0);
}

#[test]
fn bpe_large_documents_produce_multiple_windows() {
    let text = "0123456789abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ!@#$%^&*()_+-=[]{};:'\",.<>/?\\|`~0123456789abcdefghijklmnopqrstuvwxyz";
    let tokenizer = bpe_tokenizer(&[text], 260);
    let tokens = tokenizer.encode(text);
    let dataset = Dataset::from_documents_with_bpe(
        [document("large", text)],
        &tokenizer,
        &train_only_config(8).with_stride(4),
    )
    .unwrap();

    let expected = (tokens.len() - 9) / 4 + 1;
    assert!(tokens.len() > 64);
    assert!(dataset.train().len() > 1);
    assert_eq!(dataset.train().len(), expected);
    assert_eq!(dataset.train()[0].input, tokens[..8]);
    assert_eq!(dataset.train()[1].input, tokens[4..12]);
}

#[test]
fn bpe_bos_eos_behavior_matches_tokenizer_configuration() {
    let text = "abcde";
    let tokenizer = ByteBpeTokenizer::train_with_config(
        [text],
        BpeTrainConfig::new(260),
        ByteBpeConfig::new().with_bos(true).with_eos(true),
    )
    .unwrap();
    let tokens = tokenizer.encode(text);
    assert_eq!(tokens.first().copied(), Some(BOS_ID));
    assert_eq!(tokens.last().copied(), Some(EOS_ID));

    let dataset = Dataset::from_documents_with_bpe(
        [document("doc", text)],
        &tokenizer,
        &train_only_config(4),
    )
    .unwrap();
    let metadata = dataset.metadata();
    assert!(metadata.add_bos);
    assert!(metadata.add_eos);
    assert_eq!(dataset.train()[0].input[0], BOS_ID);
    assert_eq!(
        dataset.train().last().unwrap().target.last().copied(),
        Some(EOS_ID)
    );

    let character = Tokenizer::build_from_texts_with_config(
        [text],
        TokenizerConfig::new().with_bos(true).with_eos(true),
    );
    let character_dataset =
        Dataset::from_documents([document("doc", text)], &character, &train_only_config(4))
            .unwrap();
    assert!(character_dataset.metadata().add_bos);
    assert!(character_dataset.metadata().add_eos);
    assert_eq!(character_dataset.train()[0].input[0], BOS_ID);
    assert_eq!(
        character_dataset
            .train()
            .last()
            .unwrap()
            .target
            .last()
            .copied(),
        Some(EOS_ID)
    );
}

#[test]
fn bpe_builds_from_local_paths() {
    let directory = TestDirectory::new("paths");
    let txt = directory.write("corpus.txt", "abcdefgh");
    let jsonl = directory.write("corpus.jsonl", "{\"text\":\"ijklmnop\"}\n");
    let tokenizer = bpe_tokenizer(&["abcdefgh", "ijklmnop"], 260);
    let dataset =
        Dataset::from_paths_with_bpe([txt, jsonl], &tokenizer, &train_only_config(4)).unwrap();

    assert_eq!(dataset.statistics().input_documents, 2);
    assert_eq!(dataset.statistics().documents, 2);
    assert_eq!(dataset.statistics().train_documents, 2);
    assert_eq!(dataset.statistics().train_sequences, 8);
    assert_eq!(dataset.tokenizer_kind(), TokenizerKind::ByteBpe);
    assert!(directory.path().exists());
}

#[test]
fn bpe_preserves_split_document_ids() {
    let tokenizer = bpe_tokenizer(&["abcdefgh", "ijklmnop"], 260);
    let config = train_only_config(4).with_document_split(DocumentSplitConfig::delimiter("\n\n"));
    let dataset = Dataset::from_documents_with_bpe(
        [document("doc", "abcdefgh\n\nijklmnop")],
        &tokenizer,
        &config,
    )
    .unwrap();

    let ids = dataset
        .train()
        .iter()
        .map(|sample| sample.document_id.as_str())
        .collect::<BTreeSet<_>>();
    assert_eq!(ids, BTreeSet::from(["doc#0", "doc#1"]));
    assert_eq!(dataset.statistics().split_documents, 2);
    assert_eq!(dataset.statistics().documents, 2);
}
