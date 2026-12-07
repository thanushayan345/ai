use std::time::Instant;

use mj_dataset::{
    Dataset, DatasetConfig, DatasetSplit, DatasetStatistics, SplitConfig, TextDocument,
    TokenizerKind,
};
use mj_tokenizer::{BpeTrainConfig, ByteBpeTokenizer, Tokenizer};

const CORPUS: &[&str] = &[
    "தமிழ் மொழி அழகானது. வணக்கம் உலகம்!",
    "MiniJarvis runs locally on a small offline CPU.",
    "தமிழ் and English mix in one sentence.",
    "Numbers 2026, punctuation !?., and whitespace are preserved.",
    "கோபு\u{0307} shows a Tamil combining mark.",
    "Line one\nline two\ttabbed end.",
];

struct Comparison {
    vocab_size: usize,
    dataset: Dataset,
    build_time: f64,
}

fn make_documents() -> Vec<TextDocument> {
    (0..24)
        .map(|index| {
            let base = CORPUS[index % CORPUS.len()];
            TextDocument::new(
                format!("doc-{index:02}"),
                "memory",
                index,
                format!("{base} Document {index}. {base}"),
            )
        })
        .collect()
}

fn build_comparison(
    tokenizer_kind: TokenizerKind,
    vocab_size: usize,
    config: &DatasetConfig,
    build: impl FnOnce() -> Dataset,
) -> Comparison {
    let start = Instant::now();
    let dataset = build();
    let build_time = start.elapsed().as_secs_f64();
    assert_eq!(dataset.tokenizer_kind(), tokenizer_kind);
    assert_eq!(dataset.tokenizer_vocab_size(), vocab_size);
    assert_eq!(dataset.metadata().tokenizer_vocab_size, vocab_size);
    assert!(!dataset.train().is_empty());
    assert!(!dataset.validation().is_empty());

    for sample in dataset.train().iter().chain(dataset.validation()) {
        assert_eq!(sample.input.len(), config.sequence_length);
        assert_eq!(sample.target.len(), config.sequence_length);
        assert!(sample
            .input
            .iter()
            .chain(&sample.target)
            .all(|&id| (id as usize) < vocab_size));
        assert_eq!(
            sample.input[1..],
            sample.target[..config.sequence_length - 1]
        );
    }

    assert!(!dataset.train_batches(4).unwrap().is_empty());
    assert!(!dataset.validation_batches(4).unwrap().is_empty());

    Comparison {
        vocab_size,
        dataset,
        build_time,
    }
}

fn average(total: usize, count: usize) -> f64 {
    if count == 0 {
        0.0
    } else {
        total as f64 / count as f64
    }
}

fn print_metric(label: &str, character: String, bpe: String) {
    println!("{label:<32} {character:>18} {bpe:>18}");
}

fn print_stats(character: &DatasetStatistics, bpe: &DatasetStatistics, config: &DatasetConfig) {
    print_metric(
        "input documents",
        character.input_documents.to_string(),
        bpe.input_documents.to_string(),
    );
    print_metric(
        "split documents",
        character.split_documents.to_string(),
        bpe.split_documents.to_string(),
    );
    print_metric(
        "usable documents",
        character.documents.to_string(),
        bpe.documents.to_string(),
    );
    print_metric(
        "train / validation docs",
        format!(
            "{} / {}",
            character.train_documents, character.validation_documents
        ),
        format!("{} / {}", bpe.train_documents, bpe.validation_documents),
    );
    print_metric(
        "train / validation samples",
        format!(
            "{} / {}",
            character.train_sequences, character.validation_sequences
        ),
        format!("{} / {}", bpe.train_sequences, bpe.validation_sequences),
    );
    print_metric(
        "total samples",
        character.total_sequences().to_string(),
        bpe.total_sequences().to_string(),
    );
    print_metric(
        "total source tokens",
        character.total_tokens().to_string(),
        bpe.total_tokens().to_string(),
    );
    print_metric(
        "avg tokens/document",
        format!(
            "{:.2}",
            average(character.total_tokens(), character.documents)
        ),
        format!("{:.2}", average(bpe.total_tokens(), bpe.documents)),
    );
    print_metric(
        "avg tokens/sample",
        format!(
            "{:.2}",
            average(character.total_tokens(), character.total_sequences())
        ),
        format!("{:.2}", average(bpe.total_tokens(), bpe.total_sequences())),
    );
    print_metric(
        "window input tokens",
        config.sequence_length.to_string(),
        config.sequence_length.to_string(),
    );
}

fn main() {
    let documents = make_documents();
    let config = DatasetConfig::new(8)
        .with_stride(4)
        .with_split(SplitConfig::new(0.25, 42));
    let training_texts = documents
        .iter()
        .filter(|document| config.split.assign(document.id()) == DatasetSplit::Train)
        .map(|document| document.text().to_string())
        .collect::<Vec<_>>();

    assert!(!training_texts.is_empty());
    assert!(documents
        .iter()
        .any(|document| config.split.assign(document.id()) == DatasetSplit::Validation));
    assert!(documents
        .iter()
        .filter(|document| config.split.assign(document.id()) == DatasetSplit::Validation)
        .all(|document| !training_texts.contains(&document.text().to_string())));

    let character_tokenizer = Tokenizer::build_from_texts(training_texts.iter());
    let bpe_tokenizer = ByteBpeTokenizer::train(
        training_texts.iter(),
        BpeTrainConfig::new(384).with_min_pair_frequency(2),
    )
    .expect("train BPE tokenizer on training documents only");

    let character = build_comparison(
        TokenizerKind::Character,
        character_tokenizer.vocab_size(),
        &config,
        || Dataset::from_documents(documents.clone(), &character_tokenizer, &config).unwrap(),
    );
    let bpe = build_comparison(
        TokenizerKind::ByteBpe,
        bpe_tokenizer.vocab_size(),
        &config,
        || Dataset::from_documents_with_bpe(documents.clone(), &bpe_tokenizer, &config).unwrap(),
    );

    println!("Dataset tokenizer comparison");
    println!(
        "same corpus; both tokenizers trained only on the {} training documents",
        training_texts.len()
    );
    println!(
        "split: validation_fraction={} seed={} | sequence_length={} stride={}",
        config.split.validation_fraction, config.split.seed, config.sequence_length, config.stride
    );
    println!();
    print_metric("metric", "character".to_string(), "byte_bpe".to_string());
    print_metric(
        "tokenizer vocabulary size",
        character.vocab_size.to_string(),
        bpe.vocab_size.to_string(),
    );
    print_metric(
        "BPE merges",
        "n/a".to_string(),
        bpe_tokenizer.merges().len().to_string(),
    );
    print_metric(
        "dataset construction time (s)",
        format!("{:.6}", character.build_time),
        format!("{:.6}", bpe.build_time),
    );
    print_stats(
        character.dataset.statistics(),
        bpe.dataset.statistics(),
        &config,
    );
    println!();
    println!("Both datasets produced valid aligned next-token samples.");
    println!("Lower token counts are not by themselves evidence of better language quality.");
}
