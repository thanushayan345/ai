use mj_burn::{
    build_tokenized_dataset, cpu_device, evaluate_bits_per_byte, BitsPerByteConfig,
    LanguageModelTokenizer, Transformer, TransformerConfig,
};
use mj_dataset::{DatasetConfig, DatasetSplit, SplitConfig, TextDocument, TokenizerKind};
use mj_tokenizer::{BpeTrainConfig, ByteBpeConfig, ByteBpeTokenizer, Tokenizer, TokenizerConfig};
use std::collections::BTreeSet;

const CORPUS: [&str; 10] = [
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

fn documents() -> Vec<TextDocument> {
    CORPUS
        .iter()
        .enumerate()
        .map(|(index, text)| TextDocument::new(format!("corpus-{index}"), "corpus", index, *text))
        .collect()
}

fn split() -> SplitConfig {
    SplitConfig::new(0.3, 42)
}

fn character_tokenizer() -> Tokenizer {
    Tokenizer::build_from_texts_with_config(
        CORPUS,
        TokenizerConfig::new().with_bos(true).with_eos(true),
    )
}

fn bpe_tokenizer() -> ByteBpeTokenizer {
    ByteBpeTokenizer::train_with_config(
        CORPUS,
        BpeTrainConfig::new(320),
        ByteBpeConfig::new().with_bos(true).with_eos(true),
    )
    .unwrap()
}

fn document_ids(samples: &[mj_dataset::NextTokenSample]) -> BTreeSet<String> {
    samples
        .iter()
        .map(|sample| sample.document_id.clone())
        .collect()
}

fn content_tokens(tokenizer: &dyn LanguageModelTokenizer, texts: &[&str]) -> usize {
    texts
        .iter()
        .map(|text| tokenizer.encode_with_boundaries(text, false, false).len())
        .sum()
}

#[test]
fn both_tokenizers_use_the_same_document_split() {
    let docs = documents();
    let config = DatasetConfig::new(8).with_stride(4).with_split(split());
    let character = character_tokenizer();
    let bpe = bpe_tokenizer();

    let character_dataset = build_tokenized_dataset(&character, &docs, &config).unwrap();
    let bpe_dataset = build_tokenized_dataset(&bpe, &docs, &config).unwrap();

    assert_eq!(
        document_ids(character_dataset.validation()),
        document_ids(bpe_dataset.validation())
    );
    assert_eq!(
        document_ids(character_dataset.train()),
        document_ids(bpe_dataset.train())
    );
    assert!(!character_dataset.validation().is_empty());
}

#[test]
fn bits_per_byte_uses_the_utf8_byte_denominator_for_both_tokenizers() {
    let docs = documents();
    let eval_docs = docs
        .iter()
        .filter(|document| split().assign(document.id()) == DatasetSplit::Validation)
        .collect::<Vec<_>>();
    assert!(
        !eval_docs.is_empty(),
        "the fixed split must contain documents"
    );

    let eval_texts = eval_docs
        .iter()
        .map(|document| document.text())
        .collect::<Vec<_>>();
    let expected_bytes = eval_texts.iter().map(|text| text.len()).sum::<usize>();
    let expected_characters = eval_texts
        .iter()
        .map(|text| text.chars().count())
        .sum::<usize>();

    let character = character_tokenizer();
    let bpe = bpe_tokenizer();
    let device = cpu_device();
    let character_model = Transformer::new(
        TransformerConfig::new(character.vocab_size(), 32, 2, 2, 64, 8).with_dropout(0.0),
        &device,
    )
    .unwrap();
    let bpe_model = Transformer::new(
        TransformerConfig::new(bpe.vocab_size(), 32, 2, 2, 64, 8).with_dropout(0.0),
        &device,
    )
    .unwrap();

    let config = BitsPerByteConfig::new(8);
    let character_report =
        evaluate_bits_per_byte(&character_model, &character, &eval_texts, config).unwrap();
    let bpe_report = evaluate_bits_per_byte(&bpe_model, &bpe, &eval_texts, config).unwrap();

    assert_eq!(character_report.utf8_bytes, expected_bytes);
    assert_eq!(bpe_report.utf8_bytes, expected_bytes);
    assert_eq!(character_report.utf8_bytes, bpe_report.utf8_bytes);
    assert_eq!(character_report.documents, eval_texts.len());
    assert_eq!(bpe_report.documents, eval_texts.len());

    assert_eq!(character_report.tokenizer_kind, TokenizerKind::Character);
    assert_eq!(bpe_report.tokenizer_kind, TokenizerKind::ByteBpe);
    assert_eq!(
        character_report.tokenizer_vocab_size,
        character.vocab_size()
    );
    assert_eq!(bpe_report.tokenizer_vocab_size, bpe.vocab_size());
    assert_eq!(
        character_report.tokenizer_fingerprint,
        character.fingerprint()
    );
    assert_eq!(bpe_report.tokenizer_fingerprint, bpe.fingerprint());

    assert_eq!(character_report.content_tokens, expected_characters);
    assert_eq!(bpe_report.content_tokens, content_tokens(&bpe, &eval_texts));
    assert!(bpe_report.content_tokens <= character_report.content_tokens);
    assert!(bpe_report.tokenizer_vocab_size > character_report.tokenizer_vocab_size);
    assert!(character_report.bits_per_byte.is_finite());
    assert!(bpe_report.bits_per_byte.is_finite());
}

#[test]
fn bits_per_byte_evaluation_is_reproducible() {
    let docs = documents();
    let eval_texts = docs
        .iter()
        .filter(|document| split().assign(document.id()) == DatasetSplit::Validation)
        .map(|document| document.text())
        .collect::<Vec<_>>();
    assert!(!eval_texts.is_empty());

    let tokenizer = character_tokenizer();
    let device = cpu_device();
    let model = Transformer::new(
        TransformerConfig::new(tokenizer.vocab_size(), 32, 2, 2, 64, 8).with_dropout(0.0),
        &device,
    )
    .unwrap();
    let config = BitsPerByteConfig::new(8);

    let first = evaluate_bits_per_byte(&model, &tokenizer, &eval_texts, config).unwrap();
    let second = evaluate_bits_per_byte(&model, &tokenizer, &eval_texts, config).unwrap();

    assert_eq!(first, second);
    assert!(
        (first.bits_per_token - first.total_nll_bits / first.content_tokens as f64).abs() < 1e-12
    );
    assert!((first.bits_per_byte - first.total_nll_bits / first.utf8_bytes as f64).abs() < 1e-12);
    assert!(
        (first.mean_loss * first.content_tokens as f64
            - first.total_nll_bits * std::f64::consts::LN_2)
            .abs()
            < 1e-9
    );
}
