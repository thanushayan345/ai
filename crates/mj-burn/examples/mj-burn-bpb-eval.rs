//! Character versus byte-BPE bits-per-byte evaluation on one Tamil-English
//! corpus.
//!
//! The example reports three clearly separated things:
//!
//! 1. tokenizer statistics, which need no model;
//! 2. bits per byte from a randomly initialized model, which is structurally
//!    valid but says nothing about language quality;
//! 3. bits per byte from a small model trained separately with each tokenizer.
//!
//! Both tokenizers see the same corpus and both evaluations use the same
//! deterministic validation split. The tokenizers are learned on the whole
//! corpus (standard practice); the models are trained only on the training
//! split.

use mj_burn::{
    cpu_training_device, evaluate_bits_per_byte, BitsPerByteConfig, LanguageModelTokenizer,
    LanguageModelTrainer, LanguageModelTrainerConfig, Transformer, TransformerConfig,
};
use mj_dataset::{DatasetConfig, DatasetSplit, SplitConfig, TextDocument};
use mj_tokenizer::{BpeTrainConfig, ByteBpeConfig, ByteBpeTokenizer, Tokenizer, TokenizerConfig};
use std::error::Error;
use std::time::Instant;

const CORPUS: [&str; 12] = [
    "தமிழ் மொழி அழகானது. தமிழ் எங்கள் மொழி.",
    "Tamil is a beautiful language with a long history.",
    "MiniJarvis learns from local Tamil and English text.",
    "வணக்கம் உலகம். இது ஒரு சிறிய மொழி மாதிரி.",
    "The model is trained from random weights on a CPU.",
    "நான் தமிழ் மற்றும் ஆங்கிலம் கற்பேன்.",
    "Local training keeps the assistant offline and private.",
    "இது ஒரு சோதனை. தமிழ் ஆங்கிலம் கலந்த உரை.",
    "A small model cannot become fluent, but the metric is honest.",
    "தமிழ் எழுத்துகள் பல வடிவங்களில் எழுதப்படுகின்றன.",
    "English and Tamil can share the same byte vocabulary.",
    "இந்த உரை சோதனைக்காக மட்டுமே.",
];

const VALIDATION_FRACTION: f64 = 0.3;
const SPLIT_SEED: u64 = 42;
const MAX_SEQ_LEN: usize = 16;
const MODEL_MAX_SEQ_LEN: usize = 32;

fn documents() -> Vec<TextDocument> {
    CORPUS
        .iter()
        .enumerate()
        .map(|(index, text)| TextDocument::new(format!("corpus-{index}"), "corpus", index, *text))
        .collect()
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
    .expect("byte-BPE training must succeed")
}

fn statistics(tokenizer: &dyn LanguageModelTokenizer, texts: &[&str]) -> (usize, usize) {
    let tokens = texts
        .iter()
        .map(|text| tokenizer.encode_with_boundaries(text, false, false).len())
        .sum();
    let bytes = texts.iter().map(|text| text.len()).sum();
    (tokens, bytes)
}

fn model_config(vocab_size: usize) -> TransformerConfig {
    TransformerConfig::new(vocab_size, 64, 2, 2, 128, MODEL_MAX_SEQ_LEN).with_dropout(0.0)
}

fn trainer_config() -> LanguageModelTrainerConfig {
    LanguageModelTrainerConfig::new(6, 0.01)
        .with_grad_clip_norm(1.0)
        .with_batch_size(4)
}

fn dataset_config() -> DatasetConfig {
    DatasetConfig::new(MAX_SEQ_LEN)
        .with_stride(MAX_SEQ_LEN / 2)
        .with_split(SplitConfig::new(0.0, SPLIT_SEED))
}

fn print_statistics(
    label: &str,
    tokenizer: &dyn LanguageModelTokenizer,
    eval_texts: &[&str],
) -> (usize, usize) {
    let (tokens, bytes) = statistics(tokenizer, eval_texts);
    println!(
        "{label:<10} vocab={:<5} content_tokens={:<6} utf8_bytes={:<6} bytes_per_token={:.3}",
        tokenizer.vocab_size(),
        tokens,
        bytes,
        bytes as f64 / tokens.max(1) as f64
    );
    (tokens, bytes)
}

fn print_report(
    label: &str,
    report: &mj_burn::BitsPerByteReport,
    content_tokens: usize,
    utf8_bytes: usize,
) {
    println!(
        "{label:<10} bits_per_token={:.6} bits_per_byte={:.6} windows={:<4} documents={} content_tokens={} utf8_bytes={}",
        report.bits_per_token,
        report.bits_per_byte,
        report.windows,
        report.documents,
        content_tokens,
        utf8_bytes,
    );
}

fn main() -> Result<(), Box<dyn Error>> {
    let documents = documents();
    let split = SplitConfig::new(VALIDATION_FRACTION, SPLIT_SEED);
    let (train_documents, evaluation_documents): (Vec<_>, Vec<_>) = documents
        .iter()
        .cloned()
        .partition(|document| split.assign(document.id()) == DatasetSplit::Train);
    let evaluation_texts = evaluation_documents
        .iter()
        .map(|document| document.text())
        .collect::<Vec<_>>();

    if train_documents.is_empty() || evaluation_texts.is_empty() {
        return Err("the fixed split must contain both training and evaluation documents".into());
    }

    println!("=== corpus ===");
    println!(
        "documents: {} (train {}, evaluation {})",
        documents.len(),
        train_documents.len(),
        evaluation_documents.len()
    );
    println!(
        "evaluation_document_ids: {:?}",
        evaluation_documents
            .iter()
            .map(|document| document.id())
            .collect::<Vec<_>>()
    );
    println!(
        "evaluation_utf8_bytes: {}",
        evaluation_texts
            .iter()
            .map(|text| text.len())
            .sum::<usize>()
    );
    println!(
        "note: both tokenizers are learned on the full corpus; both models use the same split"
    );

    let character = character_tokenizer();
    let bpe = bpe_tokenizer();
    let device = cpu_training_device();
    let bits_per_byte_config = BitsPerByteConfig::new(MAX_SEQ_LEN);

    println!();
    println!("=== tokenizer statistics (evaluation documents, no model involved) ===");
    let (character_tokens, character_bytes) =
        print_statistics("character", &character, &evaluation_texts);
    let (bpe_tokens, bpe_bytes) = print_statistics("byte_bpe", &bpe, &evaluation_texts);
    assert_eq!(character_bytes, bpe_bytes);

    println!();
    println!("=== random-initialization evaluation (structurally valid, NOT language quality) ===");
    device.seed(7);
    let random_character_model = Transformer::new(model_config(character.vocab_size()), &device)?;
    let random_character = evaluate_bits_per_byte(
        &random_character_model,
        &character,
        &evaluation_texts,
        bits_per_byte_config,
    )?;
    print_report(
        "character",
        &random_character,
        character_tokens,
        character_bytes,
    );

    device.seed(7);
    let random_bpe_model = Transformer::new(model_config(bpe.vocab_size()), &device)?;
    let random_bpe = evaluate_bits_per_byte(
        &random_bpe_model,
        &bpe,
        &evaluation_texts,
        bits_per_byte_config,
    )?;
    print_report("byte_bpe", &random_bpe, bpe_tokens, bpe_bytes);
    println!("note: random weights give comparable values near the uniform baseline only");

    println!();
    println!("=== trained-model evaluation (tiny CPU models, still NOT evidence of fluency) ===");
    device.seed(11);
    let character_model = Transformer::new(model_config(character.vocab_size()), &device)?;
    let mut character_trainer =
        LanguageModelTrainer::new(character_model, trainer_config())?.with_tokenizer(&character)?;
    let started = Instant::now();
    let character_training =
        character_trainer.fit_tokenized(&character, &train_documents, &dataset_config())?;
    let character_seconds = started.elapsed().as_secs_f64();
    let character_report = evaluate_bits_per_byte(
        character_trainer.model(),
        &character,
        &evaluation_texts,
        bits_per_byte_config,
    )?;
    print_report(
        "character",
        &character_report,
        character_tokens,
        character_bytes,
    );
    println!(
        "           initial_loss={:.6} final_loss={:.6} optimizer_steps={} train_seconds={:.2}",
        character_training.initial_loss,
        character_training.final_loss,
        character_training.steps,
        character_seconds
    );

    device.seed(11);
    let bpe_model = Transformer::new(model_config(bpe.vocab_size()), &device)?;
    let mut bpe_trainer =
        LanguageModelTrainer::new(bpe_model, trainer_config())?.with_tokenizer(&bpe)?;
    let started = Instant::now();
    let bpe_training = bpe_trainer.fit_tokenized(&bpe, &train_documents, &dataset_config())?;
    let bpe_seconds = started.elapsed().as_secs_f64();
    let bpe_report = evaluate_bits_per_byte(
        bpe_trainer.model(),
        &bpe,
        &evaluation_texts,
        bits_per_byte_config,
    )?;
    print_report("byte_bpe", &bpe_report, bpe_tokens, bpe_bytes);
    println!(
        "           initial_loss={:.6} final_loss={:.6} optimizer_steps={} train_seconds={:.2}",
        bpe_training.initial_loss, bpe_training.final_loss, bpe_training.steps, bpe_seconds
    );

    println!();
    println!("=== notes ===");
    println!("- bits_per_byte is the tokenizer-independent value to compare.");
    println!("- bits_per_token is not comparable across tokenizers.");
    println!(
        "- model hyperparameters are identical; token and step counts differ by tokenization."
    );
    println!("- this run is a metric check, not a language-quality benchmark.");

    Ok(())
}
