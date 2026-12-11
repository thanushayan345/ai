use super::Result;
use crate::{baseline_training::train_tokenizer, *};
use mj_dataset::{
    CorpusPreparationConfig, NextTokenBatch, PreparedCorpus, TextDocument, ThreeWaySplit,
};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::{fs, path::Path};
pub fn config() -> BaselineConfig {
    BaselineConfig {
        sequence_length: 16,
        stride: 8,
        batch_size: 2,
        vocab_size: 443,
        ..Default::default()
    }
}
pub fn corpus(dir: &Path) -> Result<PreparedCorpus> {
    let mut prep = CorpusPreparationConfig::default();
    prep.split.seed = 42;
    Ok(PreparedCorpus::from_path(dir.join("corpus"), prep)?)
}
pub fn digest(bytes: &[u8]) -> String {
    format!("{:x}", Sha256::digest(bytes))
}
fn identity(dir: &Path) -> Result<Value> {
    let mut files = std::collections::BTreeMap::new();
    for path in [
        "initial/model.bpk",
        "initial/metadata.txt",
        "initial/optimizer.bpk",
        "initial/tokenizer/artifact.txt",
        "train.txt",
        "validation.txt",
    ] {
        files.insert(path.to_string(), digest(&fs::read(dir.join(path))?));
    }
    for entry in fs::read_dir(dir.join("corpus"))? {
        let path = entry?.path();
        if !path.is_file() {
            return Err("unexpected corpus entry".into());
        }
        files.insert(
            path.strip_prefix(dir)?
                .to_str()
                .ok_or("non-UTF8 filename")?
                .to_string(),
            digest(&fs::read(path)?),
        );
    }
    Ok(json!({"fixture_fingerprint":digest(&serde_json::to_vec(&files)?),"files":files}))
}
pub fn verify(dir: &Path) -> Result<Value> {
    let actual = identity(dir)?;
    let saved: Value = serde_json::from_slice(&fs::read(dir.join("fixture.json"))?)?;
    if saved != actual {
        return Err("fixture checksum mismatch".into());
    }
    Ok(actual)
}
pub fn create(dir: &Path) -> Result<()> {
    fs::create_dir(dir)?;
    fs::create_dir(dir.join("corpus"))?;
    let words = [
        "river", "forest", "sand", "stone", "field", "garden", "mountain", "sea", "lake", "wind",
        "leaf", "island", "town", "valley", "sun", "rain", "boat", "planet", "lamp", "flower",
        "tree", "star", "moon", "cloud",
    ];
    for (i, w) in words.iter().enumerate() {
        let line = format!(
            "Observation {i}: the {w} appears in a bilingual story. Notes about {w} and the sky. புதிய கதை {i}.\n"
        );
        fs::write(dir.join(format!("corpus/doc-{i:02}.txt")), line)?;
    }
    let corpus = corpus(dir)?;
    let train = corpus.documents_for(ThreeWaySplit::Train);
    let val = corpus.documents_for(ThreeWaySplit::Validation);
    if val.is_empty() {
        return Err("empty validation split".into());
    }
    for (name, docs) in [("train.txt", &train), ("validation.txt", &val)] {
        fs::write(
            dir.join(name),
            docs.iter()
                .map(TextDocument::text)
                .collect::<Vec<_>>()
                .join("\n"),
        )?;
    }
    let mut tokenizer_docs = train;
    for (i, prompt) in [
        "வணக்கம்",
        "தமிழ்",
        "நீங்கள் எப்படி இருக்கிறீர்கள்?",
        "Hello MiniJarvis",
        "வணக்கம் MiniJarvis",
        "தமிழ் and English",
    ]
    .iter()
    .enumerate()
    {
        tokenizer_docs.push(TextDocument::new(
            format!("prompt-{i}"),
            "tokenizer",
            i,
            format!("{prompt}\n").repeat(60),
        ));
    }
    let c = config();
    let tok = train_tokenizer(&c, &tokenizer_docs)?;
    let device = cpu_training_device();
    device.seed(c.seed);
    let model = Transformer::new(
        TransformerConfig::new(
            tok.vocab_size(),
            c.d_model,
            c.n_layers,
            c.n_heads,
            c.d_ff,
            c.sequence_length,
        )
        .with_dropout(0.),
        &device,
    )?;
    let tc = LanguageModelTrainerConfig::new(1, c.learning_rate)
        .with_batch_size(2)
        .with_grad_clip_norm(1.);
    LanguageModelTrainer::new(model, tc)?
        .with_tokenizer(&tok)?
        .save_checkpoint(dir.join("initial"))?;
    fs::write(
        dir.join("fixture.json"),
        serde_json::to_vec_pretty(&identity(dir)?)?,
    )?;
    Ok(())
}
pub fn batch(dir: &Path, tok: &mj_tokenizer::LoadedTokenizer) -> Result<NextTokenBatch> {
    let corpus = corpus(dir)?;
    let docs = corpus.documents_for(ThreeWaySplit::Train);
    let mut batches = crate::baseline_training::encode_batches(tok, &docs, 16, 8, 2)?;
    let pad = tok.special_tokens().pad();
    let index = batches
        .iter()
        .position(|b| {
            b.input.len() == 2
                && !b
                    .target
                    .iter()
                    .flatten()
                    .chain(b.input.iter().flatten())
                    .any(|id| *id == pad)
        })
        .ok_or("missing unpadded batch")?;
    Ok(batches.swap_remove(index))
}
