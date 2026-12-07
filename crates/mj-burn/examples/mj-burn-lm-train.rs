use burn::prelude::*;
use mj_burn::{
    cpu_training_device, LanguageModelTrainer, LanguageModelTrainerConfig, Transformer,
    TransformerConfig,
};
use mj_dataset::{Dataset, DatasetConfig, SplitConfig, TextDocument};
use mj_tokenizer::{Tokenizer, TokenizerConfig};
use std::time::Instant;

const TEXTS: [&str; 8] = [
    "தமிழ் மொழி அழகானது. தமிழ் எங்கள் மொழி.",
    "Tamil is a beautiful language with a long history.",
    "MiniJarvis learns from local Tamil and English text.",
    "வணக்கம் உலகம். இது ஒரு சிறிய மொழி மாதிரி.",
    "The model is trained from random weights on a CPU.",
    "நான் தமிழ் மற்றும் ஆங்கிலம் கற்பேன்.",
    "Local training keeps the assistant offline and private.",
    "இது ஒரு சோதனை. தமிழ் ஆங்கிலம் கலந்த உரை.",
];

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let device = cpu_training_device();
    device.seed(42);

    let tokenizer = Tokenizer::build_from_texts_with_config(
        TEXTS,
        TokenizerConfig::new().with_bos(true).with_eos(true),
    );
    let documents = TEXTS.iter().enumerate().map(|(index, text)| {
        TextDocument::new(format!("corpus-{index}"), "lm-train", index, *text)
    });
    let dataset = Dataset::from_documents(
        documents,
        &tokenizer,
        &DatasetConfig::new(32)
            .with_stride(16)
            .with_split(SplitConfig::new(0.2, 42)),
    )?;

    let config =
        TransformerConfig::new(tokenizer.vocab_size(), 128, 2, 4, 512, 128).with_dropout(0.1);
    let model = Transformer::new(config, &device)?;
    let trainer_config = LanguageModelTrainerConfig::new(6, 0.01)
        .with_grad_clip_norm(1.0)
        .with_batch_size(2);
    let mut trainer = LanguageModelTrainer::new(model, trainer_config)?;

    println!(
        "dataset: {} train samples, {} validation samples, vocab {}",
        dataset.train().len(),
        dataset.validation().len(),
        tokenizer.vocab_size()
    );
    println!("transformer: {config:?}");

    let started = Instant::now();
    let report = trainer.fit_dataset(&dataset)?;
    let elapsed = started.elapsed();

    println!("initial_loss: {:.9}", report.initial_loss);
    println!("final_loss: {:.9}", report.final_loss);
    println!("epochs: {}", report.epochs);
    println!("optimizer_steps: {}", report.steps);
    println!("train_tokens: {}", report.train_tokens);
    if let (Some(initial), Some(final_validation)) =
        (report.initial_validation_loss, report.final_validation_loss)
    {
        println!("initial_validation_loss: {initial:.9}");
        println!("final_validation_loss: {final_validation:.9}");
    }
    println!("wall_time_seconds: {:.3}", elapsed.as_secs_f64());

    let checkpoint_dir =
        std::env::temp_dir().join(format!("mj-burn-lm-example-{}", std::process::id()));
    let checkpoint = trainer.save_checkpoint(&checkpoint_dir)?;
    println!(
        "checkpoint: steps {}, model {} bytes, optimizer {} bytes, metadata {} bytes",
        checkpoint.steps,
        checkpoint.model_bytes,
        checkpoint.optimizer_bytes,
        checkpoint.metadata_bytes
    );

    let reloaded_model = Transformer::new(config, &device)?;
    let reloaded = LanguageModelTrainer::new(
        reloaded_model,
        LanguageModelTrainerConfig::new(1, trainer_config.learning_rate),
    )?
    .load_checkpoint(&checkpoint_dir)?;
    println!("reloaded_steps: {}", reloaded.steps());

    let prompt_ids = tokenizer.encode("தமிழ்");
    let prompt = Tensor::<2, Int>::from_data(
        TensorData::new(
            prompt_ids
                .iter()
                .map(|token| *token as i64)
                .collect::<Vec<_>>(),
            [1, prompt_ids.len()],
        ),
        &device,
    );
    let generated = reloaded.model().generate(prompt, 8)?;
    let generated_ids = generated
        .try_into_vec_as::<i64>()?
        .into_iter()
        .map(|token| token as u32)
        .collect::<Vec<_>>();
    let text = tokenizer.decode(&generated_ids)?;
    println!("greedy_generation: {text:?}");
    println!("generation_note: this tiny run is not expected to produce fluent language");

    std::fs::remove_dir_all(checkpoint_dir)?;
    Ok(())
}
