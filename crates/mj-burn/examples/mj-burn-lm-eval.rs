use mj_burn::{
    compare_evaluation_reports, cpu_device, cpu_training_device, validate_disjoint_documents,
    EvaluationConfig, EvaluationReport, LanguageModelEvaluator, LanguageModelTrainer,
    LanguageModelTrainerConfig, Transformer, TransformerConfig,
};
use mj_dataset::{Dataset, DatasetConfig, SplitConfig, TextDocument};
use mj_tokenizer::Tokenizer;
use std::time::Instant;

const TRAIN_TEXTS: [&str; 12] = [
    "தமிழ் மொழி அழகானது. தமிழ் எங்கள் மொழி.",
    "வணக்கம் உலகம். இது ஒரு சிறிய மொழி மாதிரி.",
    "நான் தமிழ் மற்றும் ஆங்கிலம் கற்பேன்.",
    "இது ஒரு சோதனை. தமிழ் ஆங்கிலம் கலந்த உரை.",
    "Tamil is a beautiful language with a long history.",
    "MiniJarvis learns from local Tamil and English text.",
    "The model is trained from random weights on a CPU.",
    "Local training keeps the assistant offline and private.",
    "MiniJarvis reads Tamil and English together.",
    "தமிழ் and English share this training sentence.",
    "Local text includes தமிழ் words and English words.",
    "The model sees தமிழ் characters and Latin characters.",
];

const TAMIL_HELDOUT: [&str; 2] = [
    "இந்த வாக்கியம் பயிற்சியில் இல்லை. இது புதிய சோதனை.",
    "தமிழ் மொழி பற்றிய புதிய வாக்கியம் இங்கே உள்ளது.",
];

const ENGLISH_HELDOUT: [&str; 2] = [
    "This held-out sentence never appears in the training corpus.",
    "Evaluation measures next-token prediction without updating weights.",
];

const MIXED_HELDOUT: [&str; 2] = [
    "This held-out line mixes English with தமிழ் words.",
    "புதிய mixed sentence has both தமிழ் and English.",
];

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let training_device = cpu_training_device();
    training_device.seed(59);
    let tokenizer = Tokenizer::build_from_texts(TRAIN_TEXTS);
    let training = dataset_from_texts(&tokenizer, &TRAIN_TEXTS, 0.0, "train")?;
    let tamil = dataset_from_texts(&tokenizer, &TAMIL_HELDOUT, 1.0, "tamil")?;
    let english = dataset_from_texts(&tokenizer, &ENGLISH_HELDOUT, 1.0, "english")?;
    let mixed = dataset_from_texts(&tokenizer, &MIXED_HELDOUT, 1.0, "mixed")?;
    validate_disjoint_documents(&training, &tamil)?;
    validate_disjoint_documents(&training, &english)?;
    validate_disjoint_documents(&training, &mixed)?;

    let config =
        TransformerConfig::new(tokenizer.vocab_size(), 64, 2, 4, 256, 64).with_dropout(0.1);
    let model = Transformer::new(config, &training_device)?;
    let mut trainer = LanguageModelTrainer::new(
        model,
        LanguageModelTrainerConfig::new(4, 0.01)
            .with_grad_clip_norm(1.0)
            .with_batch_size(4),
    )?;
    let training_started = Instant::now();
    let training_report = trainer.fit_dataset(&training)?;
    let training_elapsed = training_started.elapsed();

    let checkpoint_dir =
        std::env::temp_dir().join(format!("mj-burn-lm-eval-{}", std::process::id()));
    let checkpoint = trainer.save_checkpoint(&checkpoint_dir)?;

    let evaluation_device = cpu_device();
    let loaded = Transformer::new(config, &evaluation_device)?;
    let evaluator = LanguageModelEvaluator::from_checkpoint_with_tokenizer(
        loaded,
        &tokenizer,
        EvaluationConfig::new(2),
        &checkpoint_dir,
    )?;

    let tamil_report = evaluator.evaluate_dataset(&tamil)?;
    let english_report = evaluator.evaluate_dataset(&english)?;
    let mixed_report = evaluator.evaluate_dataset(&mixed)?;
    let heldout_documents = TAMIL_HELDOUT
        .iter()
        .enumerate()
        .map(|(index, text)| TextDocument::new(format!("tamil-{index}"), "heldout", index, *text))
        .chain(ENGLISH_HELDOUT.iter().enumerate().map(|(index, text)| {
            TextDocument::new(format!("english-{index}"), "heldout", index, *text)
        }))
        .chain(MIXED_HELDOUT.iter().enumerate().map(|(index, text)| {
            TextDocument::new(format!("mixed-{index}"), "heldout", index, *text)
        }));
    let combined = Dataset::from_documents(
        heldout_documents,
        &tokenizer,
        &DatasetConfig::new(16)
            .with_stride(8)
            .with_split(SplitConfig::new(1.0, 97)),
    )?;
    let evaluation_started = Instant::now();
    let combined_report = evaluator.evaluate_dataset(&combined)?;
    let repeated_report = evaluator.evaluate_dataset(&combined)?;
    let evaluation_elapsed = evaluation_started.elapsed();
    let comparison = compare_evaluation_reports(&[tamil_report.clone(), english_report.clone()]);

    println!(
        "corpus: {} training documents, {} Tamil, {} English, {} mixed held-out documents",
        TRAIN_TEXTS.len(),
        TAMIL_HELDOUT.len(),
        ENGLISH_HELDOUT.len(),
        MIXED_HELDOUT.len()
    );
    println!(
        "dataset: {} train samples, vocab {}",
        training.train().len(),
        tokenizer.vocab_size()
    );
    println!("transformer: {config:?}");
    println!(
        "training: epochs {}, steps {}, tokens {}, loss {:.9} -> {:.9}, wall {:.3} s",
        training_report.epochs,
        training_report.steps,
        training_report.train_tokens,
        training_report.initial_loss,
        training_report.final_loss,
        training_elapsed.as_secs_f64()
    );
    println!(
        "checkpoint: steps {}, model {} bytes, optimizer {} bytes, metadata {} bytes",
        checkpoint.steps,
        checkpoint.model_bytes,
        checkpoint.optimizer_bytes,
        checkpoint.metadata_bytes
    );
    print_report("heldout_tamil", &tamil_report);
    print_report("heldout_english", &english_report);
    print_report("heldout_mixed", &mixed_report);
    print_report("heldout_combined", &combined_report);
    println!(
        "deterministic_reports: {}",
        combined_report == repeated_report
    );
    println!(
        "comparison_english_vs_tamil: loss_delta {:.9}, token_accuracy_delta {:.9}",
        comparison[0].loss_delta, comparison[0].token_accuracy_delta
    );
    println!(
        "evaluation_wall_time_seconds: {:.3}",
        evaluation_elapsed.as_secs_f64()
    );
    println!("heldout_documents_present_in_training: false");
    println!("note: this tiny held-out corpus does not demonstrate language understanding");

    std::fs::remove_dir_all(checkpoint_dir)?;
    Ok(())
}

fn dataset_from_texts(
    tokenizer: &Tokenizer,
    texts: &[&str],
    validation_fraction: f64,
    prefix: &str,
) -> Result<Dataset, Box<dyn std::error::Error>> {
    let documents = texts.iter().enumerate().map(|(index, text)| {
        TextDocument::new(format!("{prefix}-{index}"), "heldout-corpus", index, *text)
    });
    Ok(Dataset::from_documents(
        documents,
        tokenizer,
        &DatasetConfig::new(16)
            .with_stride(8)
            .with_split(SplitConfig::new(validation_fraction, 73)),
    )?)
}

fn print_report(label: &str, report: &EvaluationReport) {
    let perplexity = report
        .perplexity
        .map(|value| format!("{value:.6}"))
        .unwrap_or_else(|| "not-representable".to_string());
    println!(
        "{label}: loss {:.9}, perplexity {perplexity}, accuracy {:.6}, tokens {}, batches {}",
        report.mean_loss, report.token_accuracy, report.tokens, report.batches
    );
}
