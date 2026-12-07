use burn::prelude::*;
use mj_burn::{
    compare_evaluation_reports, cpu_device, cpu_training_device, evaluate_language_model_logits,
    perplexity_from_loss, validate_disjoint_documents, EvaluationConfig, LanguageModelEvaluator,
    LanguageModelTrainer, LanguageModelTrainerConfig, MjBurnError, Transformer, TransformerConfig,
};
use mj_dataset::{Dataset, DatasetConfig, DatasetSplit, NextTokenBatch, SplitConfig, TextDocument};
use mj_tokenizer::Tokenizer;
use std::path::PathBuf;
use std::time::{SystemTime, UNIX_EPOCH};

fn tiny_config(vocab_size: usize) -> TransformerConfig {
    TransformerConfig::new(vocab_size, 32, 2, 2, 64, 16).with_dropout(0.0)
}

fn training_config(epochs: usize) -> LanguageModelTrainerConfig {
    LanguageModelTrainerConfig::new(epochs, 0.01)
        .with_grad_clip_norm(1.0)
        .with_batch_size(2)
}

fn tiny_batch() -> NextTokenBatch {
    NextTokenBatch {
        input: vec![
            vec![4, 5, 6, 7, 8, 9, 10, 11],
            vec![5, 6, 7, 8, 9, 10, 11, 4],
        ],
        target: vec![
            vec![5, 6, 7, 8, 9, 10, 11, 4],
            vec![6, 7, 8, 9, 10, 11, 4, 5],
        ],
    }
}

fn dataset_from_texts(
    tokenizer: &Tokenizer,
    texts: &[&str],
    validation_fraction: f64,
    prefix: &str,
) -> Dataset {
    let documents = texts.iter().enumerate().map(|(index, text)| {
        TextDocument::new(format!("{prefix}-{index}"), "evaluation", index, *text)
    });
    Dataset::from_documents(
        documents,
        tokenizer,
        &DatasetConfig::new(8)
            .with_stride(4)
            .with_split(SplitConfig::new(validation_fraction, 42)),
    )
    .unwrap()
}

#[test]
fn perplexity_calculation_is_safe() {
    assert_eq!(perplexity_from_loss(0.0), Some(1.0));
    let perplexity = perplexity_from_loss(2.0f64.ln()).unwrap();
    assert!((perplexity - 2.0).abs() < 1e-12);
    assert_eq!(perplexity_from_loss(1_000.0), None);
    assert_eq!(perplexity_from_loss(-1.0), None);
    assert_eq!(perplexity_from_loss(f64::NAN), None);
    assert_eq!(perplexity_from_loss(f64::INFINITY), None);
}

#[test]
fn token_accuracy_matches_argmax_predictions() {
    let device = cpu_device();
    let logits = Tensor::<3>::from_floats(
        [[[0.0, 1.0, 2.0], [2.0, 1.0, 0.0], [0.0, 3.0, 1.0]]],
        &device,
    );
    let targets = Tensor::<2, Int>::from_ints([[2, 0, 0]], &device);

    let report = evaluate_language_model_logits(logits, targets).unwrap();

    assert_eq!(report.tokens, 3);
    assert_eq!(report.batches, 1);
    assert!((report.token_accuracy - (2.0 / 3.0)).abs() < 1e-12);
}

#[test]
fn evaluation_loss_matches_transformer_loss() {
    let device = cpu_training_device();
    device.seed(41);
    let model = Transformer::new(tiny_config(12), &device).unwrap();
    let evaluator = LanguageModelEvaluator::new(model.clone(), EvaluationConfig::new(2)).unwrap();
    let batch = tiny_batch();

    let report = evaluator.evaluate_batch(&batch).unwrap();
    let input = Tensor::<2, Int>::from_ints(
        [[4, 5, 6, 7, 8, 9, 10, 11], [5, 6, 7, 8, 9, 10, 11, 4]],
        &device,
    );
    let target = Tensor::<2, Int>::from_ints(
        [[5, 6, 7, 8, 9, 10, 11, 4], [6, 7, 8, 9, 10, 11, 4, 5]],
        &device,
    );
    let expected =
        mj_burn::causal_language_model_loss(model.clone().valid().forward(input).unwrap(), target)
            .unwrap()
            .into_scalar::<f32>() as f64;

    assert!((report.mean_loss - expected).abs() < 1e-9);
    assert_eq!(report.tokens, 16);
    assert_eq!(report.batches, 1);
    assert!(report.perplexity.is_some());
}

#[test]
fn empty_evaluation_inputs_are_rejected() {
    let device = cpu_device();
    let tokenizer = Tokenizer::build_from_texts(["abcdefgh"]);
    let model = Transformer::new(tiny_config(tokenizer.vocab_size()), &device).unwrap();
    let evaluator =
        LanguageModelEvaluator::with_tokenizer(model, &tokenizer, EvaluationConfig::new(2))
            .unwrap();
    let dataset = Dataset::from_documents(
        std::iter::empty::<TextDocument>(),
        &tokenizer,
        &DatasetConfig::new(8),
    )
    .unwrap();

    assert!(matches!(
        evaluator.evaluate_dataset(&dataset).unwrap_err(),
        MjBurnError::EmptyDataset
    ));
    assert!(matches!(
        evaluator.evaluate_batches(&[]).unwrap_err(),
        MjBurnError::EmptyDataset
    ));
    assert!(matches!(
        evaluator
            .evaluate_batch(&NextTokenBatch {
                input: vec![],
                target: vec![],
            })
            .unwrap_err(),
        MjBurnError::EmptyBatch
    ));
}

#[test]
fn invalid_logits_are_rejected() {
    let device = cpu_device();
    let logits = Tensor::<3>::from_floats([[[f32::NAN, 0.0, 1.0]]], &device);
    let targets = Tensor::<2, Int>::from_ints([[0]], &device);

    let err = evaluate_language_model_logits(logits, targets).unwrap_err();
    assert!(matches!(
        err,
        MjBurnError::NonFinite {
            context: "language-model evaluation logits"
        }
    ));

    let logits = Tensor::<3>::from_floats([[[0.0, f32::INFINITY, 1.0]]], &device);
    let targets = Tensor::<2, Int>::from_ints([[0]], &device);
    assert!(evaluate_language_model_logits(logits, targets).is_err());
}

#[test]
fn inference_mode_disables_dropout() {
    let device = cpu_device();
    device.seed(19);
    let model = Transformer::new(
        TransformerConfig::new(12, 32, 2, 2, 64, 16).with_dropout(0.9),
        &device,
    )
    .unwrap();
    let evaluator = LanguageModelEvaluator::new(model, EvaluationConfig::new(2)).unwrap();
    let batch = tiny_batch();

    let first = evaluator.evaluate_batch(&batch).unwrap();
    let second = evaluator.evaluate_batch(&batch).unwrap();

    assert_eq!(first, second);
    assert!(first.mean_loss.is_finite());
}

#[test]
fn evaluation_does_not_update_model_parameters() {
    let device = cpu_training_device();
    device.seed(37);
    let model = Transformer::new(tiny_config(12), &device).unwrap();
    let original = model.clone();
    let evaluator = LanguageModelEvaluator::new(model, EvaluationConfig::new(2)).unwrap();
    let input = Tensor::<2, Int>::from_ints([[4, 5, 6, 7, 8, 9, 10, 11]], &device);

    let before = original
        .clone()
        .valid()
        .forward(input.clone())
        .unwrap()
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    evaluator.evaluate_batch(&tiny_batch()).unwrap();
    let after = evaluator
        .model()
        .clone()
        .valid()
        .forward(input)
        .unwrap()
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();

    assert_eq!(before, after);
}

#[test]
fn checkpoint_evaluation_loads_without_training() {
    let device = cpu_training_device();
    device.seed(43);
    let tokenizer = Tokenizer::build_from_texts(["abcdefgh"]);
    let config = tiny_config(tokenizer.vocab_size());
    let model = Transformer::new(config, &device).unwrap();
    let mut trainer = LanguageModelTrainer::new(model, training_config(2)).unwrap();
    trainer.fit(&[tiny_batch()]).unwrap();
    let expected = trainer.evaluate_loss(&[tiny_batch()]).unwrap();
    let directory = temp_checkpoint_dir();
    trainer.save_checkpoint(&directory).unwrap();

    let evaluation_device = cpu_device();
    let fresh_model = Transformer::new(config, &evaluation_device).unwrap();
    let evaluator = LanguageModelEvaluator::from_checkpoint_with_tokenizer(
        fresh_model,
        &tokenizer,
        EvaluationConfig::new(2),
        &directory,
    )
    .unwrap();
    let first = evaluator.evaluate_batch(&tiny_batch()).unwrap();
    let second = evaluator.evaluate_batch(&tiny_batch()).unwrap();

    assert!(
        (first.mean_loss - expected).abs() < 1e-6,
        "{} vs {}",
        first.mean_loss,
        expected
    );
    assert_eq!(first, second);
    assert!(first.perplexity.unwrap().is_finite());

    let mismatched = Transformer::new(
        TransformerConfig::new(tokenizer.vocab_size(), 16, 2, 2, 32, 16),
        &evaluation_device,
    )
    .unwrap();
    assert!(matches!(
        LanguageModelEvaluator::from_checkpoint(mismatched, EvaluationConfig::new(2), &directory)
            .unwrap_err(),
        MjBurnError::InvalidConfig(_)
    ));

    std::fs::remove_dir_all(directory).unwrap();
}

#[test]
fn evaluates_tamil_and_english_held_out_documents() {
    let device = cpu_training_device();
    device.seed(47);
    let training_texts = [
        "தமிழ் மொழி அழகானது.",
        "Tamil is a beautiful language.",
        "நான் தமிழ் மற்றும் ஆங்கிலம் கற்பேன்.",
        "MiniJarvis learns from local text.",
        "இது ஒரு சிறிய சோதனை.",
        "Local training stays offline.",
    ];
    let tamil_texts = [
        "வணக்கம் உலகம். இது புதிய வாக்கியம்.",
        "தமிழ் ஆங்கிலம் கலந்த உரை இங்கே உள்ளது.",
    ];
    let english_texts = [
        "The held-out sentence contains fresh words.",
        "Offline evaluation checks next-token prediction.",
    ];
    let mixed_texts = [
        "இது mixed language held-out text.",
        "Tamil and தமிழ் appear together here.",
    ];
    let tokenizer = Tokenizer::build_from_texts(training_texts);
    let training = dataset_from_texts(&tokenizer, &training_texts, 0.0, "train");
    let tamil = dataset_from_texts(&tokenizer, &tamil_texts, 1.0, "tamil");
    let english = dataset_from_texts(&tokenizer, &english_texts, 1.0, "english");
    let mixed = dataset_from_texts(&tokenizer, &mixed_texts, 1.0, "mixed");
    assert!(validate_disjoint_documents(&training, &tamil).is_ok());
    assert!(validate_disjoint_documents(&training, &english).is_ok());
    assert!(validate_disjoint_documents(&training, &mixed).is_ok());
    let leaked = dataset_from_texts(&tokenizer, &training_texts[..1], 1.0, "train");
    assert!(validate_disjoint_documents(&training, &leaked).is_err());

    let config = TransformerConfig::new(tokenizer.vocab_size(), 32, 2, 2, 64, 16).with_dropout(0.0);
    let model = Transformer::new(config, &device).unwrap();
    let mut trainer = LanguageModelTrainer::new(model, training_config(2)).unwrap();
    trainer.fit_dataset(&training).unwrap();

    let evaluator = LanguageModelEvaluator::with_tokenizer(
        trainer.into_model(),
        &tokenizer,
        EvaluationConfig::new(2),
    )
    .unwrap();
    let tamil_report = evaluator.evaluate_dataset(&tamil).unwrap();
    let english_report = evaluator.evaluate_dataset(&english).unwrap();
    let mixed_report = evaluator.evaluate_dataset(&mixed).unwrap();
    let combined = evaluator
        .evaluate_batches(&tamil.validation_batches(2).unwrap())
        .unwrap();

    assert!(tamil_report.tokens > 0);
    assert!(english_report.tokens > 0);
    assert!(mixed_report.tokens > 0);
    assert!(tamil_report.mean_loss.is_finite());
    assert!(english_report.mean_loss.is_finite());
    assert!(mixed_report.mean_loss.is_finite());
    assert_eq!(combined.tokens, tamil_report.tokens);
    assert!((0.0..=1.0).contains(&tamil_report.token_accuracy));
    assert!((0.0..=1.0).contains(&english_report.token_accuracy));
    assert!((0.0..=1.0).contains(&mixed_report.token_accuracy));
    assert_eq!(
        compare_evaluation_reports(&[tamil_report, english_report]).len(),
        1
    );
}

#[test]
fn evaluation_reports_are_deterministic_and_comparable() {
    let device = cpu_training_device();
    device.seed(53);
    let tokenizer = Tokenizer::build_from_texts(["abcdefgh"]);
    let model = Transformer::new(
        TransformerConfig::new(tokenizer.vocab_size(), 32, 2, 2, 64, 16).with_dropout(0.5),
        &device,
    )
    .unwrap();
    let evaluator = LanguageModelEvaluator::with_tokenizer(
        model,
        &tokenizer,
        EvaluationConfig::new(2).with_split(DatasetSplit::Train),
    )
    .unwrap();
    let dataset = dataset_from_texts(
        &tokenizer,
        &["abcdefghabcdefgh", "hgfedcbahgfedcba"],
        0.0,
        "deterministic",
    );

    let first = evaluator.evaluate_dataset(&dataset).unwrap();
    let second = evaluator.evaluate_dataset(&dataset).unwrap();
    let comparisons = compare_evaluation_reports(&[first.clone(), second.clone(), first.clone()]);

    assert_eq!(first, second);
    assert_eq!(comparisons.len(), 2);
    assert_eq!(comparisons[0].loss_delta, 0.0);
    assert_eq!(comparisons[0].token_accuracy_delta, 0.0);
    assert_eq!(comparisons[1].perplexity_delta, Some(0.0));
}

fn temp_checkpoint_dir() -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    std::env::temp_dir().join(format!(
        "mj-burn-eval-checkpoint-{}-{nanos}",
        std::process::id()
    ))
}
