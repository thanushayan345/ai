use std::path::PathBuf;

use mj_dataset::{
    BenchmarkConfig, CleaningConfig, Corpus, CorpusBenchmark, CorpusConfig, LoaderConfig,
    SplitConfig, TextDocument,
};

const DEMO_TAMIL: &[&str] = &[
    "தமிழ் மொழி அழகானது.",
    "வணக்கம் உலகம்!",
    "இன்று நாம் உள்ளூர் கணினியில் பயிற்சி செய்கிறோம்.",
    "தமிழ் எழுத்துகள் மற்றும் சொற்கள் பாதுகாக்கப்படுகின்றன.",
    "சிறிய கணினியில் ஆஃப்லைனில் இயங்க வேண்டும்.",
];

const DEMO_ENGLISH: &[&str] = &[
    "MiniJarvis runs locally on a small offline CPU.",
    "The corpus stays on the device and never leaves it.",
    "Tamil and English sentences share one document.",
    "Numbers 2026, punctuation !?., and whitespace are preserved.",
    "A combining mark should remain attached to its base letter.",
    "Line one\nline two\ttabbed end.",
];

struct Options {
    corpus: Option<PathBuf>,
    report: PathBuf,
    validation_fraction: f64,
    seed: u64,
    sequence_length: usize,
    stride: usize,
    bpe_vocab: usize,
    min_pair_frequency: usize,
    jsonl_field: String,
    cleaning: CleaningConfig,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            corpus: None,
            report: PathBuf::from("corpus-benchmark-report.json"),
            validation_fraction: 0.1,
            seed: 42,
            sequence_length: 8,
            stride: 4,
            bpe_vocab: 512,
            min_pair_frequency: 2,
            jsonl_field: "text".to_string(),
            cleaning: CleaningConfig::preserve(),
        }
    }
}

fn main() {
    if let Err(error) = run() {
        eprintln!("corpus-tokenizer-benchmark: {error}");
        std::process::exit(1);
    }
}

fn run() -> Result<(), String> {
    let options = parse_args()?;
    let corpus_config = CorpusConfig::new()
        .with_loader(LoaderConfig::new(options.jsonl_field.clone()))
        .with_cleaning(options.cleaning)
        .with_split(SplitConfig::new(options.validation_fraction, options.seed));

    let demonstration_only = options.corpus.is_none();
    let (corpus, corpus_label) = if let Some(path) = &options.corpus {
        (
            Corpus::from_directory(path, corpus_config).map_err(|error| error.to_string())?,
            path.display().to_string(),
        )
    } else {
        (
            Corpus::from_documents(demo_documents(), corpus_config)
                .map_err(|error| error.to_string())?,
            "built-in-demonstration-corpus".to_string(),
        )
    };

    for issue in corpus.issues().iter().take(20) {
        eprintln!(
            "corpus warning [{}] {}{}: {}",
            issue.kind.as_str(),
            issue.path.display(),
            issue
                .line
                .map(|line| format!(" line {line}"))
                .unwrap_or_default(),
            issue.message
        );
    }
    if corpus.issues().len() > 20 {
        eprintln!(
            "corpus warning: {} additional issues omitted from stderr; see JSON report",
            corpus.issues().len() - 20
        );
    }

    let benchmark_config = BenchmarkConfig::new(options.sequence_length, options.stride)
        .with_bpe_target_vocab_size(options.bpe_vocab)
        .with_bpe_min_pair_frequency(options.min_pair_frequency);
    let report = CorpusBenchmark::run(&corpus, benchmark_config, corpus_label, demonstration_only)
        .map_err(|error| error.to_string())?;

    if !report.train_validation_document_ids_disjoint {
        return Err("train and validation document ids overlap".to_string());
    }
    if !report.duplicate_groups_kept_together {
        return Err("a duplicate group crossed the train/validation boundary".to_string());
    }

    report
        .write_json(&options.report)
        .map_err(|error| error.to_string())?;

    println!("Corpus tokenizer benchmark");
    if report.demonstration_only {
        println!("DEMONSTRATION CORPUS ONLY: these metrics are not a real-world benchmark.");
    } else {
        println!("Corpus: {}", report.corpus_label);
    }
    println!(
        "split: validation_fraction={} seed={} | sequence_length={} stride={}",
        report.split.validation_fraction,
        report.split.seed,
        report.config.sequence_length,
        report.config.stride
    );
    println!(
        "BPE config: target_vocab_size={} min_pair_frequency={}",
        report.config.bpe_target_vocab_size, report.config.bpe_min_pair_frequency
    );
    println!();

    let audit = &report.corpus;
    println!(
        "corpus: files={} source_docs={} prepared_docs={} train/validation={}/{}",
        audit.input_files,
        audit.source_documents,
        audit.documents,
        report.split.train_documents,
        report.split.validation_documents
    );
    println!(
        "utf8 bytes: original={} cleaned={} train={} validation={}",
        audit.original_utf8_bytes,
        audit.cleaned_utf8_bytes,
        report.split.train_utf8_bytes,
        report.split.validation_utf8_bytes
    );
    println!(
        "empty={} whitespace_only={} duplicate_groups={} duplicate_docs={} invalid_records={}",
        audit.empty_documents,
        audit.whitespace_only_documents,
        audit.duplicate_groups,
        audit.duplicate_documents,
        audit.invalid_records
    );
    println!(
        "duplicate leakage: naive_groups_crossing={} final_docs_crossing={}",
        audit.duplicate_groups_spanning_naive_split, audit.duplicate_documents_crossing_final_split
    );
    println!(
        "unicode: tamil={} latin={} digits={} punctuation={} whitespace={} other={} mixed_tamil_latin_docs={}",
        audit.tamil_codepoints,
        audit.latin_codepoints,
        audit.digit_codepoints,
        audit.punctuation_codepoints,
        audit.whitespace_codepoints,
        audit.other_codepoints,
        audit.mixed_tamil_latin_documents
    );
    println!(
        "document chars: avg={:.2} min={} median={:.2} max={} p90={} p99={}",
        audit.lengths.average,
        audit.lengths.min,
        audit.lengths.median,
        audit.lengths.max,
        audit.lengths.p90,
        audit.lengths.p99
    );
    println!();

    println!("{:<36} {:>16} {:>16}", "metric", "character", "byte_bpe");
    print_pair(
        "vocabulary size",
        report.character.vocab_size.to_string(),
        report.byte_bpe.vocab_size.to_string(),
    );
    print_pair(
        "BPE merges",
        "n/a".to_string(),
        report
            .byte_bpe
            .merge_count
            .map(|count| count.to_string())
            .unwrap_or_else(|| "n/a".to_string()),
    );
    print_pair(
        "tokenizer training time (s)",
        format!("{:.6}", report.character.training_time_seconds),
        format!("{:.6}", report.byte_bpe.training_time_seconds),
    );
    print_pair(
        "dataset construction time (s)",
        format!("{:.6}", report.character.dataset_construction_time_seconds),
        format!("{:.6}", report.byte_bpe.dataset_construction_time_seconds),
    );
    print_pair(
        "train / validation tokens",
        format!(
            "{} / {}",
            report.character.train_tokens, report.character.validation_tokens
        ),
        format!(
            "{} / {}",
            report.byte_bpe.train_tokens, report.byte_bpe.validation_tokens
        ),
    );
    print_pair(
        "total tokens",
        report.character.tokens.to_string(),
        report.byte_bpe.tokens.to_string(),
    );
    print_pair(
        "average tokens/document",
        format!("{:.2}", report.character.average_tokens_per_document),
        format!("{:.2}", report.byte_bpe.average_tokens_per_document),
    );
    print_pair(
        "median tokens/document",
        format!("{:.2}", report.character.token_lengths.median),
        format!("{:.2}", report.byte_bpe.token_lengths.median),
    );
    print_pair(
        "p90 tokens/document",
        report.character.token_lengths.p90.to_string(),
        report.byte_bpe.token_lengths.p90.to_string(),
    );
    print_pair(
        "p99 tokens/document",
        report.character.token_lengths.p99.to_string(),
        report.byte_bpe.token_lengths.p99.to_string(),
    );
    print_pair(
        "train / validation samples",
        format!(
            "{} / {}",
            report.character.train_samples, report.character.validation_samples
        ),
        format!(
            "{} / {}",
            report.byte_bpe.train_samples, report.byte_bpe.validation_samples
        ),
    );
    println!();
    println!(
        "compression ratio (character tokens / BPE tokens): {:.3}",
        report.comparison.character_to_bpe_token_ratio
    );
    println!(
        "BPE token reduction fraction: {:.3}",
        report.comparison.bpe_token_reduction_fraction
    );
    println!(
        "UTF-8 bytes/token: character={:.3} BPE={:.3}",
        report.comparison.utf8_bytes_per_character_token,
        report.comparison.utf8_bytes_per_bpe_token
    );
    println!(
        "peak RSS (VmHWM): {}",
        report
            .peak_rss_kb
            .map(|value| format!("{value} KB"))
            .unwrap_or_else(|| "not available".to_string())
    );
    println!("tokenized samples held in memory: yes (dataset construction stores them in Vecs)");
    println!(
        "engine keeps source text and cleaned prepared text in memory; it does not write tokenized samples to disk"
    );
    println!(
        "report: {} (format {} v{})",
        options.report.display(),
        mj_dataset::BENCHMARK_REPORT_FORMAT,
        mj_dataset::BENCHMARK_REPORT_VERSION
    );
    println!();
    println!(
        "Token counts measure compression only; this phase does not train or evaluate a language model."
    );

    Ok(())
}

fn print_pair(label: &str, character: String, bpe: String) {
    println!("{label:<36} {character:>16} {bpe:>16}");
}

fn demo_documents() -> Vec<TextDocument> {
    let mut documents = Vec::new();
    let mut previous = None;
    for index in 0..80 {
        let text = if index == 9 {
            String::new()
        } else if index == 10 {
            "   \t\n".to_string()
        } else if index > 0 && index % 19 == 18 {
            previous.clone().unwrap_or_default()
        } else {
            let tamil = DEMO_TAMIL[index % DEMO_TAMIL.len()];
            let english = DEMO_ENGLISH[index % DEMO_ENGLISH.len()];
            format!(
                "{tamil} {english} Demonstration document {index} keeps Tamil, English, numbers 2026, and punctuation together while MiniJarvis prepares local text."
            )
        };
        previous = Some(text.clone());
        documents.push(TextDocument::new(
            format!("demo-{index:03}"),
            "memory://built-in-demonstration-corpus",
            index + 1,
            text,
        ));
    }
    documents
}

fn parse_args() -> Result<Options, String> {
    let mut options = Options::default();
    let mut arguments = std::env::args().skip(1);

    while let Some(argument) = arguments.next() {
        match argument.as_str() {
            "--corpus" => {
                options.corpus = Some(PathBuf::from(next_value(&mut arguments, "--corpus")?))
            }
            "--report" => options.report = PathBuf::from(next_value(&mut arguments, "--report")?),
            "--validation-fraction" => {
                options.validation_fraction = parse_value(
                    &next_value(&mut arguments, "--validation-fraction")?,
                    "--validation-fraction",
                )?
            }
            "--seed" => {
                options.seed = parse_value(&next_value(&mut arguments, "--seed")?, "--seed")?
            }
            "--sequence-length" => {
                options.sequence_length = parse_value(
                    &next_value(&mut arguments, "--sequence-length")?,
                    "--sequence-length",
                )?
            }
            "--stride" => {
                options.stride = parse_value(&next_value(&mut arguments, "--stride")?, "--stride")?
            }
            "--bpe-vocab" => {
                options.bpe_vocab =
                    parse_value(&next_value(&mut arguments, "--bpe-vocab")?, "--bpe-vocab")?
            }
            "--min-pair-frequency" => {
                options.min_pair_frequency = parse_value(
                    &next_value(&mut arguments, "--min-pair-frequency")?,
                    "--min-pair-frequency",
                )?
            }
            "--jsonl-field" => options.jsonl_field = next_value(&mut arguments, "--jsonl-field")?,
            "--cleaning" => {
                let value = next_value(&mut arguments, "--cleaning")?;
                options.cleaning = match value.as_str() {
                    "preserve" => CleaningConfig::preserve(),
                    "normalize" => CleaningConfig::normalize_whitespace(),
                    _ => {
                        return Err(format!(
                            "--cleaning must be preserve or normalize, got {value:?}"
                        ));
                    }
                };
            }
            "--help" | "-h" => {
                print_usage();
                std::process::exit(0);
            }
            _ => return Err(format!("unknown argument {argument:?}; use --help")),
        }
    }

    Ok(options)
}

fn next_value(arguments: &mut impl Iterator<Item = String>, flag: &str) -> Result<String, String> {
    arguments
        .next()
        .ok_or_else(|| format!("{flag} requires a value"))
}

fn parse_value<T: std::str::FromStr>(value: &str, flag: &str) -> Result<T, String> {
    value
        .parse::<T>()
        .map_err(|_| format!("invalid value for {flag}: {value:?}"))
}

fn print_usage() {
    println!(
        "Usage: corpus-tokenizer-benchmark [OPTIONS]\n\
         \n\
         Options:\n\
           --corpus <DIR>                 Local corpus directory (omit for demo)\n\
           --report <FILE>                JSON report path [corpus-benchmark-report.json]\n\
           --validation-fraction <FLOAT>  Validation fraction [0.1]\n\
           --seed <UINT>                  Split seed [42]\n\
           --sequence-length <UINT>       Sample input length [8]\n\
           --stride <UINT>                Window stride [4]\n\
           --bpe-vocab <UINT>             BPE target vocabulary [512]\n\
           --min-pair-frequency <UINT>    BPE minimum pair frequency [2]\n\
           --jsonl-field <FIELD>          JSONL text field [text]\n\
           --cleaning <preserve|normalize> Cleaning mode [preserve]\n\
           --help                        Show this help"
    );
}
