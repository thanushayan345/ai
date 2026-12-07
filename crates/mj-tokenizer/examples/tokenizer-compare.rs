use mj_tokenizer::{BpeTrainConfig, ByteBpeTokenizer, Tokenizer};

const CORPUS: &[&str] = &[
    "தமிழ் மொழி அழகானது.",
    "வணக்கம், உலகம்!",
    "MiniJarvis is a local Tamil-English assistant.",
    "It learns from local text without cloud services.",
    "தமிழ் and English can be mixed in one sentence.",
    "Numbers 2026, punctuation !?., and whitespace are preserved.",
    "கோபு\u{0307} shows a Tamil combining mark.",
    "Line one\nline two\ttabbed end.",
];

struct Case {
    name: &'static str,
    text: &'static str,
}

const CASES: &[Case] = &[
    Case {
        name: "Tamil",
        text: "தமிழ் மொழி அழகானது.",
    },
    Case {
        name: "English",
        text: "MiniJarvis is a local Tamil-English assistant.",
    },
    Case {
        name: "Mixed",
        text: "தமிழ் and English can be mixed in one sentence.",
    },
    Case {
        name: "Numbers/punctuation",
        text: "Numbers 2026, punctuation !?., and whitespace are preserved.",
    },
    Case {
        name: "Combining mark",
        text: "கோபு\u{0307} shows a Tamil combining mark.",
    },
    Case {
        name: "Whitespace/control",
        text: "Line one\nline two\ttabbed end.",
    },
];

fn main() {
    let char_tokenizer = Tokenizer::build_from_texts(CORPUS.iter().copied());
    let bpe_tokenizer = ByteBpeTokenizer::train(
        CORPUS.iter().copied(),
        BpeTrainConfig::new(384).with_min_pair_frequency(2),
    )
    .expect("train byte-level BPE tokenizer");

    println!("Tokenizer comparison on the same Tamil + English corpus");
    println!(
        "character vocab: {} | BPE vocab: {} | BPE merges: {}",
        char_tokenizer.vocab_size(),
        bpe_tokenizer.vocab_size(),
        bpe_tokenizer.merges().len()
    );
    println!();
    println!(
        "{:<22} {:>11} {:>11} {:>10} {:>11}",
        "case", "UTF-8 bytes", "char tokens", "BPE tokens", "bytes/BPE"
    );

    let mut total_bytes = 0usize;
    let mut total_char = 0usize;
    let mut total_bpe = 0usize;

    for case in CASES {
        let char_ids = char_tokenizer.encode(case.text);
        let bpe_ids = bpe_tokenizer.encode(case.text);

        assert_eq!(
            char_tokenizer
                .decode(&char_ids)
                .expect("decode character tokens"),
            case.text,
            "character round-trip failed for {}",
            case.name
        );
        assert_eq!(
            bpe_tokenizer.decode(&bpe_ids).expect("decode BPE tokens"),
            case.text,
            "BPE round-trip failed for {}",
            case.name
        );

        let bytes = case.text.len();
        let ratio = bytes as f64 / bpe_ids.len() as f64;
        total_bytes += bytes;
        total_char += char_ids.len();
        total_bpe += bpe_ids.len();

        println!(
            "{:<22} {:>11} {:>11} {:>10} {:>11.3}",
            case.name,
            bytes,
            char_ids.len(),
            bpe_ids.len(),
            ratio
        );
    }

    println!();
    println!(
        "total UTF-8 bytes: {total_bytes} | char tokens: {total_char} | BPE tokens: {total_bpe}"
    );
    println!(
        "character/BPE token ratio: {:.3} | UTF-8 bytes per BPE token: {:.3}",
        total_char as f64 / total_bpe as f64,
        total_bytes as f64 / total_bpe as f64
    );
    println!("round-trip: exact for every case");
    println!("note: fewer tokens is not by itself evidence of better language quality");
}
