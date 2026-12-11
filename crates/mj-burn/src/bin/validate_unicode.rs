mod common;
use common::{CliResult, Options};
use mj_burn::{device_for_kind, GenerationConfig, LanguageModelInference};
use mj_tokenizer::ByteBpeTokenizer;
use serde_json::json;
use std::fs::File;

const PROMPTS: [&str; 6] = [
    "வணக்கம்",
    "தமிழ்",
    "நீங்கள் எப்படி இருக்கிறீர்கள்?",
    "Hello MiniJarvis",
    "வணக்கம் MiniJarvis",
    "தமிழ் and English",
];

fn raw_bytes(bpe: &ByteBpeTokenizer, ids: &[u32]) -> CliResult<Vec<u8>> {
    let special = bpe.special_tokens();
    let mut bytes = Vec::new();
    for &id in ids {
        if [special.pad(), special.bos(), special.eos()].contains(&id) {
            continue;
        }
        if id == special.unk() {
            bytes.extend_from_slice("�".as_bytes());
        } else {
            bytes.extend_from_slice(bpe.token_bytes(id).ok_or("missing BPE token bytes")?);
        }
    }
    Ok(bytes)
}

fn run(args: Vec<String>) -> CliResult<()> {
    let options = Options::parse(args, &["--checkpoint", "--output", "--max-new-tokens"], &[])?;
    let device = device_for_kind(options.backend()?)?;
    let inference =
        LanguageModelInference::load_on_device(options.required("--checkpoint")?, &device)?;
    let bpe = inference
        .tokenizer()
        .as_byte_bpe()
        .ok_or("byte validation needs a BPE artifact")?;
    let max_tokens = options.optional("--max-new-tokens")?.unwrap_or(1);
    if max_tokens == 0 {
        return Err("max-new-tokens must be positive".into());
    }
    let mut rows = Vec::new();
    for prompt in PROMPTS {
        if bpe.decode(&bpe.encode(prompt))? != prompt {
            return Err("prompt round trip failed".into());
        }
        let generated = inference.generate(prompt, &GenerationConfig::new(max_tokens))?;
        let bytes = raw_bytes(bpe, &generated.generated_token_ids)?;
        if String::from_utf8_lossy(&bytes) != generated.generated_text {
            return Err("byte inspection disagrees with inference decoding".into());
        }
        let mut margins = Vec::new();
        let mut prefix = generated.prompt_token_ids.clone();
        for &selected in &generated.generated_token_ids {
            let logits = inference.next_token_logits(&prefix)?;
            if !logits.iter().all(|value| value.is_finite()) {
                return Err("non-finite logit".into());
            }
            let winner = logits[selected as usize];
            let runner_up = logits
                .iter()
                .enumerate()
                .filter(|(i, _)| *i != selected as usize)
                .map(|(_, x)| *x)
                .reduce(f32::max)
                .ok_or("vocabulary too small")?;
            margins.push(winner - runner_up);
            prefix.push(selected);
        }
        rows.push(json!({"prompt": prompt, "prompt_ids": generated.prompt_token_ids,
            "generated_ids": generated.generated_token_ids, "bytes": bytes,
            "valid_utf8": std::str::from_utf8(&bytes).is_ok(), "decoded": generated.generated_text,
            "replacement_count": generated.generated_text.matches('�').count(),
            "unk_count": generated.generated_token_ids.iter().filter(|id| **id == bpe.special_tokens().unk()).count(),
            "actual_tokens": generated.stats.generated_tokens, "top_margins": margins,
            "termination": if generated.stats.stopped_on_eos {"eos"} else {"token_limit"}}));
    }
    serde_json::to_writer_pretty(
        File::create_new(options.required("--output")?)?,
        &json!({"schema_version":1,"device":format!("{device:?}"), "max_new_tokens":max_tokens,
        "stop_on_eos":true,"rows":rows,"status":"PASS"}),
    )?;
    Ok(())
}

fn main() -> std::process::ExitCode {
    common::entry("validate_unicode --checkpoint DIR --output FILE [--backend cpu|cuda] [--gpu-index N] [--max-new-tokens N]", run)
}

#[cfg(test)]
mod tests {
    use super::*;
    use mj_tokenizer::{ByteBpeConfig, TokenizerArtifact};

    #[test]
    fn serialized_byte_tokenizer_preserves_raw_unicode_and_invalid_sequences() {
        let bpe = ByteBpeTokenizer::new(ByteBpeConfig::new(), vec![]).unwrap();
        let saved = TokenizerArtifact::from_byte_bpe(&bpe).to_bytes();
        let restored = TokenizerArtifact::from_bytes(&saved)
            .unwrap()
            .to_tokenizer()
            .unwrap();
        let bpe = restored.as_byte_bpe().unwrap();
        for text in PROMPTS {
            let ids = bpe.encode(text);
            assert_eq!(raw_bytes(bpe, &ids).unwrap(), text.as_bytes());
            assert_eq!(bpe.decode(&ids).unwrap(), text);
        }
        for bytes in [vec![0xe0, 0xae], vec![0xff]] {
            let ids: Vec<_> = bytes
                .iter()
                .map(|byte| {
                    (0..bpe.vocab_size() as u32)
                        .find(|&id| bpe.token_bytes(id) == Some(std::slice::from_ref(byte)))
                        .unwrap()
                })
                .collect();
            assert_eq!(raw_bytes(bpe, &ids).unwrap(), bytes);
            assert!(bpe.decode(&ids).is_err());
            assert_eq!(String::from_utf8_lossy(&bytes), "�");
        }
    }
}
