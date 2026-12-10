use std::cmp::Ordering;
use std::path::Path;
use std::time::Instant;

use burn::prelude::*;
use mj_tokenizer::{ByteBpeTokenizer, LoadedTokenizer, MjTokenizerError};
use tracing::debug;

use crate::cpu_device;
use crate::error::{MjBurnError, Result};
use crate::lm_training::{
    load_language_model_checkpoint_with_tokenizer, read_language_model_checkpoint_metadata,
};
use crate::tokenizer::{LanguageModelTokenizer, TokenizerIdentity};
use crate::transformer::Transformer;

/// Token selection strategy for autoregressive generation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum SamplingStrategy {
    /// Always select the token with the highest logit (ties broken by lowest ID).
    Greedy,
    /// Scale logits by `1.0 / temperature` and sample from the resulting distribution.
    Temperature { temperature: f64 },
    /// Restrict sampling to the `k` highest-logit tokens scaled by `temperature`.
    TopK { k: usize, temperature: f64 },
}

impl SamplingStrategy {
    pub fn validate(&self) -> Result<()> {
        match *self {
            Self::Greedy => Ok(()),
            Self::Temperature { temperature } => validate_temperature(temperature),
            Self::TopK { k, temperature } => {
                if k == 0 {
                    return Err(MjBurnError::InvalidConfig(
                        "top_k must be greater than zero".into(),
                    ));
                }
                validate_temperature(temperature)
            }
        }
    }
}

fn validate_temperature(temperature: f64) -> Result<()> {
    if !temperature.is_finite() || temperature <= 0.0 {
        return Err(MjBurnError::InvalidConfig(format!(
            "temperature must be finite and greater than zero, got {temperature}"
        )));
    }
    Ok(())
}

/// Validated configuration for autoregressive text generation.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GenerationConfig {
    pub max_new_tokens: usize,
    pub sampling: SamplingStrategy,
    pub stop_on_eos: bool,
    pub seed: u64,
    pub add_bos: Option<bool>,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self::new(32)
    }
}

impl GenerationConfig {
    pub const fn new(max_new_tokens: usize) -> Self {
        Self {
            max_new_tokens,
            sampling: SamplingStrategy::Greedy,
            stop_on_eos: true,
            seed: 42,
            add_bos: None,
        }
    }

    pub const fn with_sampling(mut self, sampling: SamplingStrategy) -> Self {
        self.sampling = sampling;
        self
    }

    pub const fn with_greedy(mut self) -> Self {
        self.sampling = SamplingStrategy::Greedy;
        self
    }

    pub const fn with_temperature(mut self, temperature: f64) -> Self {
        self.sampling = SamplingStrategy::Temperature { temperature };
        self
    }

    pub const fn with_top_k(mut self, k: usize, temperature: f64) -> Self {
        self.sampling = SamplingStrategy::TopK { k, temperature };
        self
    }

    pub const fn with_stop_on_eos(mut self, stop_on_eos: bool) -> Self {
        self.stop_on_eos = stop_on_eos;
        self
    }

    pub const fn with_seed(mut self, seed: u64) -> Self {
        self.seed = seed;
        self
    }

    pub const fn with_add_bos(mut self, add_bos: bool) -> Self {
        self.add_bos = Some(add_bos);
        self
    }

    pub fn validate(&self) -> Result<()> {
        self.sampling.validate()
    }
}

/// Timing and token-count metrics for a single generation call.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct GenerationStats {
    pub prompt_tokens: usize,
    pub generated_tokens: usize,
    pub total_tokens: usize,
    pub stopped_on_eos: bool,
    pub prompt_encoding_seconds: f64,
    pub forward_seconds: f64,
    pub total_seconds: f64,
    pub tokens_per_second: f64,
}

/// Result returned by [`LanguageModelInference::generate`].
#[derive(Clone, Debug, PartialEq)]
pub struct GenerationOutput {
    pub prompt: String,
    pub generated_text: String,
    pub prompt_token_ids: Vec<u32>,
    pub generated_token_ids: Vec<u32>,
    pub all_token_ids: Vec<u32>,
    pub stats: GenerationStats,
}

/// Autoregressive inference engine backed by a validated checkpoint.
#[derive(Clone, Debug)]
pub struct LanguageModelInference {
    model: Transformer,
    tokenizer: LoadedTokenizer,
    identity: TokenizerIdentity,
}

impl LanguageModelInference {
    /// Loads a v2 checkpoint directory, reconstructs and verifies its
    /// tokenizer artifact, and loads the Transformer weights in inference mode.
    pub fn load(checkpoint_dir: impl AsRef<Path>) -> Result<Self> {
        Self::load_on_device(checkpoint_dir, &cpu_device())
    }

    /// Loads and validates a checkpoint on the caller's inference device.
    pub fn load_on_device(checkpoint_dir: impl AsRef<Path>, device: &Device) -> Result<Self> {
        let checkpoint_dir = checkpoint_dir.as_ref();
        let metadata = read_language_model_checkpoint_metadata(checkpoint_dir)?;
        let model = Transformer::new(metadata.model, &device.clone().without_autodiff())?;
        let (model, tokenizer) =
            load_language_model_checkpoint_with_tokenizer(model, checkpoint_dir)?;
        Self::from_parts(model, tokenizer)
    }

    /// Wraps an existing [`Transformer`] and [`LoadedTokenizer`] in inference mode
    /// (`valid()`, dropout disabled).
    pub fn from_parts(model: Transformer, tokenizer: LoadedTokenizer) -> Result<Self> {
        if tokenizer.vocab_size() != model.vocab_size() {
            return Err(MjBurnError::InvalidConfig(format!(
                "tokenizer vocabulary size {} does not match model vocabulary size {}",
                tokenizer.vocab_size(),
                model.vocab_size()
            )));
        }
        let identity = TokenizerIdentity::of(&tokenizer);
        Ok(Self {
            model: model.valid(),
            tokenizer,
            identity,
        })
    }

    pub fn model(&self) -> &Transformer {
        &self.model
    }

    pub fn tokenizer(&self) -> &LoadedTokenizer {
        &self.tokenizer
    }

    pub fn identity(&self) -> TokenizerIdentity {
        self.identity
    }

    pub fn vocab_size(&self) -> usize {
        self.model.vocab_size()
    }

    pub fn max_seq_len(&self) -> usize {
        self.model.max_seq_len()
    }

    /// Encodes `prompt` into validated token IDs within the model context window.
    ///
    /// Never appends EOS to the prompt. If `prompt` encodes to an empty sequence,
    /// prepends the tokenizer's BOS token so the Transformer receives at least one
    /// input token.
    pub fn encode_prompt(&self, prompt: &str, add_bos: Option<bool>) -> Result<Vec<u32>> {
        let use_bos = add_bos.unwrap_or_else(|| self.tokenizer.add_bos());
        let mut ids = self
            .tokenizer
            .encode_with_boundaries(prompt, use_bos, false);
        if ids.is_empty() {
            ids.push(self.tokenizer.special_tokens().bos());
        }
        self.validate_token_ids(&ids)?;
        Ok(ids)
    }

    /// Runs a single inference forward pass and returns the final-position logits.
    pub fn next_token_logits(&self, token_ids: &[u32]) -> Result<Vec<f32>> {
        self.validate_token_ids(token_ids)?;

        let device =
            self.model.devices().into_iter().next().ok_or_else(|| {
                MjBurnError::InvalidConfig("inference model has no device".into())
            })?;
        let seq_len = token_ids.len();
        let data: Vec<i64> = token_ids.iter().map(|&id| i64::from(id)).collect();
        let input = Tensor::<1, Int>::from_ints(data.as_slice(), &device).reshape([1, seq_len]);

        let logits = self.model.forward(input)?;
        let [batch, out_seq, vocab] = logits.dims();
        if batch != 1 || out_seq != seq_len || vocab != self.model.vocab_size() {
            return Err(MjBurnError::ShapeMismatch {
                context: "inference logits",
                expected: vec![1, seq_len, self.model.vocab_size()],
                actual: vec![batch, out_seq, vocab],
            });
        }

        let last_logits = logits
            .narrow(1, seq_len - 1, 1)
            .reshape([vocab])
            .into_data()
            .try_to_vec::<f32>()
            .map_err(|err| MjBurnError::TensorData(err.to_string()))?;

        if last_logits.iter().any(|value| !value.is_finite()) {
            return Err(MjBurnError::NonFinite {
                context: "next-token logits",
            });
        }

        Ok(last_logits)
    }

    /// Encodes `prompt` and predicts a single next token ID according to `config`.
    pub fn predict_next_token(&self, prompt: &str, config: &GenerationConfig) -> Result<u32> {
        config.validate()?;
        let prompt_ids = self.encode_prompt(prompt, config.add_bos)?;
        let logits = self.next_token_logits(&prompt_ids)?;
        let mut rng = DeterministicRng::new(config.seed);
        select_next_token(&logits, config.sampling, &mut rng)
    }

    /// Runs autoregressive text generation starting from `prompt`.
    pub fn generate(&self, prompt: &str, config: &GenerationConfig) -> Result<GenerationOutput> {
        config.validate()?;
        let total_start = Instant::now();

        let encode_start = Instant::now();
        let prompt_token_ids = self.encode_prompt(prompt, config.add_bos)?;
        let prompt_encoding_seconds = encode_start.elapsed().as_secs_f64();

        let requested_total = prompt_token_ids
            .len()
            .checked_add(config.max_new_tokens)
            .ok_or(MjBurnError::ContextLengthExceeded {
                requested: usize::MAX,
                max: self.max_seq_len(),
            })?;
        if requested_total > self.max_seq_len() {
            return Err(MjBurnError::ContextLengthExceeded {
                requested: requested_total,
                max: self.max_seq_len(),
            });
        }

        let eos_id = self.tokenizer.special_tokens().eos();
        let mut all_token_ids = Vec::with_capacity(requested_total);
        all_token_ids.extend_from_slice(&prompt_token_ids);
        let mut generated_token_ids = Vec::with_capacity(config.max_new_tokens);
        let mut rng = DeterministicRng::new(config.seed);
        let mut stopped_on_eos = false;
        let mut forward_seconds = 0.0;

        for _ in 0..config.max_new_tokens {
            let step_start = Instant::now();
            let logits = self.next_token_logits(&all_token_ids)?;
            forward_seconds += step_start.elapsed().as_secs_f64();

            let next_token = select_next_token(&logits, config.sampling, &mut rng)?;
            if config.stop_on_eos && next_token == eos_id {
                stopped_on_eos = true;
                break;
            }

            generated_token_ids.push(next_token);
            all_token_ids.push(next_token);
        }

        let generated_text = decode_generated_tokens(&self.tokenizer, &generated_token_ids)?;
        let total_seconds = total_start.elapsed().as_secs_f64();
        let generated_tokens = generated_token_ids.len();
        let tokens_per_second = if total_seconds > 0.0 {
            generated_tokens as f64 / total_seconds
        } else {
            0.0
        };

        debug!(
            prompt_tokens = prompt_token_ids.len(),
            generated_tokens, stopped_on_eos, total_seconds, "autoregressive generation complete"
        );

        Ok(GenerationOutput {
            prompt: prompt.to_string(),
            generated_text,
            prompt_token_ids: prompt_token_ids.clone(),
            generated_token_ids,
            all_token_ids,
            stats: GenerationStats {
                prompt_tokens: prompt_token_ids.len(),
                generated_tokens,
                total_tokens: prompt_token_ids.len() + generated_tokens,
                stopped_on_eos,
                prompt_encoding_seconds,
                forward_seconds,
                total_seconds,
                tokens_per_second,
            },
        })
    }

    fn validate_token_ids(&self, token_ids: &[u32]) -> Result<()> {
        if token_ids.is_empty() {
            return Err(MjBurnError::EmptyTensor {
                context: "inference token sequence",
            });
        }
        if token_ids.len() > self.max_seq_len() {
            return Err(MjBurnError::ContextLengthExceeded {
                requested: token_ids.len(),
                max: self.max_seq_len(),
            });
        }
        let vocab_size = self.vocab_size();
        for &id in token_ids {
            if id as usize >= vocab_size {
                return Err(MjBurnError::InvalidTokenId {
                    token: i64::from(id),
                    vocab_size,
                });
            }
        }
        Ok(())
    }
}

fn select_next_token(
    logits: &[f32],
    strategy: SamplingStrategy,
    rng: &mut DeterministicRng,
) -> Result<u32> {
    if logits.is_empty() {
        return Err(MjBurnError::EmptyTensor {
            context: "next-token logits",
        });
    }

    match strategy {
        SamplingStrategy::Greedy => {
            let mut best_id = 0usize;
            let mut best_logit = f32::NEG_INFINITY;
            for (idx, &logit) in logits.iter().enumerate() {
                if !logit.is_finite() {
                    return Err(MjBurnError::NonFinite {
                        context: "greedy logit",
                    });
                }
                if logit > best_logit {
                    best_logit = logit;
                    best_id = idx;
                }
            }
            Ok(best_id as u32)
        }
        SamplingStrategy::Temperature { temperature } => {
            validate_temperature(temperature)?;
            let candidates: Vec<(usize, f64)> = logits
                .iter()
                .enumerate()
                .map(|(idx, &val)| (idx, f64::from(val)))
                .collect();
            sample_from_candidates(&candidates, temperature, rng)
        }
        SamplingStrategy::TopK { k, temperature } => {
            if k == 0 {
                return Err(MjBurnError::InvalidConfig(
                    "top_k must be greater than zero".into(),
                ));
            }
            validate_temperature(temperature)?;
            let mut indexed: Vec<(usize, f64)> = logits
                .iter()
                .enumerate()
                .map(|(idx, &val)| (idx, f64::from(val)))
                .collect();
            indexed.sort_by(|a, b| {
                b.1.partial_cmp(&a.1)
                    .unwrap_or(Ordering::Equal)
                    .then_with(|| a.0.cmp(&b.0))
            });
            indexed.truncate(k.min(indexed.len()));
            sample_from_candidates(&indexed, temperature, rng)
        }
    }
}

fn sample_from_candidates(
    candidates: &[(usize, f64)],
    temperature: f64,
    rng: &mut DeterministicRng,
) -> Result<u32> {
    if candidates.is_empty() {
        return Err(MjBurnError::EmptyTensor {
            context: "sampling candidates",
        });
    }

    let mut max_scaled = f64::NEG_INFINITY;
    for &(_, logit) in candidates {
        if !logit.is_finite() {
            return Err(MjBurnError::NonFinite {
                context: "sampling logit",
            });
        }
        let scaled = logit / temperature;
        if scaled > max_scaled {
            max_scaled = scaled;
        }
    }

    let mut weights = Vec::with_capacity(candidates.len());
    let mut sum = 0.0f64;
    for &(id, logit) in candidates {
        let scaled = (logit / temperature) - max_scaled;
        let weight = scaled.exp();
        if !weight.is_finite() {
            return Err(MjBurnError::NonFinite {
                context: "sampling probability",
            });
        }
        sum += weight;
        weights.push((id, weight));
    }

    if !sum.is_finite() || sum <= 0.0 {
        return Err(MjBurnError::NonFinite {
            context: "sampling probability sum",
        });
    }

    let threshold = rng.next_unit_f64() * sum;
    let mut cumulative = 0.0f64;
    for &(id, weight) in &weights {
        cumulative += weight;
        if cumulative >= threshold {
            return Ok(id as u32);
        }
    }

    Ok(weights.last().expect("non-empty weights").0 as u32)
}

/// Deterministic 64-bit SplitMix64 PRNG for reproducible CPU sampling.
struct DeterministicRng(u64);

impl DeterministicRng {
    const fn new(seed: u64) -> Self {
        Self(seed)
    }

    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_unit_f64(&mut self) -> f64 {
        // Uniform in [0, 1) using top 53 bits.
        let bits = self.next_u64() >> 11;
        (bits as f64) * (1.0 / ((1u64 << 53) as f64))
    }
}

fn decode_generated_tokens(tokenizer: &LoadedTokenizer, ids: &[u32]) -> Result<String> {
    match tokenizer.decode(ids) {
        Ok(text) => Ok(text),
        Err(MjTokenizerError::InvalidUtf8 { .. }) => {
            let LoadedTokenizer::ByteBpe(bpe) = tokenizer else {
                unreachable!("only byte-BPE decoding can produce InvalidUtf8");
            };
            Ok(decode_bpe_lossy(bpe, ids)?)
        }
        Err(err) => Err(err.into()),
    }
}

fn decode_bpe_lossy(bpe: &ByteBpeTokenizer, ids: &[u32]) -> Result<String> {
    let special = bpe.special_tokens();
    let mut bytes = Vec::new();
    for &id in ids {
        if id == special.pad() || id == special.bos() || id == special.eos() {
            continue;
        }
        if id == special.unk() {
            bytes.extend_from_slice("\u{FFFD}".as_bytes());
            continue;
        }
        let token = bpe.token_bytes(id).ok_or(MjBurnError::InvalidTokenId {
            token: i64::from(id),
            vocab_size: bpe.vocab_size(),
        })?;
        bytes.extend_from_slice(token);
    }
    Ok(String::from_utf8_lossy(&bytes).into_owned())
}
