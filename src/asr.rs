//! Japanese speech recognition with Kotoba-Whisper (a distilled Whisper large-v3) on candle.
//!
//! Long audio is handled the way OpenAI's reference `transcribe()` does it: decode a 30 s
//! window with timestamps, keep the complete segments, move the window to the end of the
//! last complete segment, and repeat. Windows that look like hallucinations (repetitive
//! or low-confidence output) are re-decoded at higher temperatures.

use crate::audio::SAMPLE_RATE;
use crate::mel::mel_filters;
use anyhow::{Context, Result, anyhow};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::VarBuilder;
use candle_transformers::models::whisper::{self as wm, Config, model::Whisper};
use std::io::Write;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use tokenizers::Tokenizer;

const WINDOW_SAMPLES: usize = wm::N_SAMPLES; // 30 s
const N_FRAMES: usize = wm::N_FRAMES; // 3000 mel frames per window
const SECS_PER_TIMESTAMP: f64 = 0.02;
const TEMPERATURES: [f64; 6] = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0];
const COMPRESSION_RATIO_THRESHOLD: f64 = 2.4;
const LOGPROB_THRESHOLD: f64 = -1.0;
const NO_SPEECH_THRESHOLD: f64 = 0.6;
/// Windows quieter than this (RMS) are treated as silence and skipped outright.
const SILENCE_RMS: f32 = 1e-4;

#[derive(Debug, Clone)]
pub struct Segment {
    pub start: f64,
    pub end: f64,
    pub text: String,
}

#[derive(serde::Deserialize, Default)]
struct GenerationConfig {
    #[serde(default)]
    suppress_tokens: Vec<u32>,
    #[serde(default)]
    begin_suppress_tokens: Vec<u32>,
    max_initial_timestamp_index: Option<u32>,
}

struct Decoded {
    /// Tokens produced by the model, not including the prompt.
    tokens: Vec<u32>,
    avg_logprob: f64,
    no_speech_prob: f64,
    compression_ratio: f64,
}

pub struct Transcriber {
    model: Whisper,
    tokenizer: Tokenizer,
    device: Device,
    filters: Vec<f32>,
    /// Added to the logits at every step: 0 for allowed tokens, -inf for suppressed ones.
    suppress_mask: Vec<f32>,
    begin_suppress: Vec<u32>,
    max_initial_ts: u32,
    prompt: Vec<u32>,
    eot: u32,
    no_speech: u32,
    ts_begin: u32,
    rng: u64,
}

fn token_id(tok: &Tokenizer, s: &str) -> Result<u32> {
    tok.token_to_id(s)
        .ok_or_else(|| anyhow!("token {s} missing from tokenizer"))
}

impl Transcriber {
    pub fn load(dir: &Path, device: &Device) -> Result<Self> {
        let config: Config = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)
            .context("parsing config.json")?;
        let gen_cfg: GenerationConfig = std::fs::read(dir.join("generation_config.json"))
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default();
        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json"))
            .map_err(|e| anyhow!("loading tokenizer: {e}"))?;

        // Candle's Whisper encoder keeps its positional embedding in f32, so the model has
        // to run in f32. The distilled decoder has only 2 layers, so this is still fast.
        let vb = unsafe {
            VarBuilder::from_mmaped_safetensors(&[dir.join("model.safetensors")], DType::F32, device)?
        };
        let model = Whisper::load(&vb, config.clone())?;

        let sot = token_id(&tokenizer, wm::SOT_TOKEN)?;
        let ja = token_id(&tokenizer, "<|ja|>")?;
        let transcribe = token_id(&tokenizer, wm::TRANSCRIBE_TOKEN)?;
        let eot = token_id(&tokenizer, wm::EOT_TOKEN)?;
        let no_speech = wm::NO_SPEECH_TOKENS
            .iter()
            .find_map(|t| tokenizer.token_to_id(t))
            .ok_or_else(|| anyhow!("no-speech token missing from tokenizer"))?;
        let ts_begin = token_id(&tokenizer, "<|0.00|>")?;

        let vocab = config.vocab_size;
        let mut suppress_mask = vec![0f32; vocab];
        let mut suppress = |t: u32| {
            if let Some(v) = suppress_mask.get_mut(t as usize) {
                *v = f32::NEG_INFINITY;
            }
        };
        for &t in gen_cfg.suppress_tokens.iter().chain(&config.suppress_tokens) {
            suppress(t);
        }
        // Every special token between <|endoftext|> and the timestamps (start-of-transcript,
        // language tags, task tags, <|notimestamps|>, ...) is never valid output here.
        for t in eot + 1..ts_begin {
            suppress(t);
        }

        Ok(Self {
            filters: mel_filters(SAMPLE_RATE, wm::N_FFT, config.num_mel_bins),
            model,
            tokenizer,
            device: device.clone(),
            suppress_mask,
            begin_suppress: if gen_cfg.begin_suppress_tokens.is_empty() {
                vec![220, eot]
            } else {
                gen_cfg.begin_suppress_tokens
            },
            max_initial_ts: gen_cfg.max_initial_timestamp_index.unwrap_or(50),
            prompt: vec![sot, ja, transcribe],
            eot,
            no_speech,
            ts_begin,
            rng: 0x9E37_79B9_7F4A_7C15,
        })
    }

    /// Transcribe 16 kHz mono audio. `progress` receives the fraction of audio processed.
    pub fn transcribe(
        &mut self,
        pcm: &[f32],
        progress: &mut dyn FnMut(f64),
        cancel: &AtomicBool,
    ) -> Result<Vec<Segment>> {
        let mut segments = Vec::new();
        let mut seek = 0usize;
        let min_tail = SAMPLE_RATE / 2;

        while seek + min_tail < pcm.len() {
            if cancel.load(Ordering::Relaxed) {
                anyhow::bail!("cancelled");
            }
            let end = (seek + WINDOW_SAMPLES).min(pcm.len());
            let chunk = &pcm[seek..end];
            let offset = seek as f64 / SAMPLE_RATE as f64;
            let window_secs = chunk.len() as f64 / SAMPLE_RATE as f64;

            let rms = (chunk.iter().map(|x| x * x).sum::<f32>() / chunk.len() as f32).sqrt();
            if rms < SILENCE_RMS {
                seek = end;
                progress(seek as f64 / pcm.len() as f64);
                continue;
            }

            let features = self.encode(chunk)?;
            let decoded = self.decode_with_fallback(&features)?;
            let skip = decoded.no_speech_prob > NO_SPEECH_THRESHOLD
                && decoded.avg_logprob < LOGPROB_THRESHOLD;

            let advance = if skip {
                chunk.len()
            } else {
                let more_follows = end < pcm.len();
                let (segs, consumed) = self.split_segments(&decoded.tokens, window_secs, more_follows);
                for s in segs {
                    segments.push(Segment {
                        start: offset + s.start,
                        end: offset + s.end,
                        text: s.text,
                    });
                }
                // Always move forward at least one second, so a stuck model can't loop forever.
                ((consumed * SAMPLE_RATE as f64) as usize).clamp(SAMPLE_RATE.min(chunk.len()), chunk.len())
            };
            seek += advance;
            progress(seek.min(pcm.len()) as f64 / pcm.len() as f64);
        }
        Ok(segments)
    }

    fn encode(&mut self, chunk: &[f32]) -> Result<Tensor> {
        let cfg = &self.model.config;
        let mel = wm::audio::pcm_to_mel(cfg, chunk, &self.filters);
        let n_mels = cfg.num_mel_bins;
        let n_len = mel.len() / n_mels;
        let mel = Tensor::from_vec(mel, (1, n_mels, n_len), &self.device)?.narrow(2, 0, N_FRAMES)?;
        Ok(self.model.encoder.forward(&mel, true)?)
    }

    fn decode_with_fallback(&mut self, features: &Tensor) -> Result<Decoded> {
        let mut last = None;
        for &t in TEMPERATURES.iter() {
            let d = self.decode(features, t)?;
            let needs_fallback = d.compression_ratio > COMPRESSION_RATIO_THRESHOLD
                || d.avg_logprob < LOGPROB_THRESHOLD;
            if !needs_fallback || d.no_speech_prob > NO_SPEECH_THRESHOLD {
                return Ok(d);
            }
            last = Some(d);
        }
        Ok(last.unwrap())
    }

    fn decode(&mut self, features: &Tensor, temperature: f64) -> Result<Decoded> {
        let max_len = self.model.config.max_target_positions;
        let sample_len = max_len / 2;
        let mut tokens = self.prompt.clone();
        let mut sum_logprob = 0f64;
        let mut no_speech_prob = 0f64;

        for i in 0..sample_len {
            let input = Tensor::new(tokens.as_slice(), &self.device)?.unsqueeze(0)?;
            // The decoder caches only the cross-attention keys/values, so we pass the whole
            // sequence each step and flush the cache at the start of each decode.
            let ys = self.model.decoder.forward(&input, features, i == 0)?;
            let seq_len = ys.dim(1)?;

            if i == 0 {
                // The logits after the start-of-transcript token give the no-speech probability.
                let first: Vec<f32> = self
                    .model
                    .decoder
                    .final_linear(&ys.i((..1, ..1))?)?
                    .flatten_all()?
                    .to_vec1()?;
                no_speech_prob = softmax(&first)[self.no_speech as usize] as f64;
            }

            let mut logits: Vec<f32> = self
                .model
                .decoder
                .final_linear(&ys.i((..1, seq_len - 1..))?)?
                .flatten_all()?
                .to_vec1()?;
            self.apply_rules(&mut logits, &tokens[self.prompt.len()..]);

            let logprobs = log_softmax(&logits);
            let next = if temperature > 0.0 {
                self.sample(&logits, temperature)
            } else {
                argmax(&logits)
            };
            sum_logprob += logprobs[next as usize] as f64;
            tokens.push(next);
            if next == self.eot || tokens.len() >= max_len {
                break;
            }
        }

        let sampled: Vec<u32> = tokens[self.prompt.len()..]
            .iter()
            .copied()
            .filter(|&t| t != self.eot)
            .collect();
        let text = self.text_of(&sampled);
        Ok(Decoded {
            avg_logprob: sum_logprob / (sampled.len() + 1) as f64,
            compression_ratio: compression_ratio(&text),
            tokens: sampled,
            no_speech_prob,
        })
    }

    /// Whisper's timestamp grammar, ported from OpenAI's `ApplyTimestampRules`.
    fn apply_rules(&self, logits: &mut [f32], sampled: &[u32]) {
        let neg = f32::NEG_INFINITY;
        let ts = self.ts_begin as usize;
        let eot = self.eot as usize;
        for (l, m) in logits.iter_mut().zip(&self.suppress_mask) {
            *l += m;
        }

        if sampled.is_empty() {
            for &t in &self.begin_suppress {
                logits[t as usize] = neg;
            }
            // The first token must be a timestamp, and not too far into the window.
            logits[..ts].fill(neg);
            let max_initial = ts + self.max_initial_ts as usize + 1;
            if max_initial < logits.len() {
                logits[max_initial..].fill(neg);
            }
        } else {
            let last_ts = *sampled.last().unwrap() >= self.ts_begin;
            let penult_ts = sampled.len() < 2 || sampled[sampled.len() - 2] >= self.ts_begin;
            if last_ts {
                if penult_ts {
                    // Two timestamps in a row: a segment just started, so text must follow.
                    logits[ts..].fill(neg);
                } else {
                    // A segment just ended: next is another timestamp or the end.
                    logits[..eot].fill(neg);
                }
            }
            // Timestamps never go backwards, and segments can't be empty.
            if let Some(&last) = sampled.iter().rev().find(|&&t| t >= self.ts_begin) {
                let limit = if last_ts && !penult_ts { last } else { last + 1 } as usize;
                let limit = limit.min(logits.len());
                logits[ts..limit].fill(neg);
            }
        }

        // If timestamps together are more likely than any single text token, emit a timestamp.
        let lp = log_softmax(logits);
        let ts_logprob = logsumexp(&lp[ts..]);
        let max_text = lp[..ts].iter().copied().fold(neg, f32::max);
        if ts_logprob > max_text {
            logits[..ts].fill(neg);
        }
    }

    /// Turn `<|t0|> text <|t1|><|t1|> text <|t2|>` into segments. Also returns how many
    /// seconds of the window were fully transcribed, i.e. where the next window should start.
    fn split_segments(
        &self,
        tokens: &[u32],
        window_secs: f64,
        more_follows: bool,
    ) -> (Vec<Segment>, f64) {
        let to_secs = |t: u32| (t - self.ts_begin) as f64 * SECS_PER_TIMESTAMP;
        let mut out = Vec::new();
        let mut start: Option<f64> = None;
        let mut text_tokens: Vec<u32> = Vec::new();
        let mut last_end = 0f64;

        for &t in tokens {
            if t >= self.ts_begin {
                let secs = to_secs(t);
                match start {
                    None => start = Some(secs),
                    Some(s) if !text_tokens.is_empty() => {
                        let text = self.text_of(&text_tokens);
                        if !text.is_empty() {
                            out.push(Segment { start: s, end: secs.max(s + 0.2), text });
                        }
                        text_tokens.clear();
                        last_end = secs;
                        start = None;
                    }
                    Some(_) => start = Some(secs),
                }
            } else if t < self.eot {
                if start.is_none() {
                    start = Some(last_end);
                }
                text_tokens.push(t);
            }
        }

        let consumed = match start {
            // The window ended mid-segment.
            Some(s) if !text_tokens.is_empty() => {
                if out.is_empty() {
                    // Nothing complete: keep what we have, ending it at the window's end.
                    let text = self.text_of(&text_tokens);
                    if !text.is_empty() {
                        out.push(Segment { start: s, end: window_secs.max(s + 0.2), text });
                    }
                    window_secs
                } else {
                    // Redo the unfinished segment at the start of the next window.
                    last_end
                }
            }
            // A new segment started but no text came: resume from its start.
            Some(s) if !out.is_empty() && s < window_secs - 1.0 => s,
            // Ended on a closing timestamp. OpenAI's reference treats the whole window as done
            // here, but the model often stops before the window does, and anything said after
            // its last timestamp is then lost (whole sentences, in our long-form benchmark).
            // Resume from the last timestamp instead, but only when more audio follows: at the
            // very end, the rest is trailing silence, and Whisper hallucinates on silence
            // (that doubled the error rate on short clips when tried).
            _ if more_follows && last_end > 0.0 && last_end < window_secs - 1.0 => last_end,
            _ => window_secs,
        };
        (out, consumed)
    }

    fn text_of(&self, tokens: &[u32]) -> String {
        let text_only: Vec<u32> = tokens.iter().copied().filter(|&t| t < self.eot).collect();
        self.tokenizer
            .decode(&text_only, true)
            .map(|s| s.trim().to_string())
            .unwrap_or_default()
    }

    fn sample(&mut self, logits: &[f32], temperature: f64) -> u32 {
        let scaled: Vec<f32> = logits.iter().map(|&l| l / temperature as f32).collect();
        let probs = softmax(&scaled);
        // xorshift64*: plenty for picking tokens.
        self.rng ^= self.rng >> 12;
        self.rng ^= self.rng << 25;
        self.rng ^= self.rng >> 27;
        let r = (self.rng.wrapping_mul(0x2545_F491_4F6C_DD1D) >> 11) as f64 / (1u64 << 53) as f64;
        let mut acc = 0f64;
        for (i, &p) in probs.iter().enumerate() {
            acc += p as f64;
            if r < acc {
                return i as u32;
            }
        }
        argmax(logits)
    }
}

fn argmax(v: &[f32]) -> u32 {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best as u32
}

fn logsumexp(v: &[f32]) -> f32 {
    let max = v.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if max == f32::NEG_INFINITY {
        return max;
    }
    max + v.iter().map(|&x| (x - max).exp()).sum::<f32>().ln()
}

fn log_softmax(v: &[f32]) -> Vec<f32> {
    let lse = logsumexp(v);
    v.iter().map(|&x| x - lse).collect()
}

fn softmax(v: &[f32]) -> Vec<f32> {
    log_softmax(v).into_iter().map(f32::exp).collect()
}

/// How well the text gzips. Hallucination loops repeat themselves, so they compress well.
fn compression_ratio(text: &str) -> f64 {
    if text.is_empty() {
        return 0.0;
    }
    let mut enc = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::default());
    let _ = enc.write_all(text.as_bytes());
    let compressed = enc.finish().map(|v| v.len()).unwrap_or(1).max(1);
    text.len() as f64 / compressed as f64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn repetitive_text_compresses_well() {
        assert!(compression_ratio(&"ありがとうございます。".repeat(30)) > COMPRESSION_RATIO_THRESHOLD);
        assert!(compression_ratio("今日はいい天気ですね。散歩に行きましょうか。") < COMPRESSION_RATIO_THRESHOLD);
    }
}
