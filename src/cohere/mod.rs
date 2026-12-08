//! Japanese transcription with Cohere Transcribe 2.0, timed for subtitles.
//!
//! Long audio is split into ≤35 s chunks at quiet points (as the reference processor does),
//! each chunk is transcribed greedily, and its text is timed token by token by forced
//! alignment on the model's CTC timestamp head (80 ms frames). The timed text is then cut
//! into subtitle cues at sentence ends, pauses and length limits.

pub mod align;
pub mod audio;
pub mod model;

use crate::asr::Segment;
use anyhow::{Context, Result, anyhow, bail};
use candle_core::{DType, Device, IndexOp, Tensor};
use candle_nn::VarBuilder;
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use tokenizers::Tokenizer;
use unicode_normalization::UnicodeNormalization;

pub const REPO: &str = "CohereLabs/cohere-transcribe-2.0";
pub const FILES: &[&str] = &[
    "config.json",
    "model.safetensors",
    "tokenizer.json",
    "alignment_tokenizer/tokenizer.json",
];

const MAX_NEW_TOKENS: usize = 448;
const MAX_CUE_CHARS: usize = 42;
const MAX_CUE_SECS: f64 = 7.0;
const PAUSE_SECS: f64 = 0.8;

/// A piece of transcript text and, if it has CTC labels, when it was said.
#[derive(Debug, Clone)]
pub struct TimedPiece {
    pub text: String,
    pub time: Option<(f64, f64)>,
}

pub struct Transcriber {
    model: model::CohereTranscribe,
    tokenizer: Tokenizer,
    align_tok: Tokenizer,
    prompt: Vec<u32>,
}

impl Transcriber {
    pub fn load(dir: &Path, device: &Device) -> Result<Self> {
        let cfg: model::Config = serde_json::from_slice(&std::fs::read(dir.join("config.json"))?)
            .context("parsing config.json")?;
        // bf16 on the GPU (the checkpoint's own precision), f32 on the CPU.
        let dtype = if device.is_cuda() { DType::BF16 } else { DType::F32 };
        let vb = unsafe { VarBuilder::from_mmaped_safetensors(&[dir.join("model.safetensors")], dtype, device)? };
        let model = model::CohereTranscribe::new(cfg, vb)?;

        let tokenizer = Tokenizer::from_file(dir.join("tokenizer.json")).map_err(|e| anyhow!("tokenizer: {e}"))?;
        let align_tok = Tokenizer::from_file(dir.join("alignment_tokenizer/tokenizer.json"))
            .map_err(|e| anyhow!("alignment tokenizer: {e}"))?;
        let id = |t: &str| tokenizer.token_to_id(t).ok_or_else(|| anyhow!("token {t} missing"));
        // "▁<|startofcontext|><|startoftranscript|><|pnc|><|verbatim|><|ja|>"
        let prompt = vec![
            model.config.decoder_start_token_id,
            id("<|startofcontext|>")?,
            id("<|startoftranscript|>")?,
            id("<|pnc|>")?,
            id("<|verbatim|>")?,
            id("<|ja|>")?,
        ];
        Ok(Self { model, tokenizer, align_tok, prompt })
    }

    /// The encoder alone, for checking the port against the reference.
    pub fn model_encoder_forward(&self, feats: &Tensor) -> Result<model::EncoderOutput> {
        Ok(self.model.encoder.forward(feats)?)
    }

    /// Features for one chunk, as a (1, frames, mel) tensor.
    pub fn features(&self, chunk: &[f32]) -> Result<Tensor> {
        Ok(self.model.features(chunk)?)
    }

    /// Transcribe one chunk: its token ids (after the prompt, without end-of-text) and
    /// its CTC log-probabilities as (frames, classes).
    pub fn run_chunk(&mut self, chunk: &[f32]) -> Result<(Vec<u32>, Vec<f32>, usize)> {
        let feats = self.features(chunk)?;
        let enc = self.model.encoder.forward(&feats)?;
        let mut ctc = self.model.ctc_logits(&enc)?.i(0)?.flatten_all()?.to_vec1::<f32>()?;
        let classes = self.model.config.alignment_head_config.vocab_size;
        align::log_softmax_rows(&mut ctc, classes);

        let out = self.model.generate(&enc.hidden, &self.prompt, MAX_NEW_TOKENS)?;
        Ok((out, ctc, classes))
    }

    /// Split decoded tokens into pieces (one per token, with byte-fallback tokens grouped until
    /// they form whole characters) and time each one by forced alignment.
    pub fn time_pieces(&self, tokens: &[u32], log_probs: &[f32], classes: usize, chunk_samples: usize) -> Vec<TimedPiece> {
        let mut pieces: Vec<String> = Vec::new();
        let mut pending: Vec<u32> = Vec::new();
        for &t in tokens {
            pending.push(t);
            let s = self.tokenizer.decode(&pending, true).unwrap_or_default();
            if !s.contains('\u{fffd}') || pending.len() >= 4 {
                if !s.is_empty() {
                    pieces.push(s);
                }
                pending.clear();
            }
        }
        // CTC labels per piece (NFKC + lower-case, as the head was trained), none for punctuation.
        let labels: Vec<Vec<u32>> = pieces
            .iter()
            .map(|p| {
                let norm: String = p.nfkc().collect::<String>().to_lowercase();
                self.align_tok
                    .encode(norm.as_str(), false)
                    .map(|e| e.get_ids().iter().copied().filter(|&i| i != self.model.blank_id()).collect())
                    .unwrap_or_default()
            })
            .collect();
        let flat: Vec<u32> = labels.iter().flatten().copied().collect();

        let sub = self.model.config.encoder_config.subsampling_factor;
        let frame_secs = (sub * audio::HOP) as f64 / audio::SAMPLE_RATE as f64;
        let audio_end = chunk_samples as f64 / audio::SAMPLE_RATE as f64;
        let spans = align::align_secs(log_probs, classes, &flat, self.model.blank_id(), frame_secs);

        let mut out = Vec::with_capacity(pieces.len());
        let mut k = 0;
        for (text, l) in pieces.into_iter().zip(&labels) {
            let time = match (&spans, l.is_empty()) {
                (Some(sp), false) => {
                    Some((sp[k].0, sp[k + l.len() - 1].1.min(audio_end)))
                }
                _ => None,
            };
            k += l.len();
            out.push(TimedPiece { text, time });
        }
        out
    }

    /// Transcribe 16 kHz mono audio into subtitle-sized segments.
    pub fn transcribe(&mut self, pcm: &[f32], progress: &mut dyn FnMut(f64), cancel: &AtomicBool) -> Result<Vec<Segment>> {
        let chunks = audio::split_chunks(pcm);
        let mut segments = Vec::new();
        for (start, end) in chunks {
            if cancel.load(Ordering::Relaxed) {
                bail!("cancelled");
            }
            let chunk = &pcm[start..end];
            if chunk.len() < audio::HOP * 8 {
                continue;
            }
            let (tokens, ctc, classes) = self.run_chunk(chunk)?;
            let pieces = self.time_pieces(&tokens, &ctc, classes, chunk.len());
            let offset = start as f64 / audio::SAMPLE_RATE as f64;
            segments.extend(cues(&pieces).into_iter().map(|s| Segment {
                start: s.start + offset,
                end: s.end + offset,
                text: s.text,
            }));
            progress(end as f64 / pcm.len() as f64);
        }
        Ok(segments)
    }
}

/// Cut timed pieces into cues: after sentence-ending punctuation, at pauses, and before a cue
/// gets too long to read (preferring to break after a comma).
pub fn cues(pieces: &[TimedPiece]) -> Vec<Segment> {
    let mut out = Vec::new();
    let mut text = String::new();
    let mut span: Option<(f64, f64)> = None;
    let flush = |text: &mut String, span: &mut Option<(f64, f64)>, out: &mut Vec<Segment>| {
        let t = text.trim().to_string();
        if let (false, Some((s, e))) = (t.is_empty(), *span) {
            out.push(Segment { start: s, end: e.max(s + 0.3), text: t });
        }
        text.clear();
        *span = None;
    };
    for (i, p) in pieces.iter().enumerate() {
        // A pause before this piece starts a new cue.
        // CTC alignment sometimes parks the first character of a word far from
        // the rest (over music or noise), so a lone character is carried
        // forward and re-timed, and a Latin word is never split.
        if let (Some((_, prev_end)), Some((s, _))) = (span, p.time)
            && s - prev_end > PAUSE_SECS
        {
            let mid_word = text.chars().last().is_some_and(|c| c.is_ascii_alphanumeric())
                && p.text.chars().next().is_some_and(|c| c.is_ascii_alphanumeric());
            if text.trim().chars().count() <= 1 {
                span = None;
            } else if !mid_word {
                flush(&mut text, &mut span, &mut out);
            }
        }
        text.push_str(&p.text);
        if let Some((s, e)) = p.time {
            span = Some(span.map_or((s, e), |(s0, _)| (s0, e)));
        }
        let chars = text.chars().count();
        let secs = span.map_or(0.0, |(s, e)| e - s);
        let last = p.text.trim_end().chars().last();
        let sentence_end = matches!(last, Some('。' | '？' | '！' | '?' | '!' | '…'));
        let comma = matches!(last, Some('、' | ',' | '，'));
        let next = pieces.get(i + 1);
        let next_is_punct = next.is_some_and(|n| n.time.is_none());
        // Over a length limit, wait for a small gap (likely a word boundary)
        // before breaking, unless the cue is far over.
        let gap_follows = match (span, next.and_then(|n| n.time)) {
            (Some((_, e)), Some((s, _))) => s - e >= 0.05,
            _ => true,
        };
        let long = chars >= MAX_CUE_CHARS + 12 || secs >= MAX_CUE_SECS;
        let too_long = chars as f64 >= (MAX_CUE_CHARS + 12) as f64 * 1.5 || secs >= MAX_CUE_SECS * 1.5;
        if !next_is_punct
            && (sentence_end || too_long || (long && gap_follows) || (comma && chars >= MAX_CUE_CHARS / 2))
        {
            flush(&mut text, &mut span, &mut out);
        }
    }
    flush(&mut text, &mut span, &mut out);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn p(text: &str, s: f64, e: f64) -> TimedPiece {
        TimedPiece { text: text.into(), time: Some((s, e)) }
    }

    #[test]
    fn stray_first_character_joins_its_word() {
        let segs = cues(&[p("ピ", 3.04, 3.36), p("ッ", 15.68, 16.0), p("チャー", 16.0, 16.16), p("。", 16.2, 16.3)]);
        assert_eq!(segs.len(), 1);
        assert_eq!(segs[0].text, "ピッチャー。");
        assert_eq!(segs[0].start, 15.68);
    }

    #[test]
    fn latin_word_is_not_split_but_pauses_split_cues() {
        let segs = cues(&[p("新「アタック", 30.5, 31.0), p("ZER", 31.0, 32.3), p("O」", 34.1, 34.3), p("うん", 38.5, 38.8)]);
        let texts: Vec<_> = segs.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(texts, ["新「アタックZERO」", "うん"]);
    }

    #[test]
    fn long_cue_waits_for_a_gap() {
        let segs = cues(&[p("ちゃんとおいしくしてく", 30.0, 37.6), p("れる", 37.6, 37.9), p("うん", 37.95, 38.2)]);
        let texts: Vec<_> = segs.iter().map(|s| s.text.as_str()).collect();
        assert_eq!(texts, ["ちゃんとおいしくしてくれる", "うん"]);
    }
}
