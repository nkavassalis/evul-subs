//! One job = one video: extract audio → transcribe → translate → write .srt files.
//! Runs on a worker thread; reports back through `Event`s.

use crate::asr::{self, Segment};
use crate::cohere;
use crate::srt::{Cue, to_srt};
use crate::translate::{LlmSettings, Translator};
use crate::{audio, models};
use anyhow::{Context, Result};
use candle_core::Device;
use serde::{Deserialize, Serialize};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct Settings {
    /// Speech recognition model.
    pub asr: AsrModel,
    pub llm: LlmSettings,
    /// Also write the Japanese transcript as `<name>.ja.srt`.
    pub save_japanese: bool,
    /// Name the English file `movie.srt` instead of `movie.en.srt`. Some players (Windows
    /// Media Player, many TVs) only load a subtitle whose name matches the video exactly.
    pub plain_english_name: bool,
    /// Where to write subtitles. Empty = next to the video.
    pub output_dir: String,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            asr: AsrModel::default(),
            llm: LlmSettings::default(),
            save_japanese: true,
            plain_english_name: false,
            output_dir: String::new(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum AsrModel {
    /// CohereLabs/cohere-transcribe-2.0: clearly more accurate on Japanese (see bench/).
    #[default]
    Cohere,
    /// kotoba-tech/kotoba-whisper-v2.2.
    Kotoba,
}

impl AsrModel {
    pub const ALL: [AsrModel; 2] = [AsrModel::Cohere, AsrModel::Kotoba];

    pub fn label(self) -> &'static str {
        match self {
            AsrModel::Cohere => "Cohere Transcribe 2.0",
            AsrModel::Kotoba => "Kotoba-Whisper v2.2",
        }
    }

    pub fn parse(name: &str) -> Option<Self> {
        match name.to_ascii_lowercase().as_str() {
            "cohere" => Some(AsrModel::Cohere),
            "kotoba" => Some(AsrModel::Kotoba),
            _ => None,
        }
    }
}

enum Engine {
    Cohere(cohere::Transcriber),
    Kotoba(asr::Transcriber),
}

pub enum Event {
    Log(String),
    /// Stage label and 0..=1 progress within that stage.
    Progress(String, f32),
    Done(PathBuf),
    Failed(String),
}

pub struct Worker {
    device: Device,
    engine: Option<(AsrModel, Engine)>,
}

pub fn pick_device() -> (Device, String) {
    match Device::cuda_if_available(0) {
        Ok(d) if d.is_cuda() => (d, "CUDA GPU 0".into()),
        _ if cfg!(feature = "cuda") => (Device::Cpu, "CPU (no CUDA GPU found)".into()),
        _ => (Device::Cpu, "CPU (built without CUDA)".into()),
    }
}

impl Worker {
    pub fn new(device: Device) -> Self {
        Self { device, engine: None }
    }

    /// Transcribe a media file into timed Japanese cues.
    pub fn transcribe(
        &mut self,
        video: &Path,
        model: AsrModel,
        cancel: &AtomicBool,
        emit: &mut dyn FnMut(Event),
    ) -> Result<Vec<Cue>> {
        if self.engine.as_ref().is_none_or(|(m, _)| *m != model) {
            // Free the old model's memory before loading the new one.
            self.engine = None;
            let repo = match model {
                AsrModel::Cohere => cohere::REPO,
                AsrModel::Kotoba => models::WHISPER_REPO,
            };
            emit(Event::Log(format!("Loading {repo}...")));
            let mut progress = |file: &str, done: u64, total: Option<u64>| {
                let frac = total.map_or(0.0, |t| done as f32 / t.max(1) as f32);
                emit(Event::Progress(format!("Downloading {file} ({} MB)", done >> 20), frac));
            };
            let engine = match model {
                AsrModel::Cohere => {
                    let dir = models::ensure_repo(cohere::REPO, cohere::FILES, &mut progress)?;
                    emit(Event::Progress(format!("Loading {}", model.label()), 0.0));
                    Engine::Cohere(cohere::Transcriber::load(&dir, &self.device)?)
                }
                AsrModel::Kotoba => {
                    let dir = models::ensure_whisper(&mut progress)?;
                    emit(Event::Progress(format!("Loading {}", model.label()), 0.0));
                    Engine::Kotoba(asr::Transcriber::load(&dir, &self.device)?)
                }
            };
            self.engine = Some((model, engine));
        }

        emit(Event::Progress("Extracting audio".into(), 0.0));
        let pcm = audio::load_pcm(video)?;
        let minutes = pcm.len() as f64 / audio::SAMPLE_RATE as f64 / 60.0;
        emit(Event::Log(format!("Audio: {minutes:.1} min")));

        let t0 = std::time::Instant::now();
        let mut progress = |f: f64| emit(Event::Progress("Transcribing".into(), f as f32));
        let segments = match &mut self.engine.as_mut().unwrap().1 {
            Engine::Cohere(t) => t.transcribe(&pcm, &mut progress, cancel)?,
            Engine::Kotoba(t) => t.transcribe(&pcm, &mut progress, cancel)?,
        };
        drop(pcm);
        let segments = tidy(segments);
        emit(Event::Log(format!(
            "Transcribed {} lines in {:.0}s",
            segments.len(),
            t0.elapsed().as_secs_f64()
        )));

        Ok(segments
            .into_iter()
            .map(|s| Cue { start: s.start, end: s.end, text: s.text })
            .collect())
    }

    pub fn run(
        &mut self,
        video: &Path,
        settings: &Settings,
        cancel: &AtomicBool,
        emit: &mut dyn FnMut(Event),
    ) -> Result<PathBuf> {
        let is_srt = video
            .extension()
            .is_some_and(|e| e.eq_ignore_ascii_case("srt"));
        // An existing Japanese .srt skips straight to translation (handy for re-translating).
        let (ja_cues, base) = if is_srt {
            let text = std::fs::read_to_string(video)
                .with_context(|| format!("reading {}", video.display()))?;
            let cues = crate::srt::parse(&text);
            if cues.is_empty() {
                anyhow::bail!("no subtitles found in {}", video.display());
            }
            emit(Event::Log(format!("Re-translating {} lines from the .srt", cues.len())));
            // movie.ja.srt → outputs named after "movie".
            let stem = video.file_stem().unwrap_or_default().to_string_lossy().into_owned();
            let stem = stem.strip_suffix(".ja").unwrap_or(&stem).to_string();
            (cues, video.with_file_name(format!("{stem}.srt")))
        } else {
            let cues = self.transcribe(video, settings.asr, cancel, emit)?;
            if settings.save_japanese {
                let p = output_path(video, settings, Some("ja"));
                write(&p, &to_srt(&cues))?;
                emit(Event::Log(format!("Wrote {}", p.display())));
            }
            (cues, video.to_path_buf())
        };

        emit(Event::Progress("Connecting to LLM".into(), 0.0));
        let translator = Translator::new(settings.llm.clone())?;
        emit(Event::Log(format!("Translating with {}", translator.model())));
        let t0 = std::time::Instant::now();
        let ja: Vec<String> = ja_cues.iter().map(|c| c.text.clone()).collect();
        let en = {
            let emit = std::cell::RefCell::new(&mut *emit);
            translator.translate_all(
                &ja,
                &mut |done, total| {
                    (emit.borrow_mut())(Event::Progress(
                        format!("Translating ({done}/{total} lines)"),
                        done as f32 / total.max(1) as f32,
                    ))
                },
                &mut |msg| (emit.borrow_mut())(Event::Log(msg)),
                cancel,
            )?
        };
        emit(Event::Log(format!("Translated in {:.0}s", t0.elapsed().as_secs_f64())));

        let en_cues: Vec<Cue> = ja_cues
            .into_iter()
            .zip(en)
            .map(|(c, text)| Cue { text, ..c })
            .collect();
        let mut out = output_path(&base, settings, (!settings.plain_english_name).then_some("en"));
        if out == video {
            // Never overwrite the subtitle file we're translating from.
            out = output_path(&base, settings, Some("en"));
        }
        write(&out, &to_srt(&en_cues))?;
        Ok(out)
    }
}

/// `movie.mkv` → `movie.en.srt` (or `movie.srt` with no language tag), in the chosen
/// output folder or next to the video.
pub fn output_path(video: &Path, settings: &Settings, lang: Option<&str>) -> PathBuf {
    let stem = video.file_stem().unwrap_or_default().to_string_lossy();
    let name = match lang {
        Some(l) => format!("{stem}.{l}.srt"),
        None => format!("{stem}.srt"),
    };
    let dir = settings.output_dir.trim();
    if dir.is_empty() {
        video.with_file_name(name)
    } else {
        Path::new(dir).join(name)
    }
}

fn write(path: &Path, contents: &str) -> Result<()> {
    // A UTF-8 BOM makes older Windows players read the text correctly.
    let mut bytes = vec![0xEF, 0xBB, 0xBF];
    bytes.extend_from_slice(contents.as_bytes());
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    }
    std::fs::write(path, bytes).with_context(|| format!("writing {}", path.display()))
}

/// Sort, drop empty lines and immediate repeats, and stop cues from overlapping.
fn tidy(mut segs: Vec<Segment>) -> Vec<Segment> {
    segs.retain(|s| !s.text.trim().is_empty());
    segs.sort_by(|a, b| a.start.total_cmp(&b.start));
    segs.dedup_by(|b, a| a.text == b.text && b.start - a.end < 1.0 && {
        a.end = a.end.max(b.end);
        true
    });
    for i in 1..segs.len() {
        let next_start = segs[i].start;
        let prev = &mut segs[i - 1];
        if prev.end > next_start {
            prev.end = next_start.max(prev.start + 0.1);
        }
    }
    segs
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn output_names() {
        let mut s = Settings::default();
        let v = Path::new("/v/My Show 01.mkv");
        assert_eq!(output_path(v, &s, Some("en")), Path::new("/v/My Show 01.en.srt"));
        assert_eq!(output_path(v, &s, None), Path::new("/v/My Show 01.srt"));
        s.output_dir = "/subs".into();
        assert_eq!(output_path(v, &s, Some("ja")), Path::new("/subs/My Show 01.ja.srt"));
    }

    #[test]
    fn tidy_merges_repeats_and_fixes_overlap() {
        let s = |start, end, t: &str| Segment { start, end, text: t.into() };
        let out = tidy(vec![s(0.0, 2.0, "a"), s(2.2, 3.0, "a"), s(2.5, 4.0, "b"), s(5.0, 6.0, " ")]);
        assert_eq!(out.len(), 2);
        assert_eq!((out[0].start, out[0].end), (0.0, 2.5));
        assert_eq!(out[1].text, "b");
    }
}
