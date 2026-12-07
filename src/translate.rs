//! Japanese → English subtitle translation through any OpenAI-compatible chat endpoint
//! (vLLM, SGLang, llama.cpp server, Ollama, LM Studio, TensorRT-LLM, ...).
//!
//! Lines are sent in numbered batches, with the previous lines and their translations as
//! context, so the model can resolve pronouns, dropped subjects and ASR mistakes. The model
//! must answer with one translation per id, which keeps every line tied to its timestamp.

use anyhow::{Context, Result, anyhow, bail};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;
use std::sync::Mutex;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::channel;
use std::time::Duration;

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct LlmSettings {
    /// Base URL ending in `/v1`.
    pub base_url: String,
    pub model: String,
    pub api_key: String,
    /// Show title, character names, glossary... passed to the model with every batch.
    pub notes: String,
    pub keep_honorifics: bool,
    /// Sends `chat_template_kwargs.enable_thinking = false` (Qwen3-style reasoning models).
    pub disable_thinking: bool,
    /// Before translating, have the model look for words the speech recognizer mis-heard
    /// (homophones, garbled names) and correct them.
    pub proofread: bool,
    pub batch_size: usize,
    /// How many batches to send at once. vLLM and SGLang serve parallel requests at
    /// almost no extra cost per request.
    pub parallel_requests: usize,
    pub temperature: f32,
}

impl Default for LlmSettings {
    fn default() -> Self {
        Self {
            base_url: "http://localhost:8000/v1".into(),
            model: String::new(),
            api_key: String::new(),
            notes: String::new(),
            keep_honorifics: true,
            disable_thinking: true,
            proofread: true,
            batch_size: 30,
            parallel_requests: 4,
            temperature: 0.2,
        }
    }
}

/// How much transcript (in characters) to show the model at once. Japanese is roughly one
/// token per character, so this is ~60k tokens: a two-hour film usually fits whole.
const MAX_TRANSCRIPT_CHARS: usize = 60_000;
/// How many of the model's own previous English lines to show it, for continuity.
const RECENT_LINES: usize = 15;
/// Lines per proofreading request. Smaller chunks get read more carefully.
const PROOFREAD_CHUNK: usize = 200;

pub struct Translator {
    agent: ureq::Agent,
    s: LlmSettings,
}

fn agent(timeout: Duration) -> ureq::Agent {
    ureq::Agent::config_builder()
        .timeout_global(Some(timeout))
        .http_status_as_error(false)
        .build()
        .into()
}

fn endpoint(base: &str, path: &str) -> String {
    format!("{}/{path}", base.trim_end_matches('/'))
}

/// Lists the models the server offers (`GET /v1/models`).
pub fn list_models(base_url: &str, api_key: &str) -> Result<Vec<String>> {
    let mut req = agent(Duration::from_secs(10)).get(endpoint(base_url, "models"));
    if !api_key.is_empty() {
        req = req.header("Authorization", format!("Bearer {api_key}"));
    }
    let mut resp = req.call()?;
    let status = resp.status();
    let body = resp.body_mut().read_to_string()?;
    if !status.is_success() {
        bail!("server returned {status}: {}", body.trim());
    }
    let v: Value = serde_json::from_str(&body).context("server did not return JSON")?;
    Ok(v["data"]
        .as_array()
        .map(|a| a.iter().filter_map(|m| m["id"].as_str().map(String::from)).collect())
        .unwrap_or_default())
}

impl Translator {
    pub fn new(mut s: LlmSettings) -> Result<Self> {
        if s.model.trim().is_empty() {
            // No model picked: use the first one the server offers.
            s.model = list_models(&s.base_url, &s.api_key)
                .context("couldn't reach the LLM server")?
                .into_iter()
                .next()
                .ok_or_else(|| anyhow!("the LLM server lists no models"))?;
        }
        s.batch_size = s.batch_size.clamp(1, 200);
        Ok(Self { agent: agent(Duration::from_secs(600)), s })
    }

    pub fn model(&self) -> &str {
        &self.s.model
    }

    /// Translate every line. `progress` receives (lines done, total).
    ///
    /// First the model reads the whole transcript and writes translator's notes (setting,
    /// characters, glossary, likely mis-hearings). Then each batch is translated with those
    /// notes and the full transcript in view, so it can see what comes before and after.
    /// The transcript part of the prompt is identical for every batch, so servers with
    /// prefix caching (vLLM, SGLang, llama.cpp) only process it once.
    pub fn translate_all(
        &self,
        lines: &[String],
        progress: &mut dyn FnMut(usize, usize),
        log: &mut dyn FnMut(String),
        cancel: &AtomicBool,
    ) -> Result<Vec<String>> {
        if lines.is_empty() {
            return Ok(Vec::new());
        }
        let numbered: Vec<String> = lines
            .iter()
            .enumerate()
            .map(|(i, l)| format!("[{}] {}", i + 1, l.trim()))
            .collect();

        log("Reading the whole transcript to write translator's notes...".into());
        let t0 = std::time::Instant::now();
        let brief = match self.make_brief(&numbered) {
            Ok(b) => {
                log(format!("Translator's notes ({:.0}s):\n{b}", t0.elapsed().as_secs_f64()));
                b
            }
            Err(e) => {
                log(format!("Couldn't write translator's notes ({e:#}); continuing without them"));
                String::new()
            }
        };
        let mut numbered = numbered;
        if self.s.proofread {
            let t0 = std::time::Instant::now();
            let fixes = self.proofread(&numbered, &brief, cancel);
            for f in &fixes {
                let line = &mut numbered[f.index];
                let fixed = format!("[{}] {}", f.index + 1, line_text(line).replacen(&f.wrong, &f.right, 1));
                log(format!(
                    "Fixed line {}: {} → {} ({})",
                    f.index + 1,
                    f.wrong,
                    f.right,
                    f.why
                ));
                *line = fixed;
            }
            log(format!(
                "Proofread in {:.0}s: {} mis-heard word(s) fixed",
                t0.elapsed().as_secs_f64(),
                fixes.len()
            ));
        }
        let numbered = numbered;
        let system = self.system_prompt(&brief);

        let batches: Vec<(usize, usize)> = (0..lines.len())
            .step_by(self.s.batch_size)
            .map(|start| (start, (start + self.s.batch_size).min(lines.len())))
            .collect();
        let workers = self.s.parallel_requests.clamp(1, 32).min(batches.len());
        let out = Mutex::new(vec![None; lines.len()]);
        let next = AtomicUsize::new(0);
        let stop = AtomicBool::new(false);

        enum Msg {
            Log(String),
            Done(usize),
            Failed(anyhow::Error),
        }
        let mut first_err = None;
        std::thread::scope(|scope| {
            let (tx, rx) = channel::<Msg>();
            for _ in 0..workers {
                let tx = tx.clone();
                let (batches, numbered, system, out, next, stop) =
                    (&batches, &numbered, &system, &out, &next, &stop);
                scope.spawn(move || {
                    // Batches are taken in order, so a batch's predecessor has usually
                    // finished (or nearly) and its English can be shown for continuity.
                    loop {
                        if stop.load(Ordering::Relaxed) || cancel.load(Ordering::Relaxed) {
                            break;
                        }
                        let Some(&(start, end)) = batches.get(next.fetch_add(1, Ordering::SeqCst))
                        else {
                            break;
                        };
                        let log = |m: String| {
                            let _ = tx.send(Msg::Log(m));
                        };
                        match self.translate_robust(start, end, numbered, system, out, &log) {
                            Ok(()) => {
                                let _ = tx.send(Msg::Done(end - start));
                            }
                            Err(e) => {
                                stop.store(true, Ordering::Relaxed);
                                let _ = tx.send(Msg::Failed(e));
                                break;
                            }
                        }
                    }
                });
            }
            drop(tx);
            let mut done = 0;
            for msg in rx {
                match msg {
                    Msg::Log(l) => log(l),
                    Msg::Done(n) => {
                        done += n;
                        progress(done, lines.len());
                    }
                    Msg::Failed(e) => {
                        first_err.get_or_insert(e);
                    }
                }
            }
        });
        if cancel.load(Ordering::Relaxed) {
            bail!("cancelled");
        }
        if let Some(e) = first_err {
            return Err(e);
        }
        Ok(out
            .into_inner()
            .unwrap()
            .into_iter()
            .zip(lines)
            .map(|(o, l)| o.unwrap_or_else(|| l.clone()))
            .collect())
    }

    /// The transcript lines to show the model for a batch: all of it when it fits, otherwise
    /// a window around the batch.
    fn transcript_window(numbered: &[String], start: usize, end: usize) -> &[String] {
        let total: usize = numbered.iter().map(|l| l.chars().count() + 1).sum();
        if total <= MAX_TRANSCRIPT_CHARS {
            return numbered;
        }
        let avg = (total / numbered.len()).max(1);
        let half = (MAX_TRANSCRIPT_CHARS / avg / 2).max(end - start);
        let lo = start.saturating_sub(half);
        let hi = (end + half).min(numbered.len());
        &numbered[lo..hi]
    }

    fn make_brief(&self, numbered: &[String]) -> Result<String> {
        let mut transcript = String::new();
        for l in numbered {
            if transcript.len() + l.len() > MAX_TRANSCRIPT_CHARS * 3 {
                transcript.push_str("[... transcript continues ...]\n");
                break;
            }
            transcript.push_str(l);
            transcript.push('\n');
        }
        let mut user = format!(
            "Below is the Japanese transcript of a video, made by speech recognition: it \
             contains mis-heard words and has no speaker labels. It is about to be translated \
             into English subtitles. Write concise notes for the translator, in English:\n\
             1. What this is: genre, setting, situation and tone (2-4 sentences).\n\
             2. People: everyone named or recurring. Japanese name, the romanization to use, \
                gender if it can be told, role, relationships, and how they talk (polite, \
                casual, rough, childish...).\n\
             3. Glossary: recurring places, organisations, objects and jargon, each with the \
                one English rendering to use every time.\n\
             Keep it under 250 words. Be factual. Where something can't be told, say so rather than \
             guessing. Don't translate the transcript.\n\nTranscript:\n{transcript}"
        );
        if !self.s.notes.trim().is_empty() {
            user.push_str(&format!(
                "\nThe user who wants the subtitles adds:\n{}\n",
                self.s.notes.trim()
            ));
        }
        let mut body = json!({
            "model": self.s.model,
            "messages": [{"role": "user", "content": user}],
            "temperature": 0.3,
        });
        self.apply_thinking(&mut body, 3000);
        let text = self.chat(&body)?;
        let text = strip_thinking(&text).trim().to_string();
        if text.is_empty() {
            bail!("empty reply");
        }
        Ok(text)
    }

    /// Look for words the speech recognizer got wrong. Runs in chunks, in parallel; a chunk
    /// that fails just contributes no fixes.
    fn proofread(&self, numbered: &[String], brief: &str, cancel: &AtomicBool) -> Vec<Fix> {
        let chunks: Vec<(usize, usize)> = (0..numbered.len())
            .step_by(PROOFREAD_CHUNK)
            .map(|s| (s, (s + PROOFREAD_CHUNK).min(numbered.len())))
            .collect();
        let next = AtomicUsize::new(0);
        let fixes = Mutex::new(Vec::new());
        let workers = self.s.parallel_requests.clamp(1, 32).min(chunks.len());
        std::thread::scope(|scope| {
            for _ in 0..workers {
                scope.spawn(|| {
                    while !cancel.load(Ordering::Relaxed) {
                        let Some(&(start, end)) = chunks.get(next.fetch_add(1, Ordering::SeqCst))
                        else {
                            break;
                        };
                        if let Ok(f) = self.proofread_chunk(numbered, start, end, brief) {
                            fixes.lock().unwrap().extend(f);
                        }
                    }
                });
            }
        });
        let mut fixes = fixes.into_inner().unwrap();
        fixes.sort_by_key(|f| f.index);
        fixes
    }

    fn proofread_chunk(
        &self,
        numbered: &[String],
        start: usize,
        end: usize,
        brief: &str,
    ) -> Result<Vec<Fix>> {
        let mut user = String::from(
            "You are proofreading a Japanese transcript made by speech recognition. Speech \
             recognition often writes a word that sounds the same or similar but is wrong for \
             the situation (homophones such as 科学/化学, 期間/機関, 以外/意外), or garbles \
             names.\n\
             Go through the lines one by one. For each word, ask: would a person in this \
             situation actually say this? Pay attention to what is being talked about \
             (places, objects, events, names).\n\
             The recognizer hears sounds, so a real mistake always SOUNDS like what was \
             said. Never replace a word with a different-sounding word just because it would \
             make more sense; if a line is garbled beyond that, leave it alone.\n\
             Reply with JSON only: {\"fixes\": [{\"id\": <line number>, \"wrong\": \"...\", \
             \"wrong_kana\": \"<its reading in hiragana>\", \"right\": \"...\", \
             \"right_kana\": \"<its reading in hiragana>\", \"why\": \"<a few words>\"}]}. \
             \"wrong\" must be copied exactly from the line and kept short (just the mis-heard \
             word or phrase). Only list words you are confident were mis-recognised; an empty list is \
             fine.\n",
        );
        if !brief.is_empty() {
            user.push_str("\nNotes on the video:\n");
            user.push_str(brief);
            user.push('\n');
        }
        if !self.s.notes.trim().is_empty() {
            user.push_str("\nNotes from the user:\n");
            user.push_str(self.s.notes.trim());
            user.push('\n');
        }
        user.push_str("\nTranscript:\n");
        for l in &numbered[start..end] {
            user.push_str(l);
            user.push('\n');
        }
        let mut body = json!({
            "model": self.s.model,
            "messages": [{"role": "user", "content": user}],
            "temperature": 0.2,
        });
        // Thinking doesn't help here: tested, the model reasons in circles without answering.
        body["chat_template_kwargs"] = json!({"enable_thinking": false});
        body["max_tokens"] = json!(2000);
        Ok(parse_fixes(&self.chat(&body)?, numbered, start, end))
    }

    /// Translate lines `start..end` into `out`. If the model drops or garbles lines, retry,
    /// then split the range in half, and in the very worst case keep the Japanese line.
    fn translate_robust(
        &self,
        start: usize,
        end: usize,
        numbered: &[String],
        system: &str,
        out: &Mutex<Vec<Option<String>>>,
        log: &dyn Fn(String),
    ) -> Result<()> {
        let mut last_err = None;
        for attempt in 0..2 {
            match self.translate_batch(start, end, numbered, system, out, attempt > 0) {
                Ok(v) => {
                    let mut out = out.lock().unwrap();
                    for (slot, en) in out[start..end].iter_mut().zip(v) {
                        *slot = Some(en);
                    }
                    return Ok(());
                }
                // A network or server error won't be fixed by splitting the batch.
                Err(BatchError::Fatal(e)) => return Err(e),
                Err(BatchError::BadOutput(e)) => {
                    log(format!("LLM output for lines {}-{end} rejected ({e}); retrying", start + 1));
                    last_err = Some(e);
                }
            }
        }
        if end - start == 1 {
            log(format!(
                "Gave up translating line {}: {}",
                start + 1,
                last_err.map(|e| e.to_string()).unwrap_or_default()
            ));
            return Ok(());
        }
        let mid = start + (end - start) / 2;
        self.translate_robust(start, mid, numbered, system, out, log)?;
        self.translate_robust(mid, end, numbered, system, out, log)
    }

    fn system_prompt(&self, brief: &str) -> String {
        let mut p = String::from(
            "You are an expert Japanese-to-English subtitle translator. You are given the \
             Japanese transcript of a video and write its English subtitles.\n\
             The transcript comes from automatic speech recognition: expect mis-heard words \
             (often homophones), missing punctuation, and no speaker labels. Work out what was \
             really said from context, and translate that.\n\
             Each numbered line is one subtitle, shown while it is being spoken.\n\
             Guidelines:\n\
             - Write natural, idiomatic, concise English, like professional subtitles. Convey \
               meaning, tone, register and each speaker's voice, not a word-for-word gloss. Use \
               contractions in casual speech.\n\
             - Japanese leaves out subjects and objects. Infer who is doing what to whom from \
               the context and the notes.\n\
             - A sentence often runs over several lines. Read the whole sentence before \
               translating any part of it, so each line's English fits with its neighbours and \
               the lines read smoothly one after another. Keep each line's own content on that \
               line; only move a word to the neighbouring line when English word order truly \
               needs it, and never repeat content on two lines.\n\
             - Exactly one English entry per line id. Never skip an id.\n\
             - Keep names and terms consistent, following the notes.\n\
             - Romanize Japanese names (Hepburn) and keep them in the order they are spoken.\n",
        );
        if self.s.keep_honorifics {
            p.push_str("- Keep honorifics attached to names (-san, -kun, -chan, -sama, -senpai, -sensei).\n");
        } else {
            p.push_str("- Drop honorifics, or render them naturally in English where they matter.\n");
        }
        p.push_str(
            "- Lines that are only a filler, gasp or noise (えっ, あの, うん) get a short English \
               equivalent (\"Huh?\", \"Um,\", \"Yeah.\").\n\
             - No translator's notes, explanations or brackets in the subtitles.\n\
             - Output only JSON, no commentary.",
        );
        if !self.s.notes.trim().is_empty() {
            p.push_str("\n\nNotes from the user about this video:\n");
            p.push_str(self.s.notes.trim());
        }
        if !brief.is_empty() {
            p.push_str("\n\nTranslator's notes, written after reading the whole transcript:\n");
            p.push_str(brief);
        }
        p
    }

    fn translate_batch(
        &self,
        start: usize,
        end: usize,
        numbered: &[String],
        system: &str,
        out: &Mutex<Vec<Option<String>>>,
        strict: bool,
    ) -> Result<Vec<String>, BatchError> {
        let window = Self::transcript_window(numbered, start, end);
        let mut user = String::from("Japanese transcript:\n");
        for l in window {
            user.push_str(l);
            user.push('\n');
        }
        // Everything above stays the same between batches; only what follows changes.
        user.push_str("\n---\n");

        let recent: Vec<String> = {
            let out = out.lock().unwrap();
            (start.saturating_sub(RECENT_LINES)..start)
                .filter_map(|i| out[i].as_ref().map(|en| format!("[{}] {en}", i + 1)))
                .collect()
        };
        if !recent.is_empty() {
            user.push_str("Your English for the lines just before (continue from it):\n");
            user.push_str(&recent.join("\n"));
            user.push_str("\n\n");
        }
        let (first, last) = (start + 1, end);
        user.push_str(&format!("Now translate lines [{first}] to [{last}]."));
        if end < numbered.len() {
            user.push_str(&format!(
                " Line [{}] and later will be translated afterwards, so a sentence that \
                 continues there should flow into it.",
                end + 1
            ));
        }
        user.push_str(&format!(
            "\nReply with exactly this JSON shape, one entry for every id from {first} to {last}:\n\
             {{\"lines\": [{{\"id\": {first}, \"ja\": \"<that line's Japanese, copied>\", \"en\": \"...\"}}, ...]}}\n\
             Copying each Japanese line keeps every translation on its own line."
        ));
        if strict {
            user.push_str("\nYour previous reply was invalid. Output the JSON object only, with every id.");
        }

        let mut body = json!({
            "model": self.s.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": self.s.temperature,
        });
        self.apply_thinking(&mut body, 8192);

        let content = self.chat(&body).map_err(BatchError::Fatal)?;
        let source: Vec<&str> = numbered[start..end]
            .iter()
            .map(|l| line_text(l))
            .collect();
        parse_reply(&content, first, &source).map_err(BatchError::BadOutput)
    }

    fn apply_thinking(&self, body: &mut Value, max_tokens: u32) {
        if self.s.disable_thinking {
            body["chat_template_kwargs"] = json!({"enable_thinking": false});
            body["max_tokens"] = json!(max_tokens);
        }
    }

    fn chat(&self, body: &Value) -> Result<String> {
        let mut req = self.agent.post(endpoint(&self.s.base_url, "chat/completions"));
        if !self.s.api_key.is_empty() {
            req = req.header("Authorization", format!("Bearer {}", self.s.api_key));
        }
        let mut resp = req.send_json(body).context("LLM request failed")?;
        let status = resp.status();
        let text = resp.body_mut().with_config().limit(64 << 20).read_to_string()?;
        if !status.is_success() {
            bail!("LLM server returned {status}: {}", text.trim());
        }
        let v: Value = serde_json::from_str(&text).context("LLM server did not return JSON")?;
        v["choices"][0]["message"]["content"]
            .as_str()
            .map(String::from)
            .ok_or_else(|| anyhow!("LLM reply had no message content: {text}"))
    }
}

/// "[12] text" → "text"
fn line_text(numbered: &str) -> &str {
    numbered.split_once("] ").map_or(numbered, |(_, t)| t)
}

struct Fix {
    index: usize,
    wrong: String,
    right: String,
    why: String,
}

const MIN_SOUND_SIMILARITY: f64 = 0.6;

/// 1 - (edit distance / length) between two kana readings, treating katakana as hiragana
/// and ignoring long-vowel marks and punctuation.
fn sound_similarity(a: &str, b: &str) -> f64 {
    let norm = |s: &str| -> Vec<char> {
        s.chars()
            .map(|c| match c {
                'ァ'..='ヶ' => char::from_u32(c as u32 - 0x60).unwrap_or(c),
                _ => c,
            })
            .filter(|c| c.is_alphanumeric() && *c != 'ー')
            .collect()
    };
    let (a, b) = (norm(a), norm(b));
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for (i, ca) in a.iter().enumerate() {
        let mut cur = vec![i + 1; b.len() + 1];
        for (j, cb) in b.iter().enumerate() {
            cur[j + 1] = (prev[j] + usize::from(ca != cb)).min(prev[j + 1] + 1).min(cur[j] + 1);
        }
        prev = cur;
    }
    1.0 - prev[b.len()] as f64 / a.len().max(b.len()) as f64
}

/// A reply cut off by the token limit: keep the fixes that were completed.
fn salvage_fixes(json: &str) -> Option<Value> {
    let ends: Vec<usize> = json.match_indices('}').map(|(i, _)| i).collect();
    for &end in ends.iter().rev().take(64) {
        if let Ok(v) = serde_json::from_str::<Value>(&format!("{}]}}", &json[..=end])) {
            return Some(v);
        }
    }
    None
}

/// Keep only fixes that point at a line in range and whose "wrong" text is really there.
fn parse_fixes(content: &str, numbered: &[String], start: usize, end: usize) -> Vec<Fix> {
    let content = strip_thinking(content);
    let (Some(a), Some(b)) = (content.find('{'), content.rfind('}')) else {
        return Vec::new();
    };
    let v = match serde_json::from_str::<Value>(&content[a..=b.max(a)]) {
        Ok(v) => v,
        Err(_) => match salvage_fixes(&content[a..]) {
            Some(v) => v,
            None => return Vec::new(),
        },
    };
    let mut out = Vec::new();
    for f in v["fixes"].as_array().into_iter().flatten() {
        let id = f["id"].as_u64().or_else(|| f["id"].as_str().and_then(|s| s.parse().ok()));
        let (Some(id), Some(wrong), Some(right)) = (id, f["wrong"].as_str(), f["right"].as_str())
        else {
            continue;
        };
        let index = id as usize;
        if index == 0 || index - 1 < start || index > end {
            continue;
        }
        let index = index - 1;
        if wrong.is_empty() || wrong == right || !line_text(&numbered[index]).contains(wrong) {
            continue;
        }
        // A mis-hearing sounds like the truth. Drop "fixes" that swap in a different-sounding
        // word: those are the model guessing at meaning, not correcting the recognizer.
        let (Some(wk), Some(rk)) = (f["wrong_kana"].as_str(), f["right_kana"].as_str()) else {
            continue;
        };
        if sound_similarity(wk, rk) < MIN_SOUND_SIMILARITY {
            continue;
        }
        out.push(Fix {
            index,
            wrong: wrong.to_string(),
            right: right.to_string(),
            why: f["why"].as_str().unwrap_or("").to_string(),
        });
    }
    out
}

enum BatchError {
    Fatal(anyhow::Error),
    BadOutput(anyhow::Error),
}

/// Pull `{"lines":[{"id","en"}]}` out of a reply that may also contain reasoning or code
/// fences, and check every id is present.
fn strip_thinking(content: &str) -> &str {
    match content.rfind("</think>") {
        Some(i) => &content[i + "</think>".len()..],
        None => content,
    }
}

/// Fraction of `b`'s letters (kana, kanji, latin, digits) that also appear in `a`.
fn similarity(a: &str, b: &str) -> f64 {
    let mut pool: Vec<char> = a.chars().filter(|c| c.is_alphanumeric()).collect();
    let want: Vec<char> = b.chars().filter(|c| c.is_alphanumeric()).collect();
    if want.is_empty() {
        return 1.0;
    }
    let mut hit = 0;
    for c in &want {
        if let Some(i) = pool.iter().position(|p| p == c) {
            pool.swap_remove(i);
            hit += 1;
        }
    }
    hit as f64 / want.len().max(pool.len() + hit) as f64
}

/// `source[i]` is the Japanese for id `first + i`. Each reply entry echoes its Japanese line;
/// if an echo doesn't match its id's line, the model has slipped (typically merging two
/// lines and shifting everything after by one), so the reply is rejected.
fn parse_reply(content: &str, first: usize, source: &[&str]) -> Result<Vec<String>> {
    let last = first + source.len() - 1;
    let content = strip_thinking(content);
    let start = content
        .find(['{', '['])
        .ok_or_else(|| anyhow!("no JSON in reply"))?;
    let end = content
        .rfind(['}', ']'])
        .filter(|&e| e > start)
        .ok_or_else(|| anyhow!("no JSON in reply"))?;
    let v: Value = serde_json::from_str(&content[start..=end]).context("reply is not valid JSON")?;
    let items = v
        .get("lines")
        .or_else(|| v.get("translations"))
        .unwrap_or(&v)
        .as_array()
        .ok_or_else(|| anyhow!("reply has no \"lines\" array"))?;

    let mut by_id: HashMap<usize, (Option<String>, String)> = HashMap::new();
    for item in items {
        let id = item["id"]
            .as_u64()
            .map(|n| n as usize)
            .or_else(|| item["id"].as_str().and_then(|s| s.trim().parse().ok()));
        let en = item["en"].as_str().or_else(|| item["text"].as_str());
        let ja = item["ja"].as_str().map(String::from);
        if let (Some(id), Some(en)) = (id, en) {
            by_id.insert(id, (ja, en.trim().to_string()));
        }
    }
    (first..=last)
        .zip(source)
        .map(|(id, src)| {
            let (ja, en) = by_id.remove(&id).ok_or_else(|| anyhow!("line {id} missing"))?;
            if let Some(ja) = ja
                && similarity(&ja, src) < 0.5
            {
                bail!("line {id} is out of step: it echoed \"{ja}\" instead of \"{src}\"");
            }
            Ok(en)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_reply_with_thinking_and_fences() {
        let reply = "<think>hmm {not json}</think>\n```json\n{\"lines\": [{\"id\": 2, \"en\": \"Bye.\"}, {\"id\": \"1\", \"en\": \" Hi. \"}]}\n```";
        assert_eq!(parse_reply(reply, 1, &["やあ", "じゃあ"]).unwrap(), vec!["Hi.", "Bye."]);
    }

    #[test]
    fn rejects_missing_lines() {
        let reply = "{\"lines\": [{\"id\": 31, \"en\": \"Hi.\"}]}";
        assert!(parse_reply(reply, 31, &["a", "b"]).is_err());
        assert_eq!(parse_reply(reply, 31, &["a"]).unwrap(), vec!["Hi."]);
    }

    #[test]
    fn keeps_only_real_fixes() {
        let numbered: Vec<String> = ["[1] ねえ", "[2] 昨日の講演で拾った猫"].map(String::from).to_vec();
        let reply = r#"{"fixes": [
            {"id": 2, "wrong": "講演", "wrong_kana": "こうえん", "right": "公園", "right_kana": "こうえん", "why": "a cat in a park"},
            {"id": 2, "wrong": "猫", "wrong_kana": "ねこ", "right": "犬", "right_kana": "いぬ", "why": "sounds different"},
            {"id": 2, "wrong": "教室", "right": "部屋", "why": "not in the line"},
            {"id": 9, "wrong": "ねえ", "right": "ね", "why": "out of range"}]}"#;
        let f = parse_fixes(reply, &numbered, 0, 2);
        assert_eq!(f.len(), 1);
        assert_eq!((f[0].index, f[0].right.as_str()), (1, "公園"));
    }

    #[test]
    fn compares_sounds() {
        assert_eq!(sound_similarity("こうえん", "コウエン"), 1.0);
        assert!(sound_similarity("まれーしあ", "こんびに") < MIN_SOUND_SIMILARITY);
        assert!(sound_similarity("かがく", "かがく") >= MIN_SOUND_SIMILARITY);
        assert!(sound_similarity("いがい", "いかい") >= MIN_SOUND_SIMILARITY);
    }

    #[test]
    fn salvages_truncated_fixes() {
        let numbered: Vec<String> = ["[1] 先ほどが言っている", "[2] 映画の気温"].map(String::from).to_vec();
        let reply = r#"```json
{"fixes": [{"id": 1, "wrong": "先ほどが", "wrong_kana": "さきほどが", "right": "先ほどから", "right_kana": "さきほどから", "why": "particle"},
  {"id": 2, "wrong": "映画", "right": "野外", "why": "homophone of"#;
        let f = parse_fixes(reply, &numbered, 0, 2);
        assert_eq!(f.len(), 1);
        assert_eq!(f[0].right, "先ほどから");
    }

    #[test]
    fn rejects_shifted_lines() {
        let src = ["ていうかさ、先輩って", "ハルカのこと好きなんじゃないの", "は？"];
        let good = r#"{"lines": [{"id": 5, "ja": "ていうかさ、先輩って", "en": "And Senpai..."},
            {"id": 6, "ja": "ハルカのこと好きなんじゃないの？", "en": "likes you, doesn't he?"},
            {"id": 7, "ja": "は?", "en": "Huh?"}]}"#;
        assert!(parse_reply(good, 5, &src).is_ok());
        let shifted = r#"{"lines": [{"id": 5, "ja": "ていうかさ、先輩ってハルカのこと好きなんじゃないの", "en": "Doesn't Senpai like you?"},
            {"id": 6, "ja": "は？", "en": "Huh?"}, {"id": 7, "ja": "何言ってんの", "en": "What?"}]}"#;
        assert!(parse_reply(shifted, 5, &src).is_err());
    }
}
