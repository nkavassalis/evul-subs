# Kotoba Subs

**Drag a Japanese video in, get English subtitles out.**

Kotoba Subs is a small Windows app (Rust, CUDA) that transcribes Japanese speech with
[Kotoba-Whisper v2.2](https://huggingface.co/kotoba-tech/kotoba-whisper-v2.2) on your GPU
and translates it with a local LLM of your choice. It writes `movie.en.srt`, plus the
Japanese transcript as `movie.ja.srt`, next to the video. Everything runs on your own
hardware.

```
movie.mkv ─ffmpeg─▶ 16 kHz audio ─Kotoba-Whisper (CUDA)─▶ timed Japanese lines
                                                                   │
            ┌──────────── LLM (any OpenAI-compatible server) ──────┘
            ▼
    translator's notes ─▶ proofread ─▶ parallel batches ─▶ movie.en.srt
```

## Features

- **Drag and drop** videos, audio files or whole folders onto the window, or onto the exe.
  Files are processed in a queue.
- **Fast, accurate Japanese ASR.** Kotoba-Whisper is a Japanese-specialised distillation of
  Whisper large-v3, run natively in Rust through [candle](https://github.com/huggingface/candle)
  with no Python. On an RTX 5070 Ti, 24 s of audio transcribes in about a second.
- **Translation that sees the whole video**:
  - The model first reads the entire transcript and writes *translator's notes*: setting,
    who's who (gender, relationships, how they talk), and a glossary.
  - A **proofread pass** fixes words the speech recognizer mis-heard (講演 "lecture" →
    公園 "park" when the conversation is about finding a stray cat). The model has to give
    the reading of both words in kana, and a fix is only accepted if they sound alike.
    That stops it "correcting" a word into something that merely makes more sense. Every
    fix is logged, and the `.ja.srt` keeps the original transcript.
  - Each batch is then translated with those notes and the full transcript in view, so a
    sentence that runs across several cues reads as one sentence.
  - Each English line comes back with its Japanese line copied next to it. If the copy
    doesn't match, the reply is rejected and retried, so subtitles never drift out of sync
    with the speech.
  - Batches run in parallel (4 by default). The transcript part of every prompt is
    identical, so servers with prefix caching (vLLM, SGLang, llama.cpp) only process it once.
- **Re-translate without re-transcribing.** Drop a `.ja.srt` and only the translation runs.
  This is handy for trying another model or adding character names to the notes.
- **Bring your own LLM.** Anything that speaks the OpenAI chat API works: vLLM, SGLang,
  llama.cpp `llama-server`, Ollama, LM Studio, TensorRT-LLM, or a hosted API.

## Requirements

- Windows 10/11 with an NVIDIA GPU. The Whisper model's weights take 3 GB of VRAM (f32).
  CPU-only builds also work, on any OS, just slower.
- [ffmpeg](https://ffmpeg.org) on PATH (`winget install Gyan.FFmpeg`), or `ffmpeg.exe`
  next to `kotoba-subs.exe`.
- An OpenAI-compatible LLM server. A large instruction model with good Japanese gives the
  best results (Qwen3-class or similar).
- About 3 GB of disk for the Whisper model. It downloads from Hugging Face on first run to
  `%LOCALAPPDATA%\kotoba-subs`.

## Usage

1. Start `kotoba-subs.exe`.
2. Open **Translation settings**, enter your server URL (e.g. `http://my-gpu-box:8000/v1`),
   and press **Refresh** to pick a model.
3. Drop videos on the window. Progress and the translator's notes appear in the log.

Options:

| Setting | What it does |
| --- | --- |
| Save to | Output folder. Defaults to the video's folder. |
| English file name | `movie.en.srt` (default; VLC, mpv, MPC-HC, Plex and Jellyfin pick it up and label it English) or `movie.srt` for players that need an exact name match. |
| Also save the Japanese transcript | Writes `movie.ja.srt`. Drop it back in later to re-translate. |
| Notes for the translator | Show title, character names (`佐藤ハルカ = Haruka Sato`), terms. Names are where machine translation slips most, so a line or two here helps a lot. |
| Keep honorifics | `Takumi-senpai` versus `Takumi`. |
| Fix mis-heard words before translating | The proofread pass. On by default; adds a few seconds. |
| Turn off model "thinking" | For reasoning models. Thinking can be a little better, but on a single DGX Spark it was about 8× slower. |
| Lines per request / Parallel requests | Batch size, and how many batches go to the server at once. |

Settings are saved to `%APPDATA%\kotoba-subs\config\settings.json`.

Command line: `kotoba-subs.exe --cli movie.mkv [more files...]` runs the same pipeline
without a window, using the saved settings.

## Building

```powershell
# Windows + CUDA: needs Rust, the CUDA toolkit and Visual Studio Build Tools (C++).
powershell -ExecutionPolicy Bypass -File scripts\build-windows.ps1
# → target\release\kotoba-subs.exe (or the -TargetDir you pass)
```

```sh
# CPU only, any OS
cargo build --release --no-default-features
```

**GPU architecture.** candle compiles its CUDA kernels at build time for
`CUDA_COMPUTE_CAP`. The build script defaults to `80` (compute_80 PTX), which the driver
JIT-compiles for newer GPUs on first run and then caches. That is how RTX 50-series
(Blackwell, sm_120) cards work with CUDA 12.6. With CUDA 12.8 or newer you can build
natively: `-ComputeCap 120`. Note that compute_90 PTX does *not* JIT on Blackwell.

## How it works

| Stage | Code | Notes |
| --- | --- | --- |
| Audio | `src/audio.rs` | ffmpeg → 16 kHz mono f32 |
| Features | `src/mel.rs` | 128-bin Slaney mel filterbank (matches Whisper's) |
| ASR | `src/asr.rs` | 30 s windows with timestamp tokens and OpenAI's timestamp rules; seeks to the last complete segment; temperature fallback on repetitive or low-confidence output; silent windows skipped |
| Translation | `src/translate.rs` | Notes pass, then batched JSON translation with an alignment check, retries and batch splitting |
| Output | `src/srt.rs`, `src/pipeline.rs` | Cue tidy-up (merge repeats, fix overlaps), UTF-8 with BOM |
| GUI | `src/gui.rs` | egui/eframe, with a worker thread so the window stays responsive |

## Limitations

- Kotoba-Whisper v2.2's Python pipeline also does speaker diarization (pyannote) and
  punctuation restoration. Neither is ported. The LLM copes without punctuation, but it
  has to infer who is speaking.
- Translation quality depends on the LLM. The pipeline gives it every advantage it can
  (full context, notes, alignment checks), but puns and wordplay will still get lost.
- Only Japanese → English for now. The language is a single token in `src/asr.rs` and a
  few words in the prompts, if you want to adapt it.

## License

MIT. See [LICENSE](LICENSE). Kotoba-Whisper is Apache-2.0 and is downloaded at run time,
not redistributed.
