// No console window in release builds on Windows.
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod asr;
mod audio;
mod cohere;
mod gui;
mod mel;
mod models;
mod pipeline;
mod srt;
mod translate;

use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();

    // `kotoba-subs --asr-bench manifest.jsonl out.jsonl [cohere|kotoba]`: transcription
    // only, for bench/.
    if args.first().map(String::as_str) == Some("--asr-bench") && (3..=4).contains(&args.len()) {
        let model = match args.get(3) {
            Some(name) => pipeline::AsrModel::parse(name).ok_or_else(|| anyhow::anyhow!("unknown model {name}"))?,
            None => pipeline::AsrModel::default(),
        };
        return run_asr_bench(Path::new(&args[1]), Path::new(&args[2]), model);
    }

    // `kotoba-subs --cohere-check ref.safetensors clip.wav`: compare the Cohere port with a
    // transformers dump (bench/cohere/dump_reference.py).
    if args.first().map(String::as_str) == Some("--cohere-check") && args.len() == 3 {
        return cohere_check(Path::new(&args[1]), Path::new(&args[2]));
    }

    // `kotoba-subs --cli video.mkv ...` runs without a window, printing progress.
    if args.first().map(String::as_str) == Some("--cli") {
        return run_cli(args[1..].iter().map(PathBuf::from).collect());
    }

    // Files given on the command line (or dropped onto the .exe) start straight away.
    let initial: Vec<PathBuf> = args.into_iter().map(PathBuf::from).collect();
    let options = eframe::NativeOptions {
        viewport: eframe::egui::ViewportBuilder::default()
            .with_title("Kotoba Subs")
            .with_inner_size([760.0, 620.0])
            .with_min_inner_size([520.0, 420.0])
            .with_drag_and_drop(true),
        ..Default::default()
    };
    eframe::run_native(
        "Kotoba Subs",
        options,
        Box::new(move |cc| Ok(Box::new(gui::App::new(cc, initial)))),
    )
    .map_err(|e| anyhow::anyhow!("{e}"))
}

fn run_cli(files: Vec<PathBuf>) -> anyhow::Result<()> {
    let settings: pipeline::Settings = gui::load_settings();
    let (device, label) = pipeline::pick_device();
    eprintln!("{} on {label}", settings.asr.label());
    let mut worker = pipeline::Worker::new(device);
    let cancel = AtomicBool::new(false);
    let mut failed = false;
    for f in files {
        eprintln!("== {}", f.display());
        let mut last_stage = String::new();
        let r = worker.run(&f, &settings, &cancel, &mut |e| match e {
            pipeline::Event::Log(l) => eprintln!("{l}"),
            pipeline::Event::Progress(stage, frac) => {
                if stage != last_stage {
                    eprintln!("{stage}...");
                    last_stage = stage;
                } else if frac > 0.0 {
                    eprint!("\r  {:5.1}%", frac * 100.0);
                }
            }
            _ => {}
        });
        eprintln!();
        match r {
            Ok(p) => eprintln!("Wrote {}", p.display()),
            Err(e) => {
                eprintln!("Error: {e:#}");
                failed = true;
            }
        }
    }
    if failed {
        std::process::exit(1);
    }
    Ok(())
}

/// Reads `{"id": ..., "path": ...}` lines and writes `{"id", "text", "secs"}` lines, where
/// `secs` is the time spent transcribing (audio decoding included, model loading not).
fn run_asr_bench(manifest: &Path, out: &Path, model: pipeline::AsrModel) -> anyhow::Result<()> {
    let (device, label) = pipeline::pick_device();
    eprintln!("{} on {label}", model.label());
    let mut worker = pipeline::Worker::new(device);
    let cancel = AtomicBool::new(false);
    let mut out = std::io::BufWriter::new(std::fs::File::create(out)?);
    let mut loaded = false;
    for line in std::io::BufReader::new(std::fs::File::open(manifest)?).lines() {
        let line = line?;
        if line.trim().is_empty() {
            continue;
        }
        let item: serde_json::Value = serde_json::from_str(line.trim_start_matches('\u{feff}'))?;
        let path = PathBuf::from(item["path"].as_str().unwrap_or_default());
        if !loaded {
            // Load (and if needed download) the model outside the timed region.
            let _ = worker.transcribe(&path, model, &cancel, &mut |_| {});
            loaded = true;
        }
        let t0 = std::time::Instant::now();
        let cues = worker.transcribe(&path, model, &cancel, &mut |_| {})?;
        let secs = t0.elapsed().as_secs_f64();
        let text: String = cues.iter().map(|c| c.text.as_str()).collect();
        let row = serde_json::json!({"id": item["id"], "text": text, "secs": secs});
        writeln!(out, "{row}")?;
    }
    out.flush()?;
    Ok(())
}

fn cohere_check(reference: &Path, wav: &Path) -> anyhow::Result<()> {
    use candle_core::{DType, IndexOp, Tensor};
    let (device, label) = pipeline::pick_device();
    eprintln!("device: {label}");
    let dir = models::ensure_repo(cohere::REPO, cohere::FILES, &mut |f, d, t| {
        eprint!("\r{f}: {} MB{}", d >> 20, t.map(|t| format!(" / {} MB", t >> 20)).unwrap_or_default())
    })?;
    eprintln!();
    let mut tr = cohere::Transcriber::load(&dir, &device)?;
    let r = candle_core::safetensors::load(reference, &candle_core::Device::Cpu)?;
    let pcm = audio::load_pcm(wav)?;
    let chunks = cohere::audio::split_chunks(&pcm);
    let mask = r["attention_mask"].to_dtype(DType::F32)?.sum(1)?.to_vec1::<f32>()?;
    println!("chunks: ours {}, reference {}", chunks.len(), mask.len());
    let diff = |name: &str, ours: &Tensor, theirs: &Tensor| -> anyhow::Result<()> {
        let ours = ours.to_device(&candle_core::Device::Cpu)?.to_dtype(DType::F32)?;
        let theirs = theirs.to_dtype(DType::F32)?;
        let n = ours.dim(0)?.min(theirs.dim(0)?);
        let (a, b) = (ours.narrow(0, 0, n)?, theirs.narrow(0, 0, n)?);
        let d = (&a - &b)?.abs()?;
        let rows = d.flatten_from(1)?.max(1)?.to_vec1::<f32>()?;
        let (worst, max) = rows.iter().copied().enumerate().fold((0, 0f32), |m, (i, v)| if v > m.1 { (i, v) } else { m });
        let mean = d.mean_all()?.to_scalar::<f32>()?;
        let scale = b.abs()?.flatten_all()?.max(0)?.to_scalar::<f32>()?;
        println!("  {name:<16} rows ours {} / ref {}  max|diff| {max:.3e} at row {worst}  mean {mean:.2e}  (max|ref| {scale:.3e})", ours.dim(0)?, theirs.dim(0)?);
        Ok(())
    };
    for (i, &(s, e)) in chunks.iter().enumerate() {
        println!("chunk {i}: samples {s}..{e}, frames ours {} / ref {}", (e - s) / 160, mask.get(i).copied().unwrap_or(0.0));
        let feats = tr.features(&pcm[s..e])?;
        let frames = feats.dim(1)?;
        diff("features", &feats.i(0)?, &r["input_features"].i(i)?)?;
        // The rest runs on the reference's own features, to isolate each stage.
        let ref_feats = r["input_features"].i(i)?.narrow(0, 0, frames)?.unsqueeze(0)?;
        let ref_feats = ref_feats.to_device(&device)?.to_dtype(if device.is_cuda() { DType::BF16 } else { DType::F32 })?;
        let enc = tr.model_encoder_forward(&ref_feats)?;
        let n_out = enc.hidden.dim(1)?;
        diff("encoder block 8", &enc.timestamp_states.i(0)?, &r["encoder_block_8"].i(i)?.narrow(0, 0, n_out)?)?;
        diff("encoder out", &enc.hidden.i(0)?, &r["encoder_out"].i(i)?.narrow(0, 0, n_out)?)?;
        let (tokens, _, _) = tr.run_chunk(&pcm[s..e])?;
        let reference: Vec<u32> = r["sequences"].i(i)?.to_vec1::<i64>()?.into_iter().skip(6).map(|t| t as u32).take_while(|&t| t != 3 && t != 2).collect();
        let same = tokens.iter().zip(&reference).take_while(|(a, b)| a == b).count();
        println!("  tokens: ours {}, ref {}, identical prefix {same}", tokens.len(), reference.len());
    }
    let segs = tr.transcribe(&pcm, &mut |_| {}, &std::sync::atomic::AtomicBool::new(false))?;
    for s in segs.iter().take(12) {
        println!("  [{:7.2} - {:7.2}] {}", s.start, s.end, s.text);
    }
    Ok(())
}
