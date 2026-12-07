// No console window in release builds on Windows.
#![cfg_attr(all(windows, not(debug_assertions)), windows_subsystem = "windows")]

mod asr;
mod audio;
mod gui;
mod mel;
mod models;
mod pipeline;
mod srt;
mod translate;

use std::path::PathBuf;
use std::sync::atomic::AtomicBool;

fn main() -> anyhow::Result<()> {
    let args: Vec<String> = std::env::args().skip(1).collect();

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
    eprintln!("Whisper device: {label}");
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
