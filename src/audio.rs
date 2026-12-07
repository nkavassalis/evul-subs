//! Audio extraction: turn any video/audio file into 16 kHz mono f32 PCM using ffmpeg.

use anyhow::{Context, Result, bail};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

pub const SAMPLE_RATE: usize = 16_000;

/// Look for ffmpeg next to our own executable first (so it can be shipped alongside),
/// then fall back to whatever is on PATH.
pub fn ffmpeg_path() -> PathBuf {
    let exe_name = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
    if let Ok(exe) = std::env::current_exe()
        && let Some(dir) = exe.parent()
    {
        let local = dir.join(exe_name);
        if local.is_file() {
            return local;
        }
    }
    PathBuf::from(exe_name)
}

pub fn hide_console(cmd: &mut Command) {
    #[cfg(windows)]
    {
        use std::os::windows::process::CommandExt;
        const CREATE_NO_WINDOW: u32 = 0x0800_0000;
        cmd.creation_flags(CREATE_NO_WINDOW);
    }
    #[cfg(not(windows))]
    let _ = cmd;
}

/// Decode the first audio track of `input` to 16 kHz mono f32 samples.
pub fn load_pcm(input: &Path) -> Result<Vec<f32>> {
    let mut cmd = Command::new(ffmpeg_path());
    cmd.arg("-nostdin")
        .args(["-hide_banner", "-loglevel", "error"])
        .arg("-i")
        .arg(input)
        .args(["-vn", "-map", "0:a:0", "-ac", "1", "-ar", "16000", "-f", "f32le", "-"])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    hide_console(&mut cmd);

    let mut child = cmd.spawn().context(
        "could not start ffmpeg. Install it and add it to PATH, or put ffmpeg.exe next to this program",
    )?;

    // Drain stderr on another thread so ffmpeg can never block on a full pipe.
    let mut stderr = child.stderr.take().unwrap();
    let err_thread = std::thread::spawn(move || {
        let mut s = String::new();
        let _ = stderr.read_to_string(&mut s);
        s
    });

    let mut bytes = Vec::new();
    child
        .stdout
        .take()
        .unwrap()
        .read_to_end(&mut bytes)
        .context("reading ffmpeg output")?;
    let status = child.wait()?;
    let err = err_thread.join().unwrap_or_default();
    if !status.success() {
        bail!("ffmpeg failed ({status}): {}", err.trim());
    }
    if bytes.is_empty() {
        bail!("no audio track found in {}", input.display());
    }

    Ok(bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|b| f32::from_le_bytes(*b))
        .collect())
}
