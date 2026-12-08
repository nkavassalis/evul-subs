//! Downloads the Kotoba-Whisper weights from Hugging Face on first use.

use anyhow::{Context, Result, bail};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::time::Duration;

pub const WHISPER_REPO: &str = "kotoba-tech/kotoba-whisper-v2.2";
const WHISPER_FILES: &[&str] = &[
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "model.safetensors",
];

/// The app's folder for one kind of file (`pick` chooses config, data, ...). The app was
/// called Kotoba Subs at first; that folder is moved to the new name the first time it's
/// needed, so settings and downloaded models carry over. If moving fails, it stays in use.
pub fn app_dir(pick: fn(&directories::ProjectDirs) -> &std::path::Path) -> Option<PathBuf> {
    let new = directories::ProjectDirs::from("", "", "evul-subs")?;
    let new = pick(&new).to_path_buf();
    if !new.exists()
        && let Some(old) = directories::ProjectDirs::from("", "", "kotoba-subs")
        && pick(&old).exists()
    {
        let old = pick(&old).to_path_buf();
        let moved = new.parent().is_some_and(|p| std::fs::create_dir_all(p).is_ok())
            && std::fs::rename(&old, &new).is_ok();
        if !moved {
            return Some(old);
        }
        // On Windows the old folder was <AppData>\kotoba-subs\{config,data}; drop the
        // now-empty parent. remove_dir only ever removes an empty directory.
        if let Some(parent) = old.parent().filter(|p| p.ends_with("kotoba-subs")) {
            let _ = std::fs::remove_dir(parent);
        }
    }
    Some(new)
}

pub fn data_dir() -> PathBuf {
    app_dir(|d| d.data_local_dir()).unwrap_or_else(|| PathBuf::from("."))
}

pub fn ensure_whisper(progress: &mut dyn FnMut(&str, u64, Option<u64>)) -> Result<PathBuf> {
    ensure_repo(WHISPER_REPO, WHISPER_FILES, progress)
}

/// Ensures every listed file of a Hugging Face repo exists locally and returns the directory
/// that holds them. `progress` receives (file name, bytes done, total bytes if known).
pub fn ensure_repo(
    repo: &str,
    files: &[&str],
    progress: &mut dyn FnMut(&str, u64, Option<u64>),
) -> Result<PathBuf> {
    let dir = data_dir().join("models").join(repo.replace('/', "--"));
    for file in files {
        let dest = dir.join(file);
        if !dest.is_file() {
            if let Some(parent) = dest.parent() {
                std::fs::create_dir_all(parent).with_context(|| format!("creating {}", parent.display()))?;
            }
            let url = format!("https://huggingface.co/{repo}/resolve/main/{file}");
            download(&url, &dest, &mut |done, total| progress(file, done, total))
                .with_context(|| format!("downloading {url}"))?;
        }
    }
    Ok(dir)
}

fn download(url: &str, dest: &Path, progress: &mut dyn FnMut(u64, Option<u64>)) -> Result<()> {
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_connect(Some(Duration::from_secs(30)))
        .timeout_recv_body(None)
        .build()
        .into();
    let mut resp = agent.get(url).call()?;
    let total = resp
        .headers()
        .get("content-length")
        .and_then(|v| v.to_str().ok())
        .and_then(|v| v.parse::<u64>().ok());

    // Write to a temporary file first so an interrupted download is never mistaken for a
    // finished one.
    let part = dest.with_extension("part");
    let mut out = std::io::BufWriter::new(std::fs::File::create(&part)?);
    let mut reader = resp.body_mut().with_config().limit(u64::MAX).reader();
    let mut buf = vec![0u8; 1 << 20];
    let mut done = 0u64;
    let mut last_report = 0u64;
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        out.write_all(&buf[..n])?;
        done += n as u64;
        if done - last_report >= 8 << 20 {
            progress(done, total);
            last_report = done;
        }
    }
    out.flush()?;
    drop(out);
    if let Some(t) = total
        && t != done
    {
        bail!("download was cut short ({done} of {t} bytes)");
    }
    progress(done, total);
    std::fs::rename(&part, dest)?;
    Ok(())
}
