use std::fmt::Write;

#[derive(Debug, Clone)]
pub struct Cue {
    pub start: f64,
    pub end: f64,
    pub text: String,
}

fn timestamp(secs: f64) -> String {
    let ms = (secs.max(0.0) * 1000.0).round() as u64;
    format!(
        "{:02}:{:02}:{:02},{:03}",
        ms / 3_600_000,
        (ms / 60_000) % 60,
        (ms / 1000) % 60,
        ms % 1000
    )
}

pub fn to_srt(cues: &[Cue]) -> String {
    let mut out = String::new();
    let mut n = 0;
    for cue in cues {
        let text = cue.text.trim();
        if text.is_empty() {
            continue;
        }
        n += 1;
        let _ = write!(
            out,
            "{n}\r\n{} --> {}\r\n{text}\r\n\r\n",
            timestamp(cue.start),
            timestamp(cue.end)
        );
    }
    out
}

fn parse_timestamp(s: &str) -> Option<f64> {
    let s = s.trim().replace(',', ".");
    let mut parts = s.split(':');
    let h: f64 = parts.next()?.trim().parse().ok()?;
    let m: f64 = parts.next()?.trim().parse().ok()?;
    let sec: f64 = parts.next()?.trim().parse().ok()?;
    Some(h * 3600.0 + m * 60.0 + sec)
}

/// Parse an .srt file (tolerates a BOM, LF or CRLF, and missing cue numbers).
pub fn parse(text: &str) -> Vec<Cue> {
    let text = text.trim_start_matches('\u{feff}').replace("\r\n", "\n");
    let mut cues = Vec::new();
    for block in text.split("\n\n") {
        let mut lines = block.lines().map(str::trim_end).skip_while(|l| l.trim().is_empty());
        let Some(mut first) = lines.next() else { continue };
        if !first.contains("-->") {
            match lines.next() {
                Some(l) => first = l,
                None => continue,
            }
        }
        let Some((a, b)) = first.split_once("-->") else { continue };
        let (Some(start), Some(end)) = (parse_timestamp(a), parse_timestamp(b.split_whitespace().next().unwrap_or(""))) else {
            continue;
        };
        let text = lines.collect::<Vec<_>>().join(" ").trim().to_string();
        if !text.is_empty() {
            cues.push(Cue { start, end, text });
        }
    }
    cues
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trips() {
        let cues = vec![
            Cue { start: 1.5, end: 3.25, text: "こんにちは".into() },
            Cue { start: 3725.457, end: 3727.0, text: "Bye".into() },
        ];
        let back = parse(&format!("\u{feff}{}", to_srt(&cues)));
        assert_eq!(back.len(), 2);
        assert_eq!(back[0].text, "こんにちは");
        assert!((back[1].start - 3725.457).abs() < 1e-6 && (back[0].end - 3.25).abs() < 1e-6);
    }

    #[test]
    fn formats_timestamps() {
        assert_eq!(timestamp(0.0), "00:00:00,000");
        assert_eq!(timestamp(3725.4567), "01:02:05,457");
    }

    #[test]
    fn skips_empty_cues() {
        let cues = vec![
            Cue { start: 0.0, end: 1.0, text: "Hi".into() },
            Cue { start: 1.0, end: 2.0, text: "  ".into() },
            Cue { start: 2.0, end: 3.5, text: "Bye".into() },
        ];
        assert_eq!(
            to_srt(&cues),
            "1\r\n00:00:00,000 --> 00:00:01,000\r\nHi\r\n\r\n2\r\n00:00:02,000 --> 00:00:03,500\r\nBye\r\n\r\n"
        );
    }
}
