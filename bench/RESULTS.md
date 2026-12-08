# Japanese ASR results

The test was run in December 2026. How the test sets and metrics work, and how to reproduce
the run, is described in [README.md](README.md). Each system's raw transcripts are in
[results/](results/).

## Summary

- **Cohere Transcribe 2.0 is much more accurate than Kotoba-Whisper v2.2 on every set.**
  On short clips it makes 24–66% fewer character errors. On long-form audio, which is what
  subtitling a video involves, Kotoba's error rate is 2–7× higher. This is why the app now
  uses Cohere by default.
- **The Rust/candle port of Cohere matches the `transformers` reference.** The two differ by
  at most 0.17 points (reazon), the port is ahead on cv8 and reazon, and on fleurs and both
  long-form sets the error rates are identical. On a test clip run in f32, the port decodes
  exactly the same tokens as the reference (see "Checking the Cohere port" in the README).
- **Whisper-style long-form decoding is fragile.** The `transformers` Kotoba pipeline drops
  22–28% of the speech on the long-form sets (length ratio 0.72–0.78). The app's own
  Kotoba decoder doesn't drop speech (0.97–0.99), but it still makes 7× as many errors as
  Cohere on long_fleurs. Cohere avoids the problem entirely. It transcribes whole chunks of
  up to 35 s, split at quiet points.
- **long_reazon is hard for every system.** Its references are TV captions, which often
  paraphrase or leave out what's said. The clips also include music, ads and overlapping
  speech. Use this set to compare systems against each other, not as an absolute measure.

<!-- results:begin -->
**Character error rate, % (lower is better)**

| System | jsut | cv8 | reazon | fleurs | long_reazon | long_fleurs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cohere Transcribe 2.0, this app (Rust/candle, bf16) | 6.51 | 4.37 | 7.13 | 2.47 | 23.23 | 4.26 |
| Cohere Transcribe 2.0, transformers reference (bf16) | 6.48 | 4.39 | 7.30 | 2.47 | 23.23 | 4.26 |
| Kotoba-Whisper v2.2, this app (Rust/candle, f32) | 8.53 | 9.20 | 11.28 | 7.32 | 49.67 | 30.30 |
| Kotoba-Whisper v2.2, transformers reference (fp16) | 8.53 | 8.97 | 10.52 | 6.75 | 48.77 | 39.78 |

**Length ratio, hypothesis / reference (1.00 is ideal; low = dropped speech)**

| System | jsut | cv8 | reazon | fleurs | long_reazon | long_fleurs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cohere Transcribe 2.0, this app (Rust/candle, bf16) | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.98 |
| Cohere Transcribe 2.0, transformers reference (bf16) | 1.00 | 1.00 | 1.00 | 1.00 | 1.02 | 0.98 |
| Kotoba-Whisper v2.2, this app (Rust/candle, f32) | 1.00 | 1.00 | 0.98 | 1.00 | 0.97 | 0.99 |
| Kotoba-Whisper v2.2, transformers reference (fp16) | 1.00 | 1.00 | 0.98 | 1.00 | 0.78 | 0.72 |

**Speed, RTFx: seconds of audio per second (RTX 5070 Ti)**

| System | jsut | cv8 | reazon | fleurs | long_reazon | long_fleurs |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cohere Transcribe 2.0, this app (Rust/candle, bf16) | 8 | 11 | 11 | 14 | 18 | 18 |
| Cohere Transcribe 2.0, transformers reference (bf16) | 6 | 8 | 8 | 9 | 59 | 61 |
| Kotoba-Whisper v2.2, this app (Rust/candle, f32) | 10 | 11 | 12 | 23 | 27 | 32 |
| Kotoba-Whisper v2.2, transformers reference (fp16) | 16 | 23 | 23 | 28 | 35 | 39 |

Set sizes: jsut 250 files / 20 min, cv8 250 files / 22 min, reazon 250 files / 24 min, fleurs 250 files / 54 min, long_reazon 3 files / 12 min, long_fleurs 3 files / 12 min.
<!-- results:end -->

## Notes

- Kotoba runs in f32 in the app. Candle's Whisper encoder needs f32, and in that precision
  the app's output matched `transformers` exactly on a smoke test. The `transformers`
  references use their usual precisions: bf16 for Cohere and fp16 for Kotoba.
- All systems decode greedily (no beam search). The app's Kotoba decoder adds OpenAI's
  temperature fallback and timestamp rules. It resumes each 30 s window at the last complete
  segment rather than skipping ahead, which is why it drops less speech than the
  `transformers` pipeline.
- Speed is reported for completeness but wasn't optimized. The `transformers` Cohere
  pipeline processes all chunks of a long file as one batch, while the app processes them
  one at a time. That's why the app is slower on long files. It's still 18× faster than
  real time.
