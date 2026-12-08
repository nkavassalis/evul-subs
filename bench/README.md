# ASR benchmark

This compares speech-recognition **quality** on Japanese for the models the app can use, and
checks that the Rust ports produce the same output as the reference implementations.
Results are in [RESULTS.md](RESULTS.md).

## Systems

| Name | What it is |
| --- | --- |
| `cohere-rust` | Cohere Transcribe 2.0 in this app (Rust/candle port, bf16 on CUDA) |
| `cohere-hf` | Cohere Transcribe 2.0 via `transformers` (bf16), the reference |
| `kotoba-rust` | Kotoba-Whisper v2.2 in this app (Rust/candle, f32) |
| `kotoba-hf` | Kotoba-Whisper v2.2 via the `transformers` pipeline (fp16), the reference |

## Test sets

`prepare.py` takes 250 evenly spaced utterances from each test split:

| Set | Content |
| --- | --- |
| `jsut` | JSUT basic5000: read speech, one speaker, studio quality |
| `cv8` | Common Voice 8.0: read speech, many speakers and microphones |
| `reazon` | ReazonSpeech: Japanese TV broadcasts (Kotoba-Whisper's training domain) |
| `fleurs` | FLEURS ja_jp: read Wikipedia sentences |
| `long_reazon`, `long_fleurs` | 3 files each of consecutive utterances joined into ~4-minute clips with 0.6 s gaps |

The long-form sets matter most for subtitles, because a whole video depends on how the model
handles windowing and silence.

## Metric

The main metric is the **character error rate (CER)**. Before scoring, both texts get NFKC
normalization and lower-casing, and all punctuation, symbols and whitespace are removed, so
that punctuation style doesn't count as an error. Japanese has no word spacing, so
character error rate is the standard measure.

**Length** is the hypothesis length divided by the reference length. A value well below 1.0
means speech was dropped, and a value well above 1.0 means repetitions or hallucinations.

**RTFx** is seconds of audio transcribed per second of compute. It is reported, but this
benchmark is about quality.

## Running it (Windows + CUDA)

```powershell
# Python environment for data preparation, the transformers references and scoring
uv venv --python 3.11 D:\kotoba-bench\venv
uv pip install --python D:\kotoba-bench\venv\Scripts\python.exe `
    torch --index-url https://download.pytorch.org/whl/cu128
uv pip install --python D:\kotoba-bench\venv\Scripts\python.exe `
    "transformers>=5.28" librosa soundfile pandas pyarrow huggingface_hub safetensors

$env:HF_HOME = "D:\kotoba-bench\hf"
D:\kotoba-bench\venv\Scripts\python.exe bench\prepare.py --out D:\kotoba-bench\data

# Build the app (scripts\build-windows.ps1), then run all systems and score:
powershell -ExecutionPolicy Bypass -File bench\run_all.ps1 `
    -Root D:\kotoba-bench -Exe <path to kotoba-subs.exe>
```

Results that already exist in `results\<system>\<set>.jsonl` are skipped. Delete a file to
re-run it. The app's own benchmark mode is
`kotoba-subs --asr-bench manifest.jsonl out.jsonl [cohere|kotoba]`.

The versions used were torch 2.11 (cu128), transformers 5.28.0.dev0 and Python 3.11. The
hardware was an RTX 5070 Ti. Hub kernels are turned off (`USE_HUB_KERNELS=0`) because they
need Triton, which isn't available on Windows.

## Checking the Cohere port

`cohere/dump_reference.py` runs the `transformers` model in f32 on one clip. It saves the
input features, the output of encoder block 8 (the input to the timestamp head), the encoder
output, the generated token ids and the word timestamps:

```powershell
python bench\cohere\dump_reference.py --audio clip.wav --out clip.safetensors
kotoba-subs --cohere-check clip.safetensors clip.wav
```

`--cohere-check` compares each stage chunk by chunk. Each encoder stage gets the reference's
own features as input, so errors from one stage don't carry into the next. On a 70-second,
3-chunk clip, the port running in f32 on the CPU decodes exactly the same tokens as
`transformers` and produces the same word timestamps. The maximum encoder-output difference
is 1.6e-2, against values up to 0.87.
