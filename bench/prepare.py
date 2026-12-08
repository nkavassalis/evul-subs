"""Download Japanese ASR test sets and write 16 kHz WAVs plus manifests.

    python prepare.py --out D:/kotoba-bench/data [--per-set 250] [--long 3]

Short-form sets (a fixed, evenly spaced subset of each test split):
  jsut       JSUT basic5000: read speech, one speaker, studio quality
  cv8        Common Voice 8.0 ja test: read speech, many speakers, varied mics
  reazon     ReazonSpeech test: Japanese TV broadcasts (Kotoba-Whisper's training domain)
  fleurs     FLEURS ja_jp test: read Wikipedia sentences (Cohere reports on this one)

Long-form sets: consecutive utterances joined, with 0.6 s gaps, into ~4-minute files. This
exercises the 30 s windowing, seeking and hallucination handling that whole videos need.
  long_reazon, long_fleurs

Each set gets <out>/<set>/manifest.jsonl with {"id", "path", "ref", "secs"} per line.
"""

import argparse, io, json, tarfile, csv
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import librosa
from huggingface_hub import hf_hub_download

SR = 16000
PARQUET_SETS = {
    "jsut": ("japanese-asr/ja_asr.jsut_basic5000", 4),
    "cv8": ("japanese-asr/ja_asr.common_voice_8_0", 1),
    "reazon": ("japanese-asr/ja_asr.reazonspeech_test", 2),
}


def load_parquet_set(repo, shards):
    frames = []
    for i in range(shards):
        f = hf_hub_download(repo, f"data/test-{i:05d}-of-{shards:05d}.parquet", repo_type="dataset")
        frames.append(pd.read_parquet(f))
    df = pd.concat(frames, ignore_index=True)
    text_col = next(c for c in ("transcription", "sentence", "text") if c in df.columns)
    for _, row in df.iterrows():
        audio = row["audio"]
        wav, sr = sf.read(io.BytesIO(audio["bytes"]), dtype="float32", always_2d=True)
        yield wav.mean(axis=1), sr, row[text_col]


def load_fleurs():
    tsv = hf_hub_download("google/fleurs", "data/ja_jp/test.tsv", repo_type="dataset")
    tgz = hf_hub_download("google/fleurs", "data/ja_jp/audio/test.tar.gz", repo_type="dataset")
    refs = {}
    with open(tsv, encoding="utf-8") as fh:
        for row in csv.reader(fh, delimiter="\t", quoting=csv.QUOTE_NONE):
            refs[row[1]] = row[2]  # file name -> raw transcription
    with tarfile.open(tgz) as tar:
        members = sorted((m for m in tar.getmembers() if m.isfile()), key=lambda m: m.name)
        for m in members:
            name = Path(m.name).name
            if name not in refs:
                continue
            wav, sr = sf.read(io.BytesIO(tar.extractfile(m).read()), dtype="float32", always_2d=True)
            yield wav.mean(axis=1), sr, refs[name]


def to16k(wav, sr):
    return wav if sr == SR else librosa.resample(wav, orig_sr=sr, target_sr=SR)


def evenly(items, n):
    if len(items) <= n:
        return items
    step = len(items) / n
    return [items[int(i * step)] for i in range(n)]


def write_set(out, name, rows):
    d = out / name
    d.mkdir(parents=True, exist_ok=True)
    with open(d / "manifest.jsonl", "w", encoding="utf-8") as m:
        for i, (wav, ref) in enumerate(rows):
            p = d / f"{name}_{i:04d}.wav"
            sf.write(p, wav, SR, subtype="PCM_16")
            m.write(json.dumps({"id": f"{name}_{i:04d}", "path": str(p), "ref": ref,
                                "secs": round(len(wav) / SR, 3)}, ensure_ascii=False) + "\n")
    total = sum(len(w) for w, _ in rows) / SR
    print(f"{name}: {len(rows)} files, {total / 60:.1f} min")


def make_long(utts, n_files, target_secs=240.0, gap=0.6):
    """Join consecutive utterances into ~target_secs files."""
    silence = np.zeros(int(gap * SR), dtype=np.float32)
    out, cur, refs, length = [], [], [], 0.0
    for wav, ref in utts:
        cur += [wav, silence]
        refs.append(ref)
        length += len(wav) / SR + gap
        if length >= target_secs:
            out.append((np.concatenate(cur), "".join(refs)))
            cur, refs, length = [], [], 0.0
            if len(out) == n_files:
                break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-set", type=int, default=250)
    ap.add_argument("--long", type=int, default=3, help="long-form files per source")
    args = ap.parse_args()
    out = Path(args.out)

    for name, (repo, shards) in PARQUET_SETS.items():
        utts = [(to16k(w, sr), ref) for w, sr, ref in load_parquet_set(repo, shards)]
        write_set(out, name, evenly(utts, args.per_set))
        if name == "reazon":
            write_set(out, "long_reazon", make_long(utts, args.long))
    utts = [(to16k(w, sr), ref) for w, sr, ref in load_fleurs()]
    write_set(out, "fleurs", evenly(utts, args.per_set))
    write_set(out, "long_fleurs", make_long(utts, args.long))


if __name__ == "__main__":
    main()
