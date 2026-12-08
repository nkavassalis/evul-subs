"""Transcribe a manifest with a Hugging Face transformers model, one file at a time.

    python run_hf.py --system cohere --manifest <set>/manifest.jsonl --out hyp.jsonl
    python run_hf.py --system kotoba-hf --manifest ... --out ...

Writes {"id", "text", "secs"} per line, the same format as `kotoba-subs --asr-bench`.
`secs` is wall time for that file (feature extraction + inference), on the GPU,
batch size 1, which is how the app runs.
"""

import argparse, json, os, time

# transformers can swap in kernels downloaded from the Hub at run time (liger-kernels, which
# needs Triton). They only affect speed; the benchmark sticks to transformers' own code.
os.environ.setdefault("USE_HUB_KERNELS", "0")

import torch
import soundfile as sf

SYSTEMS = {
    "cohere-hf": "CohereLabs/cohere-transcribe-2.0",
    "kotoba-hf": "kotoba-tech/kotoba-whisper-v2.2",
}


def load(system):
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor
    model_id = SYSTEMS[system]
    if system == "cohere-hf":
        processor = AutoProcessor.from_pretrained(model_id)
        model = AutoModelForSpeechSeq2Seq.from_pretrained(model_id, device_map="cuda")
        model.eval()

        def run(wav):
            inputs = processor.apply_transcription_request(wav, language="ja").to(model.device, dtype=model.dtype)
            with torch.inference_mode():
                out = model.generate(**inputs)
            return processor.decode(out, skip_special_tokens=True, audio_chunk_index=inputs["audio_chunk_index"])[0]
        return run

    # Kotoba-Whisper through the reference transformers implementation, fp16, using
    # Whisper's sequential long-form algorithm (no chunking), as the model card describes.
    from transformers import pipeline
    asr = pipeline("automatic-speech-recognition", model=model_id, torch_dtype=torch.float16, device="cuda")

    def run(wav):
        out = asr(wav.copy(), return_timestamps=True,
                  generate_kwargs={"language": "ja", "task": "transcribe"})
        return out["text"]
    return run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", choices=SYSTEMS, required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    run = load(args.system)
    items = [json.loads(l) for l in open(args.manifest, encoding="utf-8-sig") if l.strip()]
    warm, _ = sf.read(items[0]["path"], dtype="float32")
    run(warm)  # warm-up (CUDA init, kernel autotuning) outside the timed region
    with open(args.out, "w", encoding="utf-8") as fh:
        for it in items:
            wav, _ = sf.read(it["path"], dtype="float32")
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            text = run(wav)
            torch.cuda.synchronize()
            fh.write(json.dumps({"id": it["id"], "text": text, "secs": time.perf_counter() - t0},
                                ensure_ascii=False) + "\n")
            fh.flush()


if __name__ == "__main__":
    main()
