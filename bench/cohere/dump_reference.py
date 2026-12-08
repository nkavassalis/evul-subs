"""Dump transformers' Cohere Transcribe 2.0 intermediates, for checking the Rust port.

    python dump_reference.py --audio clip.wav --out ref.safetensors

Runs in float32 with dither off (dither is seeded random noise the port doesn't reproduce),
and saves: input features, the encoder's final output, the output of the block the CTC
head reads, the CTC logits, the decoder prompt and greedy tokens, and the CTC timestamps.
"""

import argparse, json, os

os.environ.setdefault("USE_HUB_KERNELS", "0")
import soundfile as sf
import torch
from safetensors.torch import save_file
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

MODEL = "CohereLabs/cohere-transcribe-2.0"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audio", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    processor = AutoProcessor.from_pretrained(MODEL)
    processor.feature_extractor.dither = 0.0
    model = AutoModelForSpeechSeq2Seq.from_pretrained(MODEL, dtype=torch.float32, device_map="cuda").eval()
    layer = model.config.alignment_head_config.word_timestamp_layer

    wav, sr = sf.read(args.audio, dtype="float32")
    inputs = processor.apply_transcription_request(wav, language="ja").to("cuda")
    with torch.inference_mode():
        enc = model.model.encoder(inputs["input_features"], attention_mask=inputs["attention_mask"],
                                  output_hidden_states=True)
        ctc = model.alignment_head.get_word_timestamp_logits(enc.hidden_states)
        out = model.generate(**inputs, return_word_timestamp_logits=True, max_new_tokens=448)
    texts = processor.decode(out.sequences, skip_special_tokens=True)
    stamps = processor.align_word_timestamps(texts, out.alignment_logits, inputs["attention_mask"],
                                             language="ja", audio_chunk_index=inputs["audio_chunk_index"])

    tensors = {
        "input_features": inputs["input_features"].float().cpu().contiguous(),
        "attention_mask": inputs["attention_mask"].to(torch.int64).cpu().contiguous(),
        "decoder_input_ids": inputs["decoder_input_ids"].cpu().contiguous(),
        "encoder_out": enc.last_hidden_state.float().cpu().contiguous(),
        f"encoder_block_{layer}": enc.hidden_states[layer + 1].float().cpu().contiguous(),
        "ctc_logits": ctc.float().cpu().contiguous(),
        "sequences": out.sequences.cpu().contiguous(),
    }
    meta = {
        "audio": os.path.basename(args.audio),
        "audio_chunk_index": json.dumps(inputs["audio_chunk_index"]),
        "texts": json.dumps(texts, ensure_ascii=False),
        "joined": json.dumps(processor.decode(out.sequences, skip_special_tokens=True,
                                              audio_chunk_index=inputs["audio_chunk_index"]), ensure_ascii=False),
        "timestamps": json.dumps(stamps, ensure_ascii=False, default=float),
    }
    save_file(tensors, args.out, metadata=meta)
    print({k: tuple(v.shape) for k, v in tensors.items()})
    print(meta["joined"])


if __name__ == "__main__":
    main()
