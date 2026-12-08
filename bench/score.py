"""Score hypotheses against references and write RESULTS.md.

    python score.py --data D:/kotoba-bench/data --hyps results --out RESULTS.md

Expects <hyps>/<system>/<set>.jsonl for every system and set. Metrics per set:
  CER    character error rate over the whole set (sum of edit distances / reference chars),
         after normalization: NFKC, lower-case, and dropping punctuation, symbols and
         whitespace. Systems differ in punctuation style, which this makes irrelevant.
  len    hypothesis length / reference length. Far above 1 means hallucinated or repeated
         text; far below 1 means dropped speech. Most telling on the long-form sets.
  RTFx   seconds of audio transcribed per second of wall time (higher is faster).
"""

import argparse, json, unicodedata
from pathlib import Path

SET_ORDER = ["jsut", "cv8", "reazon", "fleurs", "long_reazon", "long_fleurs"]
SYSTEM_NAMES = {
    "cohere-rust": "Cohere Transcribe 2.0, this app (Rust/candle, bf16)",
    "cohere-hf": "Cohere Transcribe 2.0, transformers reference (bf16)",
    "kotoba-rust": "Kotoba-Whisper v2.2, this app (Rust/candle, f32)",
    "kotoba-hf": "Kotoba-Whisper v2.2, transformers reference (fp16)",
}


def normalize(s):
    s = unicodedata.normalize("NFKC", s).lower()
    return "".join(c for c in s if unicodedata.category(c)[0] not in "PSZC")


def edit_distance(a, b):
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, cb in enumerate(b, 1):
            cur[j] = min(prev[j - 1] + (ca != cb), prev[j] + 1, cur[j - 1] + 1)
        prev = cur
    return prev[-1]


def score(refs, hyps):
    errs = ref_chars = hyp_chars = 0
    audio = proc = 0.0
    for id_, (ref, secs) in refs.items():
        h = hyps.get(id_)
        r = normalize(ref)
        t = normalize(h["text"]) if h else ""
        errs += edit_distance(r, t)
        ref_chars += len(r)
        hyp_chars += len(t)
        audio += secs
        proc += h["secs"] if h else 0.0
    return {
        "cer": 100 * errs / max(ref_chars, 1),
        "len": hyp_chars / max(ref_chars, 1),
        "rtfx": audio / proc if proc else float("nan"),
        "n": len(refs),
        "missing": sum(1 for i in refs if i not in hyps),
        "minutes": audio / 60,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--hyps", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    data, hyp_root = Path(args.data), Path(args.hyps)

    sets = [s for s in SET_ORDER if (data / s / "manifest.jsonl").exists()]
    systems = [s for s in SYSTEM_NAMES if (hyp_root / s).is_dir()]
    results = {}
    for st in sets:
        refs = {}
        for line in open(data / st / "manifest.jsonl", encoding="utf-8-sig"):
            if line.strip():
                it = json.loads(line)
                refs[it["id"]] = (it["ref"], it["secs"])
        for sy in systems:
            f = hyp_root / sy / f"{st}.jsonl"
            if f.exists():
                hyps = {json.loads(l)["id"]: json.loads(l) for l in open(f, encoding="utf-8") if l.strip()}
                results[(sy, st)] = score(refs, hyps)

    titles = {
        "cer": "Character error rate, % (lower is better)",
        "len": "Length ratio, hypothesis / reference (1.00 is ideal; low = dropped speech)",
        "rtfx": "Speed, RTFx: seconds of audio per second (RTX 5070 Ti)",
    }
    lines = []
    for metric, fmt in (("cer", "{:.2f}"), ("len", "{:.2f}"), ("rtfx", "{:.0f}")):
        lines += [f"**{titles[metric]}**", "", "| System | " + " | ".join(sets) + " |", "| --- |" + " ---: |" * len(sets)]
        for sy in systems:
            cells = []
            for st in sets:
                r = results.get((sy, st))
                cell = fmt.format(r[metric]) if r else "-"
                if r and r["missing"]:
                    cell += f" ({r['missing']} missing)"
                cells.append(cell)
            lines.append(f"| {SYSTEM_NAMES[sy]} | " + " | ".join(cells) + " |")
        lines.append("")
    sizes = ", ".join(
        f"{st} {r['n']} files / {r['minutes']:.0f} min"
        for st in sets
        for r in [next((r for (_, t), r in results.items() if t == st), None)]
        if r
    )
    table = "\n".join(lines) + f"\nSet sizes: {sizes}."
    print(table)

    # Replace only the generated part, so the commentary around it survives re-scoring.
    out = Path(args.out)
    begin, end = "<!-- results:begin -->", "<!-- results:end -->"
    text = out.read_text(encoding="utf-8") if out.exists() else f"{begin}\n{end}\n"
    if begin not in text or end not in text:
        text = f"{begin}\n{end}\n\n" + text
    head, rest = text.split(begin, 1)
    _, tail = rest.split(end, 1)
    out.write_text(f"{head}{begin}\n{table}\n{end}{tail}", encoding="utf-8")


if __name__ == "__main__":
    main()
