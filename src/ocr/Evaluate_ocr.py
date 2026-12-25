import argparse
import os
import re
import time

import jiwer
import pandas as pd

from Ocr_engines import build_engine, transcribe

INDEX_CSV = "data/processed/handwritten_prompt3.csv"
OUT_DIR = "data/processed"
DEFAULT_TROCR = "microsoft/trocr-base-handwritten"


def normalize(text):
    text = re.sub(r"[^a-z0-9 ]", "", str(text).lower())
    return re.sub(r"\s+", " ", text).strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--engine", default="tesseract", choices=["tesseract", "trocr"])
    parser.add_argument("--model", default=None)
    parser.add_argument("--beams", type=int, default=0, help="beam count for trocr, 0 means model default")
    parser.add_argument("--guard", action="store_true", help="trocr: shorter outputs, no repeated phrases")
    parser.add_argument("--quantize", action="store_true", help="trocr: int8 compression, CPU only")
    parser.add_argument("--limit", type=int, default=0, help="number of random images, 0 means all")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv(INDEX_CSV)
    df = df[df["status"] == "ok"].reset_index(drop=True)
    if args.limit:
        df = df.sample(min(args.limit, len(df)), random_state=args.seed).reset_index(drop=True)

    engine = build_engine(args.engine, args.model, args.beams or None, args.guard, args.quantize)
    rows = []
    start = time.time()
    for i, r in df.iterrows():
        text, line_texts = transcribe(r["path"], engine)
        truth = normalize(r["text"])
        pred = normalize(text)
        rows.append({
            "image": r["image"],
            "pen": r["pen"],
            "lines": len(line_texts),
            "truth": truth,
            "prediction": pred,
            "cer": jiwer.cer(truth, pred) if pred else 1.0,
            "wer": jiwer.wer(truth, pred) if pred else 1.0,
        })
        if (i + 1) % 10 == 0:
            print(f"{i + 1}/{len(df)} done, {round(time.time() - start)} s")

    result = pd.DataFrame(rows)
    if args.engine == "trocr":
        tag = (args.model or DEFAULT_TROCR).split("/")[-1]
        if args.beams:
            tag += f"_beams{args.beams}"
        if args.guard:
            tag += "_guard"
        if args.quantize:
            tag += "_int8"
        out_path = os.path.join(OUT_DIR, f"ocr_{tag}.csv")
    else:
        out_path = os.path.join(OUT_DIR, f"ocr_{args.engine}.csv")
    result.to_csv(out_path, index=False)

    corpus_cer = jiwer.cer(list(result["truth"]), list(result["prediction"]))
    corpus_wer = jiwer.wer(list(result["truth"]), list(result["prediction"]))
    print(f"\nengine: {args.engine} | images: {len(result)}")
    print(f"corpus CER: {corpus_cer:.3f} | corpus WER: {corpus_wer:.3f}")
    print(f"mean per-image CER: {result['cer'].mean():.3f} | median: {result['cer'].median():.3f}")
    print("by pen color (mean CER):", result.groupby("pen")["cer"].mean().round(3).to_dict())
    print(f"saved: {out_path} | seconds per image: {(time.time() - start) / len(result):.2f}")


if __name__ == "__main__":
    main()