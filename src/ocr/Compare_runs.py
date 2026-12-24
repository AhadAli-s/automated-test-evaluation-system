import sys

import jiwer
import pandas as pd

DATA_DIR = "data/processed"
WORST = 6
SHOW = 140


def load(name):
    path = name if name.endswith(".csv") else f"{DATA_DIR}/{name}.csv"
    return pd.read_csv(path, keep_default_na=False)


def corpus(df):
    return jiwer.cer(list(df["truth"]), list(df["prediction"])), \
        jiwer.wer(list(df["truth"]), list(df["prediction"]))


def main():
    if len(sys.argv) != 3:
        print("usage: python src/ocr/Compare_runs.py <result_a> <result_b>")
        print("example: python src/ocr/Compare_runs.py ocr_trocr_base ocr_trocr-small-handwritten")
        return

    a, b = load(sys.argv[1]), load(sys.argv[2])
    merged = a.merge(b, on="image", suffixes=("_a", "_b"))
    if merged.empty:
        print("no pages in common")
        return

    common = set(merged["image"])
    a_common = a[a["image"].isin(common)].sort_values("image")
    b_common = b[b["image"].isin(common)].sort_values("image")
    cer_a, wer_a = corpus(a_common)
    cer_b, wer_b = corpus(b_common)
    print(f"pages in common: {len(merged)}")
    print(f"A ({sys.argv[1]}): CER {cer_a:.3f} | WER {wer_a:.3f}")
    print(f"B ({sys.argv[2]}): CER {cer_b:.3f} | WER {wer_b:.3f}")

    merged["gap"] = merged["cer_b"] - merged["cer_a"]
    worse = merged.sort_values("gap", ascending=False).head(WORST)
    print(f"\npages where B is worst compared with A:")
    for _, r in worse.iterrows():
        print(f"\n{r['image']} | pen {r['pen_a']} | lines A {r['lines_a']} B {r['lines_b']} "
              f"| CER A {r['cer_a']:.3f} B {r['cer_b']:.3f}")
        print("  truth:", r["truth_a"][:SHOW])
        print("  A    :", r["prediction_a"][:SHOW])
        print("  B    :", r["prediction_b"][:SHOW])

    bad_b = int((merged["cer_b"] > 0.15).sum())
    bad_a = int((merged["cer_a"] > 0.15).sum())
    print(f"\npages with CER above 0.15: A {bad_a}, B {bad_b} of {len(merged)}")


if __name__ == "__main__":
    main()