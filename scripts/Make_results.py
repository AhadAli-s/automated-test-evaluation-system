import glob
import json
import os

import jiwer
import numpy as np
import pandas as pd

PROCESSED = "data/processed"
OUT_PATH = "results/results.md"


def table(headers, rows):
    lines = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    lines += ["| " + " | ".join(str(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def omr_section():
    path = os.path.join(PROCESSED, "omr_results.csv")
    if not os.path.exists(path):
        return "## Bubble sheet reader\n\nNo results found. Run: python src/omr/Test_omr.py\n"
    df = pd.read_csv(path)
    rows = []
    for (layout, source), g in df.groupby(["layout", "source"]):
        rows.append([layout, source, len(g),
                     f"{100 * g['answers_correct'].sum() / g['answers_total'].sum():.2f}",
                     f"{100 * g['roll_ok'].mean():.1f}", f"{100 * g['score_ok'].mean():.1f}"])
    overall = (f"All {len(df)} sheets: {100 * df['answers_correct'].sum() / df['answers_total'].sum():.2f}% "
               f"of answers read correctly, {100 * df['roll_ok'].mean():.1f}% of roll numbers, "
               f"{(df['status'] == 'error').sum()} sheets that could not be read.")
    return ("## Bubble sheet reader (generated sheets)\n\n"
            + table(["layout", "sheet type", "sheets", "answers correct %", "roll number correct %",
                     "exact total score %"], rows) + "\n\n" + overall + "\n")


def ocr_section():
    files = sorted(f for f in glob.glob(os.path.join(PROCESSED, "ocr_*.csv"))
                   if not os.path.basename(f).startswith("ocr_impact_"))
    if not files:
        return "## Handwriting reading\n\nNo results found. Run: python src/ocr/Evaluate_ocr.py\n"
    rows = []
    for f in files:
        df = pd.read_csv(f, keep_default_na=False)
        if not {"truth", "prediction"} <= set(df.columns):
            continue
        truth, pred = list(df["truth"]), list(df["prediction"])
        try:
            cer, wer = jiwer.cer(truth, pred), jiwer.wer(truth, pred)
        except ValueError:
            continue
        name = os.path.basename(f)[4:-4]
        rows.append([name, len(df), f"{100 * cer:.1f}", f"{100 * wer:.1f}"])
    return ("## Handwriting reading\n\n" + table(["run", "pages", "character error %", "word error %"], rows)
            + "\n\nCompare runs only when they used the same pages. The page count shows which ones did.\n")


def grader_section():
    files = sorted(glob.glob(os.path.join(PROCESSED, "grader_results_*.json")))
    cv_rows, transfer_rows = [], []
    for f in files:
        with open(f) as fh:
            data = json.load(fh)
        cv, transfer = data.get("cv", {}), data.get("transfer", {})
        if "quality_only" not in cv or "with_gate" not in cv:
            continue
        name = os.path.basename(f)[len("grader_results_"):-5]
        cv_rows.append([name, f"{cv['predict_mean']['rmse']:.3f}", f"{cv['raw_similarity']['pearson']:.3f}",
                        f"{cv['quality_only']['pearson']:.3f}", f"{cv['quality_only']['rmse']:.3f}",
                        f"{cv['with_gate']['pearson']:.3f}", f"{cv['gate']['auc_matched_vs_mismatched']:.3f}"])
        for split, r in transfer.items():
            transfer_rows.append([name, split, r["answers"], f"{r['auc_correct_vs_rest']:.3f}",
                                  f"{r['raw_similarity_auc_correct_vs_rest']:.3f}", f"{r['spearman']:.3f}"])
    if not cv_rows:
        return "## Answer grader\n\nNo results found. Run: python src/grader/Train_grader.py --embedder minilm\n"
    return ("## Answer grader\n\n### Mohler, 5-fold cross validation on unseen questions\n\n"
            + table(["grader", "RMSE of predicting the average", "raw similarity correlation", "grader correlation",
                     "grader RMSE (0 to 5)", "correlation with gate", "gate AUC"], cv_rows)
            + "\n\n### SciEntsBank, trained on Mohler only\n\n"
            + table(["grader", "test set", "answers", "AUC correct vs rest", "AUC raw similarity", "Spearman"], transfer_rows)
            + "\n")


def impact_section():
    files = sorted(glob.glob(os.path.join(PROCESSED, "ocr_impact_*.csv")))
    if not files:
        return "## Effect of OCR mistakes on marks\n\nNo results found. Run: python src/grader/Ocr_impact.py --ocr <file>\n"
    rows = []
    for f in files:
        df = pd.read_csv(f)
        change = df["marks_change"].abs()
        corr = (np.corrcoef(df["marks_from_true_text"], df["marks_from_ocr_text"])[0, 1]
                if df["marks_from_true_text"].std() > 0 and df["marks_from_ocr_text"].std() > 0 else float("nan"))
        label = os.path.basename(f)[len("ocr_impact_"):-4]
        label = label[4:] if label.startswith("ocr_") else label
        rows.append([label, len(df),
                     f"{df['marks_from_true_text'].mean():.2f}", f"{df['marks_from_ocr_text'].mean():.2f}",
                     f"{change.mean():.2f}", f"{100 * (change > 0).mean():.0f}", f"{100 * (change >= 1).mean():.0f}",
                     f"{100 * (change >= 2).mean():.0f}", f"{corr:.3f}"])
    return ("## Effect of OCR mistakes on marks (out of 5)\n\n"
            + table(["OCR run", "pages", "marks from true text", "marks from OCR text", "average change",
                     "% pages changed", "% changed by 1+", "% changed by 2+", "correlation of marks"], rows) + "\n")


def main():
    parts = ["# Results summary\n", "Generated by scripts/Make_results.py from the files in data/processed.\n",
             omr_section(), ocr_section(), grader_section(), impact_section()]
    text = "\n".join(parts)
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        f.write(text)
    print(text)
    print(f"saved: {OUT_PATH}")


if __name__ == "__main__":
    main()