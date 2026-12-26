import argparse
import os

import numpy as np
import pandas as pd

from Grader import SemanticGrader, marks_from_score

RESULTS_DIR = "data/processed"
REFERENCE = ("Pandas in China and koalas in Australia are similar because both are specialists. "
             "Pandas eat almost only bamboo and koalas eat almost only eucalyptus leaves, so each "
             "can live only in a narrow habitat and cannot adapt easily when it changes. Pythons "
             "are different because they are generalists that can live in many kinds of habitats "
             "and eat many kinds of food, so they adapt to new places.")


def main():
    parser = argparse.ArgumentParser(description="How much do OCR mistakes change the marks?")
    parser.add_argument("--ocr", required=True, help="a result file from Evaluate_ocr.py")
    parser.add_argument("--grader", default="models/grader.joblib")
    parser.add_argument("--reference", default=REFERENCE, help="model answer, default is the team's answer for prompt 3")
    parser.add_argument("--max-marks", type=float, default=5.0)
    args = parser.parse_args()

    df = pd.read_csv(args.ocr, keep_default_na=False)
    grader = SemanticGrader(args.grader)
    true_scores = np.array(grader.score_many([(t, args.reference) for t in df["truth"]]))
    ocr_scores = np.array(grader.score_many([(p, args.reference) for p in df["prediction"]]))

    df["marks_from_true_text"] = [marks_from_score(s, args.max_marks) for s in true_scores]
    df["marks_from_ocr_text"] = [marks_from_score(s, args.max_marks) for s in ocr_scores]
    df["marks_change"] = df["marks_from_ocr_text"] - df["marks_from_true_text"]

    change = df["marks_change"].abs()
    out = os.path.join(RESULTS_DIR, "ocr_impact_" + os.path.basename(args.ocr))
    df[["image", "pen", "cer", "marks_from_true_text", "marks_from_ocr_text", "marks_change"]].to_csv(out, index=False)

    print(f"pages: {len(df)} | grader: {grader.tag} | marks out of {args.max_marks:g}")
    print(f"average marks from the true text: {df['marks_from_true_text'].mean():.2f}")
    print(f"average marks from the OCR text : {df['marks_from_ocr_text'].mean():.2f}")
    print(f"average change per page         : {change.mean():.2f} marks (absolute), "
          f"{df['marks_change'].mean():+.2f} marks (direction)")
    print(f"pages whose marks changed at all: {(change > 0).mean() * 100:.0f}% | "
          f"by 1 mark or more: {(change >= 1).mean() * 100:.0f}% | by 2 marks or more: {(change >= 2).mean() * 100:.0f}%")
    if true_scores.std() > 0 and ocr_scores.std() > 0:
        print(f"correlation between the two sets of scores: {np.corrcoef(true_scores, ocr_scores)[0, 1]:.3f}")
    else:
        print("correlation: not defined because all the scores are identical")
    print("average change by pen colour:", change.groupby(df["pen"]).mean().round(2).to_dict())
    print(f"saved: {out}")


if __name__ == "__main__":
    main()