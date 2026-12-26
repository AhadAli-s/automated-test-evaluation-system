import argparse

import numpy as np

from Grader import SemanticGrader
from Train_grader import load_mohler

OFF_TOPIC = "The weather is nice today and I like pizza."


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="models/grader.joblib")
    parser.add_argument("--questions", type=int, default=4, help="how many Mohler questions to show")
    parser.add_argument("--seed", type=int, default=3)
    args = parser.parse_args()

    grader = SemanticGrader(args.model)
    df = load_mohler()
    rng = np.random.default_rng(args.seed)
    questions = df["question"].unique()
    picked = rng.choice(questions, size=min(args.questions, len(questions)), replace=False)

    off_topic_scores, wrong_question_scores = [], []
    for question in picked:
        rows = df[df["question"] == question]
        reference = rows["reference"].iloc[0]
        best = rows.sort_values("score").iloc[-1]
        worst = rows.sort_values("score").iloc[0]
        other = df[df["question"] != question].sample(1, random_state=int(rng.integers(1000))).iloc[0]

        cases = [
            ("copy of the reference", reference, None),
            (f"real student answer, teacher gave {best['score']:.1f} of 5", best["student"], best["score"]),
            (f"real student answer, teacher gave {worst['score']:.1f} of 5", worst["student"], worst["score"]),
            ("answer written for a different question", other["student"], None),
            ("off topic sentence", OFF_TOPIC, None),
            ("empty answer", "", None),
        ]
        print(f"\nQUESTION: {question[:110]}")
        print(f"REFERENCE: {reference[:110]}")
        for label, text, teacher in cases:
            score = grader.score(text, reference)
            note = f" (grader says {score * 5:.1f} of 5)" if teacher is not None else ""
            print(f"  {label:48s} -> {score:.2f}{note}")
            if label.startswith("off topic"):
                off_topic_scores.append(score)
            if label.startswith("answer written for a different"):
                wrong_question_scores.append(score)

    print(f"\nAverage score for off topic text: {np.mean(off_topic_scores):.2f} | "
          f"for answers to a different question: {np.mean(wrong_question_scores):.2f}")
    print("Both should be low. If they are above about 0.4, retrain with --use-gate.")


if __name__ == "__main__":
    main()