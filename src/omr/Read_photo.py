import argparse
import os

import cv2
import pandas as pd

from Omr_engine import OmrError, SheetConfig, read_sheet, score_sheet


def load_key(path):
    df = pd.read_csv(path)
    return dict(zip(df["question"].astype(int), df["answer"].astype(str).str.strip().str.upper()))


def main():
    parser = argparse.ArgumentParser(description="Read one photographed bubble sheet")
    parser.add_argument("photo")
    parser.add_argument("--questions", type=int, required=True)
    parser.add_argument("--options", type=int, required=True)
    parser.add_argument("--columns", type=int, default=1)
    parser.add_argument("--roll-digits", type=int, default=6)
    parser.add_argument("--key", help="answer key csv with columns question,answer")
    parser.add_argument("--debug", action="store_true", help="save an image with the marked bubbles")
    args = parser.parse_args()

    cfg = SheetConfig(questions=args.questions, options=args.options,
                      columns=args.columns, roll_digits=args.roll_digits)
    try:
        result = read_sheet(args.photo, cfg, keep_debug=args.debug)
    except OmrError as e:
        print(f"Could not read this sheet: {e}")
        if "cannot read image" in str(e):
            print("Check the file path and that the file is an image.")
        else:
            print("Check that all four black corner squares are visible, the page is flat, and the "
                  "question, option, column and roll digit numbers match the sheet.")
        raise SystemExit(1)

    print(f"roll number: {result['roll']}")
    answers = result["answers"]
    print("answers: " + " ".join(f"{q}:{answers[q] or '-'}" for q in sorted(answers)))
    blank = [q for q in sorted(answers) if answers[q] == ""]
    multi = [q for q in sorted(answers) if answers[q] == "*"]
    print(f"blank: {blank if blank else 'none'} | multiple marks: {multi if multi else 'none'}")
    for w in result["warnings"]:
        print("warning:", w)

    if args.key:
        key = load_key(args.key)
        correct, total = score_sheet(answers, key)
        print(f"score: {correct} of {total}")
        wrong = [q for q in sorted(key) if answers.get(q) != key[q]]
        print(f"questions not matching the key: {wrong if wrong else 'none'}")

    if args.debug:
        out = os.path.splitext(args.photo)[0] + "_read.png"
        cv2.imwrite(out, result["debug"])
        print(f"saved overlay: {out} (green circles are the bubbles the program counted as marked)")


if __name__ == "__main__":
    main()