import argparse
import random
import string

import numpy as np

import Align_answers as A
from Grader import SemanticGrader
from Grader_features import TfidfEmbedder
from Train_grader import load_mohler


def make_page(rows, rng, noise, junk):
    lines, truth = [], []
    for q, row in enumerate(rows):
        words = row["student"].split()
        i = 0
        while i < len(words):
            n = rng.randint(5, 9)
            chunk = " ".join(words[i:i + n])
            i += n
            chars = []
            for c in chunk:
                r = rng.random()
                if c.isalpha() and r < noise:
                    chars.append(rng.choice(string.ascii_lowercase))
                elif c.isalpha() and r < noise * 1.15:
                    continue
                else:
                    chars.append(c)
            lines.append("".join(chars))
            truth.append(q)
    if junk:
        for _ in range(junk):
            pos = rng.randrange(1, max(2, len(lines)))
            lines.insert(pos, "000 000")
            truth.insert(pos, truth[pos - 1])
    return lines, truth


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--embedder", default="saved", choices=["saved", "tfidf"])
    parser.add_argument("--questions", type=int, default=5)
    parser.add_argument("--pages", type=int, default=150)
    args = parser.parse_args()

    df = load_mohler()
    if args.embedder == "saved":
        embedder = SemanticGrader().embedder
        print("embedder: the saved grader's (", type(embedder).__name__, ")")
    else:
        embedder = TfidfEmbedder().fit(list(df["student"]) + list(df["reference"]))
        print("embedder: TF-IDF word matching")

    good = df[df["score"] >= 3.5]
    questions = df.drop_duplicates("question")["question"].tolist()
    print(f"{args.pages} simulated pages per row, {args.questions} questions each, typed answers with simulated OCR damage\n")
    print("character noise | lines labelled right: alignment | equal split of the lines | pages with every line right")
    for noise in (0.0, 0.1, 0.2, 0.3):
        rng = random.Random(7)
        hits = base_hits = total = perfect = 0
        for _ in range(args.pages):
            qs = rng.sample(questions, args.questions)
            rows = [good[good["question"] == q].sample(1, random_state=rng.randrange(10 ** 6)).iloc[0] for q in qs]
            answers = [df[df["question"] == q]["reference"].iloc[0] for q in qs]
            lines, truth = make_page(rows, rng, noise, junk=1 if noise >= 0.2 else 0)
            assigned, _ = A.align_lines(lines, answers, embedder)
            equal = [min(int(i * args.questions / len(lines)), args.questions - 1) for i in range(len(lines))]
            hits += sum(a == t for a, t in zip(assigned, truth))
            base_hits += sum(a == t for a, t in zip(equal, truth))
            perfect += all(a == t for a, t in zip(assigned, truth))
            total += len(lines)
        print(f"     {noise:.1f}        |             {100 * hits / total:5.1f}%            |         {100 * base_hits / total:5.1f}%         |       {100 * perfect / args.pages:5.1f}%")


if __name__ == "__main__":
    main()