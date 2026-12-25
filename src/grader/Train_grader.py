import argparse
import json
import os

import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from Grader_features import SentenceEmbedder, TfidfEmbedder, clean, make_features

MOHLER_CSV = "data/raw/mohler/mohler_open_ended.csv"
SCIENTSBANK_DIR = "data/raw/scientsbank"
SCIENTSBANK_SPLITS = ["test_ua", "test_uq", "test_ud"]
CREDIT = {"correct": 1.0, "partially_correct_incomplete": 0.5}
MAX_SCORE = 5.0
RESULTS_DIR = "data/processed"


def load_mohler():
    df = pd.read_csv(MOHLER_CSV)
    df = df.rename(columns={"student_answer": "student", "instructor_answer": "reference"})
    df["student"] = df["student"].map(clean)
    df["reference"] = df["reference"].map(clean)
    df["score"] = df["score_avg"].astype(float)
    return df[["question", "reference", "student", "score"]]


def load_scientsbank(split):
    df = pd.read_csv(f"{SCIENTSBANK_DIR}/scientsbank_{split}.csv")
    df = df.rename(columns={"student_answer": "student", "reference_answer": "reference"})
    df["student"] = df["student"].map(clean)
    df["reference"] = df["reference"].map(clean)
    df["credit"] = df["label_name"].map(CREDIT).fillna(0.0)
    return df


def make_embedder(args):
    if args.embedder == "tfidf":
        return TfidfEmbedder()
    return SentenceEmbedder(rich=args.rich)


def make_negatives(df, ratio, seed=0):
    rng = np.random.default_rng(seed)
    references = df.drop_duplicates("question")[["question", "reference"]].reset_index(drop=True)
    picked = df.sample(frac=min(ratio, 1.0), random_state=seed).reset_index(drop=True)
    rows = []
    for _, r in picked.iterrows():
        other = references[references["question"] != r["question"]]
        wrong = other.iloc[int(rng.integers(len(other)))]
        rows.append({"question": r["question"], "reference": wrong["reference"],
                     "student": r["student"], "score": 0.0})
    return pd.DataFrame(rows)


def fit_grader(args, train):
    embedder = make_embedder(args)
    embedder.fit(list(train["student"]) + list(train["reference"]))

    X = make_features(embedder, train["student"], train["reference"])
    quality = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    quality.fit(X, train["score"])

    negatives = make_negatives(train, args.negatives)
    X_neg = make_features(embedder, negatives["student"], negatives["reference"])
    gate = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=1000))
    gate.fit(np.vstack([X, X_neg]), np.r_[np.ones(len(X)), np.zeros(len(X_neg))])
    return {"embedder": embedder, "quality": quality, "gate": gate, "max_score": MAX_SCORE}


def predict_parts(bundle, students, references):
    X = make_features(bundle["embedder"], students, references)
    quality = np.clip(bundle["quality"].predict(X), 0.0, MAX_SCORE)
    relevance = bundle["gate"].predict_proba(X)[:, 1]
    return quality, relevance


def gate_factor(relevance, low, high):
    return np.clip((np.asarray(relevance) - low) / max(high - low, 1e-6), 0.0, 1.0)


def final_scores(bundle, quality, relevance):
    return quality * gate_factor(relevance, bundle["gate_low"], bundle["gate_high"])


def pearson(a, b):
    return float(np.corrcoef(a, b)[0, 1])


def rmse(a, b):
    return float(np.sqrt(np.mean((np.asarray(a) - np.asarray(b)) ** 2)))


def cross_validate(args, df):
    groups = df["question"].values
    n = len(df)
    quality_oof, relevance_oof, mean_pred, raw = (np.zeros(n) for _ in range(4))
    wrong_relevance, gate_auc = [], []
    for train_idx, test_idx in GroupKFold(n_splits=args.folds).split(df, groups=groups):
        train, test = df.iloc[train_idx], df.iloc[test_idx]
        bundle = fit_grader(args, train)
        quality, relevance = predict_parts(bundle, test["student"], test["reference"])
        quality_oof[test_idx] = quality
        relevance_oof[test_idx] = relevance
        mean_pred[test_idx] = train["score"].mean()
        raw[test_idx] = bundle["embedder"].pair_features(test["student"], test["reference"])[:, 0]

        mismatched = make_negatives(test, 1.0, seed=1)
        _, rel_wrong = predict_parts(bundle, mismatched["student"], mismatched["reference"])
        wrong_relevance.extend(rel_wrong)
        labels = np.r_[np.ones(len(test)), np.zeros(len(mismatched))]
        gate_auc.append(roc_auc_score(labels, np.r_[relevance, rel_wrong]))

    truth = df["score"].values
    gate_high = float(np.percentile(relevance_oof, 100 * args.protect))
    gate_low = gate_high / 2.0
    factor = gate_factor(relevance_oof, gate_low, gate_high)
    gated = quality_oof * factor
    wrong_factor = gate_factor(wrong_relevance, gate_low, gate_high)
    return {
        "predict_mean": {"rmse": rmse(truth, mean_pred)},
        "raw_similarity": {"pearson": pearson(truth, raw), "spearman": float(spearmanr(truth, raw)[0])},
        "quality_only": {"pearson": pearson(truth, quality_oof), "spearman": float(spearmanr(truth, quality_oof)[0]),
                         "rmse": rmse(truth, quality_oof)},
        "with_gate": {"pearson": pearson(truth, gated), "spearman": float(spearmanr(truth, gated)[0]),
                      "rmse": rmse(truth, gated)},
        "gate": {"auc_matched_vs_mismatched": float(np.mean(gate_auc)),
                 "cutoff_zero_below": gate_low, "cutoff_full_above": gate_high,
                 "real_answers_reduced_pct": float(100 * np.mean(factor < 0.999)),
                 "mismatched_zeroed_pct": float(100 * np.mean(wrong_factor < 0.1))},
    }


def transfer_eval(bundle):
    results = {}
    for split in SCIENTSBANK_SPLITS:
        df = load_scientsbank(split)
        quality, relevance = predict_parts(bundle, df["student"], df["reference"])
        pred = final_scores(bundle, quality, relevance) / MAX_SCORE
        raw = bundle["embedder"].pair_features(df["student"], df["reference"])[:, 0]
        results[split] = {
            "answers": len(df),
            "spearman": float(spearmanr(df["credit"], pred)[0]),
            "auc_correct_vs_rest": float(roc_auc_score(df["credit"] == 1.0, pred)),
            "auc_any_credit_vs_none": float(roc_auc_score(df["credit"] > 0, pred)),
            "raw_similarity_auc_correct_vs_rest": float(roc_auc_score(df["credit"] == 1.0, raw)),
        }
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--embedder", default="tfidf", choices=["tfidf", "minilm"])
    parser.add_argument("--rich", action="store_true", help="minilm: add product and difference features")
    parser.add_argument("--negatives", type=float, default=1.0,
                        help="mismatched training pairs for the relevance gate, as a share of real pairs")
    parser.add_argument("--protect", type=float, default=0.10,
                        help="gate leaves at least this share of real answers untouched at the low end")
    parser.add_argument("--use-gate", action="store_true",
                        help="apply the relevance gate in the saved grader (it is always evaluated)")
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--out", default="models/grader.joblib")
    parser.add_argument("--no-save", action="store_true")
    args = parser.parse_args()

    df = load_mohler()
    print(f"Mohler: {len(df)} answers, {df['question'].nunique()} questions | "
          f"embedder: {args.embedder}{' rich' if args.rich else ''}")

    cv = cross_validate(args, df)
    print(f"\nMOHLER, {args.folds}-fold cross validation, each fold tests on unseen questions")
    print(f"  predict the average score : RMSE {cv['predict_mean']['rmse']:.3f}")
    print(f"  raw similarity only       : Pearson {cv['raw_similarity']['pearson']:.3f} | "
          f"Spearman {cv['raw_similarity']['spearman']:.3f}")
    q = cv["quality_only"]
    print(f"  quality scorer alone      : Pearson {q['pearson']:.3f} | Spearman {q['spearman']:.3f} "
          f"| RMSE {q['rmse']:.3f} (scores are 0 to 5)")
    w = cv["with_gate"]
    print(f"  plus relevance gate       : Pearson {w['pearson']:.3f} | Spearman {w['spearman']:.3f} "
          f"| RMSE {w['rmse']:.3f}")
    g = cv["gate"]
    print(f"  gate separates real from mismatched pairs with AUC {g['auc_matched_vs_mismatched']:.3f}; "
          f"it zeroes {g['mismatched_zeroed_pct']:.0f}% of mismatched answers "
          f"and reduces {g['real_answers_reduced_pct']:.0f}% of real answers")

    bundle = fit_grader(args, df)
    if args.use_gate:
        bundle["gate_low"] = cv["gate"]["cutoff_zero_below"]
        bundle["gate_high"] = cv["gate"]["cutoff_full_above"]
    else:
        bundle["gate_low"], bundle["gate_high"] = -1.0, 0.0
    bundle["gate_on"] = bool(args.use_gate)
    transfer = transfer_eval(bundle)
    print(f"\nSciEntsBank test sets, grader trained on Mohler only (different subject), "
          f"gate {'on' if args.use_gate else 'off'}")
    for split, r in transfer.items():
        print(f"  {split:8s} {r['answers']:5d} answers | Spearman {r['spearman']:.3f} | "
              f"AUC correct vs rest {r['auc_correct_vs_rest']:.3f} "
              f"(raw similarity {r['raw_similarity_auc_correct_vs_rest']:.3f}) | "
              f"AUC any credit {r['auc_any_credit_vs_none']:.3f}")

    tag = f"{args.embedder}{'_rich' if args.rich else ''}"
    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, f"grader_results_{tag}.json"), "w") as f:
        json.dump({"cv": cv, "transfer": transfer}, f, indent=2)

    if not args.no_save:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        bundle["tag"] = tag
        joblib.dump(bundle, args.out)
        print(f"\nsaved grader: {args.out}")


if __name__ == "__main__":
    main()