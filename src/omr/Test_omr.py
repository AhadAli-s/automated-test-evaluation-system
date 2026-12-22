import os
import json
import cv2
import pandas as pd

from Omr_engine import SheetConfig, read_sheet, score_sheet, OmrError

BASE = "data/processed/omr_samples"
RESULTS_CSV = "data/processed/omr_results.csv"
DEBUG_DIR = "data/processed/omr_debug"


def evaluate_layout(name, rows_out):
    folder = os.path.join(BASE, name)
    with open(os.path.join(folder, "meta.json")) as f:
        meta = json.load(f)

    cfg = SheetConfig(
        questions=meta["questions"],
        options=len(meta["options"]),
        columns=meta["columns"],
        roll_digits=len(meta["roll_centers"]),
    )

    key_df = pd.read_csv(os.path.join(folder, "answer_key.csv"))
    key = dict(zip(key_df["question"], key_df["answer"]))
    truths = pd.read_csv(os.path.join(folder, "truths.csv"), dtype=str, keep_default_na=False)
    truth_by_file = {row["file"]: row for _, row in truths.iterrows()}

    jobs = []
    for fname in sorted(os.listdir(os.path.join(folder, "clean"))):
        jobs.append(("clean", fname, os.path.join(folder, "clean", fname), fname))
    scan_index = pd.read_csv(os.path.join(folder, "scan_index.csv"))
    for _, s in scan_index.iterrows():
        jobs.append((s["severity"], s["scan_file"], os.path.join(folder, "scans", s["scan_file"]),
                     s["source_file"]))

    saved_debug = set()
    for source, fname, path, truth_file in jobs:
        truth = truth_by_file[truth_file]
        row = {"layout": name, "source": source, "file": fname}
        try:
            result = read_sheet(path, cfg, keep_debug=True)
        except OmrError as e:
            row.update({"status": "error", "error": str(e), "answers_correct": 0,
                        "answers_total": cfg.questions, "roll_ok": False, "score_ok": False})
            rows_out.append(row)
            continue

        correct_reads = sum(1 for q in range(1, cfg.questions + 1)
                            if result["answers"][q] == truth[f"Q{q}"])
        score, total = score_sheet(result["answers"], key)
        row.update({
            "status": "ok",
            "error": "",
            "answers_correct": correct_reads,
            "answers_total": cfg.questions,
            "roll_ok": result["roll"] == truth["roll_number"],
            "score_ok": score == int(truth["true_score"]),
            "read_score": score,
            "true_score": int(truth["true_score"]),
        })
        rows_out.append(row)

        if (name, source) not in saved_debug:
            os.makedirs(DEBUG_DIR, exist_ok=True)
            cv2.imwrite(os.path.join(DEBUG_DIR, f"{name}_{source}.png"), result["debug"])
            saved_debug.add((name, source))


def main():
    rows = []
    for name in sorted(os.listdir(BASE)):
        if os.path.exists(os.path.join(BASE, name, "scan_index.csv")):
            evaluate_layout(name, rows)

    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_CSV, index=False)

    df["read_ok"] = (df["status"] == "ok").astype(int)
    grouped = df.groupby(["layout", "source"]).agg(
        sheets=("file", "count"),
        read_ok=("read_ok", "sum"),
        answers_correct=("answers_correct", "sum"),
        answers_total=("answers_total", "sum"),
        roll_ok=("roll_ok", "mean"),
        score_ok=("score_ok", "mean"),
    )
    summary = pd.DataFrame({
        "sheets": grouped["sheets"],
        "read_ok": grouped["read_ok"],
        "answer_acc_%": (100 * grouped["answers_correct"] / grouped["answers_total"]).round(2),
        "roll_acc_%": (100 * grouped["roll_ok"]).round(1),
        "score_exact_%": (100 * grouped["score_ok"]).round(1),
    })
    print(summary.to_string())

    overall = {
        "sheets": len(df),
        "answer_acc_%": round(float(100 * df["answers_correct"].sum() / df["answers_total"].sum()), 2),
        "roll_acc_%": round(float(100 * df["roll_ok"].mean()), 1),
        "score_exact_%": round(float(100 * df["score_ok"].mean()), 1),
        "errors": int((df["status"] == "error").sum()),
    }
    print("\nOVERALL:", overall)
    errors = df[df["status"] == "error"]
    if len(errors):
        print("\nERRORS:")
        print(errors[["layout", "source", "file", "error"]].to_string(index=False))


if __name__ == "__main__":
    main()