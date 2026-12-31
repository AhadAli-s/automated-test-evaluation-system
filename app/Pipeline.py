import re
import sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
for sub in ("omr", "ocr", "grader"):
    path = str(ROOT / "src" / sub)
    if path not in sys.path:
        sys.path.insert(0, path)

from Align_answers import align_lines  # noqa: E402
from Grader import SemanticGrader, marks_from_score  # noqa: E402
from Ocr_engines import build_engine, transcribe  # noqa: E402
from Omr_engine import OmrError, SheetConfig, read_sheet, score_sheet  # noqa: E402
from Segment_lines import segment_lines  # noqa: E402

HANDWRITING_WIDTH = 1960
GRADER_PATH = ROOT / "models" / "grader.joblib"


def decode_image(data):
    gray = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError("this file is not a readable image")
    return gray


def normalize_handwriting(gray):
    scale = HANDWRITING_WIDTH / gray.shape[1]
    if abs(scale - 1.0) < 0.02:
        return gray
    interpolation = cv2.INTER_AREA if scale < 1 else cv2.INTER_CUBIC
    return cv2.resize(gray, None, fx=scale, fy=scale, interpolation=interpolation)


def load_key(file_or_path):
    df = pd.read_csv(file_or_path)
    df.columns = [str(c).strip().lower() for c in df.columns]
    if not {"question", "answer"} <= set(df.columns):
        raise ValueError("the answer key needs two columns named question and answer")
    key = {}
    for q, a in zip(df["question"], df["answer"]):
        key[int(q)] = str(a).strip().upper()
    return key


def check_key(key, cfg):
    problems = []
    expected = set(range(1, cfg.questions + 1))
    missing = sorted(expected - set(key))
    extra = sorted(set(key) - expected)
    if missing:
        problems.append(f"the key has no answer for questions {missing[:10]}")
    if extra:
        problems.append(f"the key has questions outside 1 to {cfg.questions}: {extra[:10]}")
    letters = "ABCDEFGH"[:cfg.options]
    bad = sorted(q for q, a in key.items() if a not in letters)
    if bad:
        problems.append(f"answers other than {', '.join(letters)} at questions {bad[:10]}")
    return problems


def grade_mcq(data, cfg, key):
    gray = decode_image(data)
    result = read_sheet(gray, cfg)
    correct, total = score_sheet(result["answers"], key)
    return {"roll": result["roll"], "answers": result["answers"], "correct": correct,
            "total": total, "warnings": result["warnings"]}


def mcq_row(filename, data, cfg, key):
    try:
        r = grade_mcq(data, cfg, key)
    except (OmrError, ValueError) as e:
        return {"file": filename, "roll": "", "correct": None, "total": None,
                "percent": None, "status": f"could not read: {e}"}
    status = "ok" if not r["warnings"] else "check: " + "; ".join(r["warnings"][:3])
    return {"file": filename, "roll": r["roll"], "correct": r["correct"], "total": r["total"],
            "percent": round(100.0 * r["correct"] / r["total"], 1) if r["total"] else None,
            "status": status}


def read_handwriting(data, engine):
    gray = normalize_handwriting(decode_image(data))
    text, line_texts = transcribe(gray, engine)
    return text, len(line_texts)


def clean_line(text):
    tokens = text.split()
    zeros = {i for i, t in enumerate(tokens) if re.fullmatch(r"0+", t)}
    kept = []
    for i, token in enumerate(tokens):
        if re.search(r"[A-Za-z]", token):
            kept.append(token)
        elif re.fullmatch(r"\d{1,4}", token) and not ({i - 1, i, i + 1} & zeros):
            kept.append(token)
    return " ".join(kept)


def is_text_line(text):
    return bool(re.search(r"[A-Za-z]{3,}", text))


def read_page_lines(data, engine):
    gray = normalize_handwriting(decode_image(data))
    lines, _ = segment_lines(gray)
    if not lines:
        return []
    texts = engine.read_lines([line["image"] for line in lines])
    cleaned = [clean_line(t) for t in texts]
    return [t for t in cleaned if is_text_line(t)]


def assign_page(lines, questions, grader):
    answers = [q["reference"] for q in questions]
    labels = [q["label"] for q in questions]
    return align_lines(lines, answers, grader.embedder, labels)


def grade_short(text, reference, max_marks, grader):
    result = grader.grade(text, reference)
    return {"fraction": result["score"], "marks": marks_from_score(result["score"], max_marks),
            "relevance": result["relevance"], "needs_review": result["needs_review"]}


def short_row(student, question, text, reference, max_marks, grader):
    g = grade_short(text, reference, max_marks, grader)
    note = "check this answer" if g["needs_review"] else ("blank" if not text.strip() else "")
    return {"student": student, "question": question, "text": text, "marks": g["marks"],
            "out_of": max_marks, "note": note}


def combine(mcq_df, short_df):
    if mcq_df is None or mcq_df.empty:
        base = pd.DataFrame(columns=["student", "mcq_correct", "mcq_total"])
    else:
        base = mcq_df[mcq_df["correct"].notna()][["roll", "correct", "total"]].copy()
        base.columns = ["student", "mcq_correct", "mcq_total"]
        base["student"] = base["student"].astype(str)
    if short_df is None or short_df.empty:
        wide = pd.DataFrame(columns=["student"])
    else:
        wide = short_df.pivot_table(index="student", columns="question", values="marks",
                                    aggfunc="first").reset_index()
        wide["student"] = wide["student"].astype(str)
        wide.columns = [c if c == "student" else f"{c} (marks)" for c in wide.columns]
    merged = base.merge(wide, on="student", how="outer")
    mark_cols = [c for c in merged.columns if c.endswith("(marks)")]
    merged["short_marks"] = merged[mark_cols].sum(axis=1, min_count=1) if mark_cols else np.nan
    merged["total_marks"] = merged[["mcq_correct", "short_marks"]].sum(axis=1, min_count=1)
    return merged.sort_values("student").reset_index(drop=True)


def load_grader():
    if not GRADER_PATH.exists():
        raise FileNotFoundError("models/grader.joblib is missing. Run: "
                                "python src/grader/Train_grader.py --embedder minilm")
    return SemanticGrader(str(GRADER_PATH))


__all__ = ["OmrError", "SheetConfig", "assign_page", "build_engine", "check_key", "clean_line",
           "combine", "decode_image", "grade_mcq", "grade_short", "is_text_line", "load_grader",
           "load_key", "mcq_row", "read_handwriting", "read_page_lines", "short_row"]