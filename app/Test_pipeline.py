import io
import json
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

import Pipeline as P

ROOT = P.ROOT
SAMPLES = ROOT / "data" / "processed" / "omr_samples"
HANDWRITTEN = ROOT / "data" / "processed" / "handwritten_prompt3.csv"
passed = []


def check(name, condition, detail=""):
    if not condition:
        raise AssertionError(f"FAILED: {name} {detail}")
    passed.append(name)
    print(f"ok   {name}")


def test_images():
    scan = next((SAMPLES / "layout_30q_4opt_1col" / "scans").glob("student_01_heavy.jpg"))
    gray = P.decode_image(scan.read_bytes())
    check("decode a photo", gray.ndim == 2 and gray.shape[0] > 1000)
    try:
        P.decode_image(b"this is not an image")
        check("reject a non-image", False)
    except ValueError:
        check("reject a non-image", True)
    big = cv2.resize(gray, None, fx=2, fy=2)
    check("handwriting normalised to 1960 wide", P.normalize_handwriting(big).shape[1] == 1960)
    check("1960 wide image left alone", P.normalize_handwriting(np.zeros((100, 1960), np.uint8)).shape[1] == 1960)


def test_keys():
    cfg = P.SheetConfig(questions=5, options=4)
    good = pd.DataFrame({"question": [1, 2, 3, 4, 5], "answer": ["a", "B", "c", "D", "A"]})
    buf = io.StringIO(good.to_csv(index=False))
    key = P.load_key(buf)
    check("key reads lower case letters", key[1] == "A" and len(key) == 5)
    check("good key has no problems", P.check_key(key, cfg) == [])
    check("missing question found", any("no answer" in p for p in P.check_key({1: "A", 2: "B"}, cfg)))
    check("wrong letter found", any("other than" in p for p in P.check_key({1: "A", 2: "B", 3: "C", 4: "D", 5: "E"}, cfg)))
    check("extra question found", any("outside" in p for p in P.check_key({**key, 9: "A"}, cfg)))
    try:
        P.load_key(io.StringIO("q,a\n1,A\n"))
        check("reject key with wrong columns", False)
    except ValueError:
        check("reject key with wrong columns", True)


def test_mcq():
    total = wrong = 0
    for layout in sorted(p for p in SAMPLES.iterdir() if (p / "scan_index.csv").exists()):
        meta = json.loads((layout / "meta.json").read_text())
        cfg = P.SheetConfig(questions=meta["questions"], options=len(meta["options"]),
                            columns=meta["columns"], roll_digits=len(meta["roll_centers"]))
        key = P.load_key(layout / "answer_key.csv")
        truths = pd.read_csv(layout / "truths.csv", dtype=str, keep_default_na=False).set_index("file")
        index = pd.read_csv(layout / "scan_index.csv")
        for _, s in index.head(8).iterrows():
            row = P.mcq_row(s["scan_file"], (layout / "scans" / s["scan_file"]).read_bytes(), cfg, key)
            truth = truths.loc[s["source_file"]]
            total += 1
            if row["roll"] != truth["roll_number"] or row["correct"] != int(truth["true_score"]):
                wrong += 1
    check(f"MCQ rows match ground truth ({total} sheets, 3 layouts)", wrong == 0, f"{wrong} wrong")

    layout = SAMPLES / "layout_30q_4opt_1col"
    cfg = P.SheetConfig(questions=30, options=4)
    key = P.load_key(layout / "answer_key.csv")
    bad = P.mcq_row("junk.jpg", b"not an image", cfg, key)
    check("unreadable file reported, not crashed", bad["status"].startswith("could not read"))
    handwriting = next((ROOT / "data" / "raw" / "handwritten_asap" / "prompt-3").glob("*.png"))
    notsheet = P.mcq_row("page.png", handwriting.read_bytes(), cfg, key)
    check("non-sheet photo reported, not crashed", notsheet["status"].startswith("could not read"))
    wrong_cfg = P.mcq_row("a.jpg", (layout / "scans" / "student_01_light.jpg").read_bytes(),
                          P.SheetConfig(questions=40, options=4), {q: "A" for q in range(1, 41)})
    check("wrong sheet settings reported, not crashed", wrong_cfg["status"].startswith("could not read"))


def test_short(engine, grader):
    df = pd.read_csv(HANDWRITTEN)
    row = df[df["status"] == "ok"].iloc[0]
    data = Path(row["path"]).read_bytes()
    start = time.time()
    text, lines = P.read_handwriting(data, engine)
    check(f"handwriting read ({lines} lines, {time.time() - start:.1f} s)", lines >= 3 and len(text) > 40)

    reference = ("Pandas and koalas are specialists that eat almost only bamboo or eucalyptus leaves, "
                 "while pythons are generalists that live in many habitats and eat many foods.")
    good = P.short_row("512382", "Q1", str(row["text"]), reference, 5, grader)
    check("true transcript earns marks", good["marks"] >= 2.5, str(good))
    empty = P.short_row("512383", "Q1", "", reference, 5, grader)
    check("blank answer gets zero and a note", empty["marks"] == 0 and empty["note"] == "blank")
    off = P.short_row("512384", "Q1", "The weather is nice today and I like pizza.", reference, 5, grader)
    check("off topic answer is flagged", off["note"] == "check this answer", str(off))
    copy = P.short_row("512385", "Q1", reference, reference, 5, grader)
    check("copy of reference earns full marks", copy["marks"] == 5.0)

    short_df = pd.DataFrame([good, empty, off, copy])
    short_df["question"] = ["Q1", "Q1", "Q1", "Q2"]
    mcq_df = pd.DataFrame([
        {"file": "a.jpg", "roll": "512382", "correct": 20, "total": 30},
        {"file": "b.jpg", "roll": "999999", "correct": 10, "total": 30},
        {"file": "c.jpg", "roll": "", "correct": None, "total": None},
    ])
    combined = P.combine(mcq_df, short_df)
    first = combined[combined["student"] == "512382"].iloc[0]
    check("combined report adds MCQ and short marks",
          first["mcq_correct"] == 20 and first["total_marks"] == 20 + first["short_marks"], str(first.to_dict()))
    check("students without a match are kept", {"999999", "512383"} <= set(combined["student"]))
    check("combine works with nothing uploaded", P.combine(None, None).empty)


TYPED_ANSWERS = [
    ["1) A prototype program simulates the behaviour of", "portions of the desired software product."],
    ["2) The block inside a do while statement will", "execute at least once before the test."],
    ["3) A header file stores the class interface with", "data members and member function prototypes."],
]
MODEL_ANSWERS = [" ".join(t.split(") ", 1)[-1] if i == 0 else t for i, t in enumerate(block)) for block in TYPED_ANSWERS]


def typed_page_bytes():
    img = np.full((1575, 1960), 255, np.uint8)
    y = 160
    for block in TYPED_ANSWERS:
        for line in block:
            cv2.putText(img, line, (80, y), cv2.FONT_HERSHEY_SIMPLEX, 1.7, 20, 3, cv2.LINE_AA)
            y += 150
        y += 60
    return cv2.imencode(".png", img)[1].tobytes()


def test_page(engine, grader):
    check("junk tokens removed from a line", P.clean_line("100 000 000 000 station # ' ' It may weaken") == "station It may weaken")
    check("real numbers are kept", P.clean_line("the answer is 42") == "the answer is 42")
    check("zeros only line is not text", not P.is_text_line(P.clean_line("0 000 000")))
    check("single word line is text", P.is_text_line("Consequences"))

    lines = P.read_page_lines(typed_page_bytes(), engine)
    check(f"typed page read as 6 lines", len(lines) == 6, str(lines))
    questions = [{"label": str(i + 1), "reference": MODEL_ANSWERS[i], "max_marks": 5.0} for i in range(3)]
    assigned, texts = P.assign_page(lines, questions, grader)
    check("lines assigned to the right questions", assigned == [0, 0, 1, 1, 2, 2], str(assigned))
    rows = [P.short_row("512382", q["label"], texts[i], q["reference"], q["max_marks"], grader) for i, q in enumerate(questions)]
    check("each assigned answer earns good marks", all(r["marks"] >= 4.0 for r in rows), str([r["marks"] for r in rows]))
    swapped = [P.short_row("512382", "1", texts[1], MODEL_ANSWERS[0], 5.0, grader)]
    check("an answer under the wrong question earns far less", swapped[0]["marks"] < rows[0]["marks"] - 1.0, str(swapped[0]))
    check("empty page gives empty answers", P.assign_page([], questions, grader) == ([], ["", "", ""]))
    one = P.assign_page(lines, questions[:1], grader)
    check("a single question takes every line", one[0] == [0] * 6)


def main():
    start = time.time()
    test_images()
    test_keys()
    test_mcq()
    try:
        engine = P.build_engine("tesseract")
        engine.read_lines([np.full((60, 300), 255, np.uint8)])
    except Exception as e:
        print("skipped handwriting tests, Tesseract not available:", e)
        engine = None
    if engine is not None:
        grader = P.load_grader()
        test_short(engine, grader)
        test_page(engine, grader)
    print(f"\n{len(passed)} checks passed in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()