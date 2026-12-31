import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from streamlit.testing.v1 import AppTest
from streamlit.testing.v1.element_tree import FileUploader

ROOT = Path(__file__).resolve().parent.parent
LAYOUT = ROOT / "data" / "processed" / "omr_samples" / "layout_30q_4opt_1col"
HANDWRITTEN = pd.read_csv(ROOT / "data" / "processed" / "handwritten_prompt3.csv")
TESSERACT = "Tesseract (fast, much less accurate)"
ONE_PER_IMAGE = "One question per image"
ALL_ON_PAGE = "All answers on one page"
REFERENCE = ("Pandas and koalas are specialists that eat almost only bamboo or eucalyptus leaves, "
             "while pythons are generalists that live in many habitats and eat many foods.")
passed = []


def check(name, condition, detail=""):
    if not condition:
        raise AssertionError(f"FAILED: {name} {detail}")
    passed.append(name)
    print(f"ok   {name}")


def frames(at):
    return [d.value for d in at.dataframe]


TYPED = [
    ["1) A prototype program simulates the behaviour of", "portions of the desired software product."],
    ["2) The block inside a do while statement will", "execute at least once before the test."],
    ["3) A header file stores the class interface with", "data members and member function prototypes."],
]
MODEL = ["A prototype program simulates the behaviour of portions of the desired software product.",
         "The block inside a do while statement will execute at least once before the test.",
         "A header file stores the class interface with data members and member function prototypes."]


def typed_page_bytes():
    img = np.full((1575, 1960), 255, np.uint8)
    y = 160
    for block in TYPED:
        for line in block:
            cv2.putText(img, line, (80, y), cv2.FONT_HERSHEY_SIMPLEX, 1.7, 20, 3, cv2.LINE_AA)
            y += 150
        y += 60
    return cv2.imencode(".png", img)[1].tobytes()


def page_mode_checks():
    at = AppTest.from_file(str(ROOT / "app" / "App.py"), default_timeout=240).run()
    at.radio(key="reader").set_value(TESSERACT).run()
    check("all answers on one page is the default mode", at.radio(key="answer_mode").value == ALL_ON_PAGE)

    truths = pd.read_csv(LAYOUT / "truths.csv", dtype=str, keep_default_na=False).set_index("file")
    roll = truths.loc["student_01.png", "roll_number"]
    mcq_true = int(truths.loc["student_01.png", "true_score"])
    key_up, sheets_up, page_up = at.get("file_uploader")
    key_up.upload("answer_key.csv", (LAYOUT / "answer_key.csv").read_bytes(), "text/csv")
    sheets_up.upload("s1.jpg", (LAYOUT / "scans" / "student_01_heavy.jpg").read_bytes(), "image/jpeg")
    at.run()
    at.button(key="grade_mcq").click().run()

    at.button(key="read_pages").click().run()
    check("reading with no page uploaded shows a message", any("at least one page" in e.value for e in at.error))
    page_up = at.get("file_uploader")[2]
    page_up.upload(f"{roll}.png", typed_page_bytes(), "image/png")
    at.run()
    at.button(key="read_pages").click().run()
    check("reading with no model answers shows a message", any("model answer" in e.value for e in at.error))
    for i, ref in enumerate(MODEL):
        at.text_area(key=f"pq_ref_{i}").set_value(ref)
    at.run()
    at.text_input(key="pq_label_1").set_value("1").run()
    at.button(key="read_pages").click().run()
    check("duplicate question labels are refused", any("different label" in e.value for e in at.error))
    at.text_input(key="pq_label_1").set_value("2").run()
    at.button(key="read_pages").click().run()
    check("reading a page raises no error", not at.exception and not at.error, str([e.value for e in at.error]))
    check("no widget warnings on screen", not any("widget" in w.value.lower() for w in at.warning))

    wide = frames(at)[1]
    check("one row for the student with a column per question", len(wide) == 1 and {"1", "2", "3", "total"} <= set(wide.columns), str(wide))
    row = wide.iloc[0]
    check("each answer earns good marks", all(row[c] >= 4.0 for c in ["1", "2", "3"]), str(row.to_dict()))
    check("total is the sum", abs(row["total"] - (row["1"] + row["2"] + row["3"])) < 1e-9)

    first_box = at.text_area(key=f"ptext|{roll}.png|0")
    check("the first answer box holds the first answer", "prototype" in first_box.value.lower(), first_box.value)
    first_box.set_value("").run()
    wide = frames(at)[1]
    check("emptying a box gives zero for that question", wide.iloc[0]["1"] == 0.0, str(wide.iloc[0].to_dict()))

    report = frames(at)[-1]
    mine = report[report["student"] == roll].iloc[0]
    check("final report joins the MCQ score and the page marks", mine["mcq_correct"] == mcq_true
          and abs(mine["total_marks"] - (mcq_true + mine["short_marks"])) < 1e-9, str(mine.to_dict()))
    check("page mode raises no exception", not at.exception)


def main():
    start = time.time()
    at = AppTest.from_file(str(ROOT / "app" / "App.py"), default_timeout=240).run()
    check("app opens without errors", not at.exception, str([e.value for e in at.exception]))
    check("three tabs shown", len(at.tabs) == 3)
    at.radio(key="reader").set_value(TESSERACT).run()
    check("reader can be switched to Tesseract", at.radio(key="reader").value == TESSERACT)

    if not hasattr(FileUploader, "upload"):
        print("\nThe upload checks were skipped: this version of Streamlit cannot simulate file uploads "
              "in its test tool. The app itself is not affected.")
        print("Run: pip install -U streamlit   and then run this test again for the full set of checks.")
        print(f"\n{len(passed)} checks passed, upload checks skipped")
        return

    truths = pd.read_csv(LAYOUT / "truths.csv", dtype=str, keep_default_na=False).set_index("file")
    index = pd.read_csv(LAYOUT / "scan_index.csv")
    chosen = index[index["scan_file"].isin(["student_01_heavy.jpg", "student_02_light.jpg", "student_03_heavy.jpg"])]

    key_up, sheets_up, _ = at.get("file_uploader")
    key_up.upload("answer_key.csv", (LAYOUT / "answer_key.csv").read_bytes(), "text/csv")
    for name in chosen["scan_file"]:
        sheets_up.upload(name, (LAYOUT / "scans" / name).read_bytes(), "image/jpeg")
    at.run()
    at.button(key="grade_mcq").click().run()
    check("grading sheets raises no error", not at.exception and not at.error, str([e.value for e in at.error]))
    mcq = frames(at)[0]
    check("three sheets graded", len(mcq) == 3 and mcq["correct"].notna().all(), str(mcq))
    for _, s in chosen.iterrows():
        row = mcq[mcq["file"] == s["scan_file"]].iloc[0]
        truth = truths.loc[s["source_file"]]
        check(f"{s['scan_file']}: roll and score match the truth",
              row["roll"] == truth["roll_number"] and row["correct"] == int(truth["true_score"]), str(row.to_dict()))

    at.radio(key="answer_mode").set_value(ONE_PER_IMAGE).run()
    check("the one question per image mode can be chosen", at.radio(key="answer_mode").value == ONE_PER_IMAGE)
    rolls = [truths.loc[f, "roll_number"] for f in ["student_01.png", "student_02.png"]]
    pages = HANDWRITTEN[HANDWRITTEN["status"] == "ok"].head(3)
    at.text_area(key="reference_Q1").set_value(REFERENCE).run()
    answers_up = at.get("file_uploader")[2]
    names = [f"{rolls[0]}.png", f"{rolls[1]}.png", "unmatched.png"]
    for name, (_, page) in zip(names, pages.iterrows()):
        answers_up.upload(name, Path(page["path"]).read_bytes(), "image/png")
    at.run()
    at.button(key="read_Q1").click().run()
    check("reading handwriting raises no error", not at.exception and not at.error, str([e.value for e in at.error]))
    check("no widget warnings on screen", not any("widget" in w.value.lower() for w in at.warning),
          str([w.value for w in at.warning]))
    short = frames(at)[1]
    check("three handwritten answers graded", len(short) == 3 and set(short["student"]) == {rolls[0], rolls[1], "unmatched"})
    check("OCR text is shown", short["text"].str.len().min() > 40)

    box = at.text_area(key=f"text|Q1|{names[0]}")
    box.set_value(REFERENCE).run()
    short = frames(at)[1]
    full = short[short["student"] == rolls[0]].iloc[0]
    check("editing the text updates the marks", full["marks"] == 5.0, str(full.to_dict()))
    at.text_area(key=f"text|Q1|{names[1]}").set_value("").run()
    blank = frames(at)[1]
    blank = blank[blank["student"] == rolls[1]].iloc[0]
    check("no widget warnings after editing", not any("widget" in w.value.lower() for w in at.warning))
    check("a blank text gives zero marks", blank["marks"] == 0.0 and blank["note"] == "blank", str(blank.to_dict()))

    report = frames(at)[2]
    first = report[report["student"] == rolls[0]].iloc[0]
    check("final report joins MCQ and handwritten marks",
          first["mcq_correct"] == int(truths.loc["student_01.png", "true_score"]) and first["total_marks"] == first["mcq_correct"] + 5.0,
          str(first.to_dict()))
    check("students without a match stay in the report", "unmatched" in set(report["student"]))
    check("download buttons present", len(at.get("download_button")) >= 3)

    at.button(key="grade_mcq").click().run()
    check("grading with no key shows a message, not a crash", not at.exception)

    wrong_key = AppTest.from_file(str(ROOT / "app" / "App.py"), default_timeout=240).run()
    wk, ws, _ = wrong_key.get("file_uploader")
    wk.upload("answer_key.csv", b"question,answer\n1,A\n2,Z\n", "text/csv")
    ws.upload("s.jpg", (LAYOUT / "scans" / "student_01_light.jpg").read_bytes(), "image/jpeg")
    wrong_key.run()
    wrong_key.button(key="grade_mcq").click().run()
    check("a wrong answer key is explained", any("answer key" in e.value for e in wrong_key.error), str([e.value for e in wrong_key.error]))
    check("app did not crash on a wrong key", not wrong_key.exception)

    page_mode_checks()
    print(f"\n{len(passed)} checks passed in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()