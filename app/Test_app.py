import time
from pathlib import Path

import pandas as pd
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
LAYOUT = ROOT / "data" / "processed" / "omr_samples" / "layout_30q_4opt_1col"
HANDWRITTEN = pd.read_csv(ROOT / "data" / "processed" / "handwritten_prompt3.csv")
TESSERACT = "Tesseract (fast, much less accurate)"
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

def main():
    start = time.time()
    at = AppTest.from_file(str(ROOT / "app" / "App.py"), default_timeout=240).run()
    check("app opens without errors", not at.exception, str([e.value for e in at.exception]))
    check("three tabs shown", len(at.tabs) == 3)
    at.radio[0].set_value(TESSERACT).run()
    check("reader can be switched to Tesseract", at.radio[0].value == TESSERACT)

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

    print(f"\n{len(passed)} checks passed in {time.time() - start:.0f} s")


if __name__ == "__main__":
    main()