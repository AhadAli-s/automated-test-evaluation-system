import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import Pipeline as P  # noqa: E402

TROCR = "TrOCR small (accurate, slower)"
TESSERACT = "Tesseract (fast, much less accurate)"
ONE_PER_IMAGE = "One question per image"
ALL_ON_PAGE = "All answers on one page"
IMAGE_TYPES = ["jpg", "jpeg", "png"]

st.set_page_config(page_title="Automated Test Evaluation System", layout="wide")


@st.cache_resource(show_spinner="Loading the handwriting reader. The first time takes a minute.")
def get_engine(choice):
    return P.build_engine("trocr" if choice == TROCR else "tesseract")


@st.cache_resource(show_spinner="Loading the answer grader.")
def get_grader():
    return P.load_grader()


def to_csv(df):
    return df.to_csv(index=False).encode("utf-8")


def student_id(filename):
    return Path(filename).stem


def page_rows(grader):
    rows = []
    for name, page in st.session_state["pages"].items():
        for i, q in enumerate(page["questions"]):
            rows.append(P.short_row(student_id(name), q["label"], page["texts"][i], q["reference"],
                                    q["max_marks"], grader))
    return rows


st.session_state.setdefault("mcq_rows", [])
st.session_state.setdefault("ocr", {})
st.session_state.setdefault("questions", {})
st.session_state.setdefault("pages", {})

st.title("Automated Test Evaluation System")
st.caption("Grades bubble sheets, reads handwritten short answers and scores them by meaning.")

with st.sidebar:
    st.header("Settings")
    engine_choice = st.radio("Handwriting reader", [TROCR, TESSERACT], index=0, key="reader")
    st.subheader("Bubble sheet layout")
    st.caption("These must match the printed sheet.")
    questions = st.number_input("Number of questions", 1, 200, 30)
    options = st.number_input("Options per question", 2, 8, 4)
    columns = st.number_input("Columns of questions", 1, 4, 1)
    roll_digits = st.number_input("Roll number digits", 1, 10, 6)

cfg = P.SheetConfig(questions=int(questions), options=int(options),
                    columns=int(columns), roll_digits=int(roll_digits))

tab_mcq, tab_short, tab_report = st.tabs(["1. MCQ sheets", "2. Handwritten answers", "3. Final report"])

with tab_mcq:
    st.subheader("Multiple choice sheets")
    key_file = st.file_uploader("Answer key: a CSV with the columns question and answer",
                                type=["csv"], key="key_file")
    sheet_files = st.file_uploader("Photos or scans of the filled bubble sheets", type=IMAGE_TYPES,
                                   accept_multiple_files=True, key="sheet_files")
    if st.button("Grade the sheets", key="grade_mcq"):
        if key_file is None or not sheet_files:
            st.error("Upload the answer key and at least one sheet first.")
        else:
            try:
                key = P.load_key(key_file)
            except Exception as e:
                st.error(f"The answer key could not be read: {e}")
                key = None
            if key is not None:
                problems = P.check_key(key, cfg)
                if problems:
                    st.error("The answer key does not match the sheet settings: " + "; ".join(problems))
                else:
                    rows = []
                    progress = st.progress(0.0)
                    for i, f in enumerate(sheet_files):
                        rows.append(P.mcq_row(f.name, f.getvalue(), cfg, key))
                        progress.progress((i + 1) / len(sheet_files))
                    st.session_state["mcq_rows"] = rows
    if st.session_state["mcq_rows"]:
        mcq_df = pd.DataFrame(st.session_state["mcq_rows"])
        unread = int(mcq_df["correct"].isna().sum())
        st.success(f"{len(mcq_df) - unread} sheets graded" + (f", {unread} could not be read" if unread else ""))
        st.dataframe(mcq_df, hide_index=True)
        st.download_button("Download MCQ results (CSV)", to_csv(mcq_df), "mcq_results.csv", "text/csv")

with tab_short:
    st.subheader("Handwritten short answers")
    mode = st.radio("How are the answers written?", [ALL_ON_PAGE, ONE_PER_IMAGE], horizontal=True,
                    key="answer_mode")
    st.caption("Name each image file after the student's roll number, for example 512382.png, "
               "so the final report can match students.")

    if mode == ONE_PER_IMAGE:
        label = st.text_input("Question label", "Q1").strip() or "Q1"
        reference = st.text_area("Model answer written by the teacher", height=100,
                                 key=f"reference_{label}")
        max_marks = st.number_input("Marks for this question", 0.5, 100.0, 5.0, 0.5, key=f"marks_{label}")
        answer_files = st.file_uploader("Photos or scans of the handwritten answers", type=IMAGE_TYPES,
                                        accept_multiple_files=True, key=f"answers_{label}")
        if st.button("Read handwriting and grade", key=f"read_{label}"):
            if not reference.strip() or not answer_files:
                st.error("Write the model answer and upload at least one image first.")
            else:
                engine = get_engine(engine_choice)
                st.session_state["questions"][label] = {"reference": reference, "max_marks": float(max_marks)}
                progress = st.progress(0.0)
                for i, f in enumerate(answer_files):
                    try:
                        text, _ = P.read_handwriting(f.getvalue(), engine)
                    except ValueError as e:
                        st.warning(f"{f.name}: {e}")
                        text = None
                    if text is not None:
                        st.session_state["ocr"][(label, f.name)] = {"text": text, "image": f.getvalue()}
                        st.session_state[f"text|{label}|{f.name}"] = text
                    progress.progress((i + 1) / len(answer_files))

        entries = {k: v for k, v in st.session_state["ocr"].items() if k[0] == label}
        meta = st.session_state["questions"].get(label)
        if entries and meta:
            grader = get_grader()
            st.write("Check the text the program read and correct it if needed. Marks update straight away.")
            rows = []
            for (q, name), entry in entries.items():
                box_key = f"text|{q}|{name}"
                st.session_state.setdefault(box_key, entry["text"])
                with st.expander(f"{name}", expanded=False):
                    st.image(entry["image"], width=700)
                    entry["text"] = st.text_area("Text read from the handwriting", key=box_key, height=120)
                rows.append(P.short_row(student_id(name), q, entry["text"], meta["reference"],
                                        meta["max_marks"], grader))
            short_df = pd.DataFrame(rows)
            flagged = int((short_df["note"] == "check this answer").sum())
            if flagged:
                st.warning(f"{flagged} answers look unrelated to the question and need a teacher's check.")
            st.dataframe(short_df[["student", "marks", "out_of", "note", "text"]], hide_index=True)
            st.download_button("Download this question's marks (CSV)", to_csv(short_df), f"{label}_marks.csv", "text/csv")

    else:
        st.write("Write each model answer once. Every student's page is then split into the answers "
                 "automatically, using the meaning of the text and the order of the questions.")
        count = int(st.number_input("Number of questions on the page", 1, 12, 3, key="page_count"))
        page_questions = []
        for i in range(count):
            c1, c2, c3 = st.columns([1, 7, 1])
            label_i = c1.text_input("Label", value=str(i + 1), key=f"pq_label_{i}").strip() or str(i + 1)
            reference_i = c2.text_area(f"Model answer {i + 1}", key=f"pq_ref_{i}", height=70)
            marks_i = c3.number_input("Marks", 0.5, 100.0, 5.0, 0.5, key=f"pq_marks_{i}")
            page_questions.append({"label": label_i, "reference": reference_i, "max_marks": float(marks_i)})
        page_files = st.file_uploader("Photos or scans of the students' answer pages", type=IMAGE_TYPES,
                                      accept_multiple_files=True, key="page_files")
        if st.button("Read pages and grade", key="read_pages"):
            labels = [q["label"] for q in page_questions]
            if not page_files:
                st.error("Upload at least one page first.")
            elif any(not q["reference"].strip() for q in page_questions):
                st.error("Write a model answer for every question first.")
            elif len(set(labels)) != len(labels):
                st.error("Each question needs a different label.")
            else:
                engine = get_engine(engine_choice)
                grader = get_grader()
                progress = st.progress(0.0)
                for i, f in enumerate(page_files):
                    try:
                        lines = P.read_page_lines(f.getvalue(), engine)
                    except ValueError as e:
                        st.warning(f"{f.name}: {e}")
                        lines = None
                    if lines is not None:
                        assigned, texts = P.assign_page(lines, page_questions, grader)
                        st.session_state["pages"][f.name] = {
                            "image": f.getvalue(), "lines": lines, "assigned": assigned,
                            "questions": [dict(q) for q in page_questions], "texts": list(texts)}
                        for j, t in enumerate(texts):
                            st.session_state[f"ptext|{f.name}|{j}"] = t
                    progress.progress((i + 1) / len(page_files))

        pages = st.session_state["pages"]
        if pages:
            grader = get_grader()
            st.write("The program decided which lines belong to which question. Check each box and "
                     "correct the text if a line went to the wrong question. Marks update straight away.")
            for name, page in pages.items():
                with st.expander(f"{name}  ({len(page['lines'])} lines read)", expanded=False):
                    st.image(page["image"], width=700)
                    for j, q in enumerate(page["questions"]):
                        box_key = f"ptext|{name}|{j}"
                        st.session_state.setdefault(box_key, page["texts"][j])
                        page["texts"][j] = st.text_area(f"Answer {q['label']}", key=box_key, height=80)
            long_df = pd.DataFrame(page_rows(grader))
            order = [q["label"] for q in next(iter(pages.values()))["questions"]]
            wide = long_df.pivot_table(index="student", columns="question", values="marks",
                                       aggfunc="first", sort=False).reindex(columns=order)
            wide["total"] = wide.sum(axis=1)
            flagged = int((long_df["note"] == "check this answer").sum())
            if flagged:
                st.warning(f"{flagged} answers look unrelated to their question and need a teacher's check.")
            st.dataframe(wide.reset_index(), hide_index=True)
            with st.expander("Details of every answer"):
                st.dataframe(long_df[["student", "question", "marks", "out_of", "note", "text"]], hide_index=True)
            st.download_button("Download the marks (CSV)", to_csv(long_df), "page_marks.csv", "text/csv")

with tab_report:
    st.subheader("Final report")
    short_rows = []
    grader = None
    if st.session_state["ocr"] or st.session_state["pages"]:
        grader = get_grader()
    for (q, name), entry in st.session_state["ocr"].items():
        meta = st.session_state["questions"].get(q)
        if meta:
            short_rows.append(P.short_row(student_id(name), q, entry["text"], meta["reference"],
                                          meta["max_marks"], grader))
    if st.session_state["pages"]:
        short_rows.extend(page_rows(grader))
    mcq_df = pd.DataFrame(st.session_state["mcq_rows"]) if st.session_state["mcq_rows"] else None
    short_df = pd.DataFrame(short_rows) if short_rows else None
    if mcq_df is None and short_df is None:
        st.info("Grade some sheets in the first two tabs and the combined report appears here.")
    else:
        report = P.combine(mcq_df, short_df)
        st.write("Students are matched by roll number: the number read from the bubble sheet "
                 "and the name of the handwritten answer file.")
        st.dataframe(report, hide_index=True)
        st.download_button("Download the final report (CSV)", to_csv(report), "final_report.csv", "text/csv")