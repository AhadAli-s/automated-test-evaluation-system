import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  
import streamlit as st  
import Pipeline as P  

TROCR = "TrOCR small (accurate, slower)"
TESSERACT = "Tesseract (fast, much less accurate)"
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

st.session_state.setdefault("mcq_rows", [])
st.session_state.setdefault("ocr", {})
st.session_state.setdefault("questions", {})

st.title("Automated Test Evaluation System")
st.caption("Grades bubble sheets, reads handwritten short answers and scores them by meaning.")

with st.sidebar:
    st.header("Settings")
    engine_choice = st.radio("Handwriting reader", [TROCR, TESSERACT], index=0)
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