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