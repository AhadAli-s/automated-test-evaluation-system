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