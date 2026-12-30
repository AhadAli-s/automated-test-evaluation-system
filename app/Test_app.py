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