import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

import Pipeline as P  # noqa: E402

TROCR = "TrOCR small (accurate, slower)"
TESSERACT = "Tesseract (fast, much less accurate)"
IMAGE_TYPES = ["jpg", "jpeg", "png"]