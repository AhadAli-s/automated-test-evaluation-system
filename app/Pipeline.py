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

from Grader import SemanticGrader, marks_from_score  # noqa: E402
from Ocr_engines import build_engine, transcribe  # noqa: E402
from Omr_engine import OmrError, SheetConfig, read_sheet, score_sheet  # noqa: E402

HANDWRITING_WIDTH = 1960
GRADER_PATH = ROOT / "models" / "grader.joblib"

def decode_image(data):
    gray = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise ValueError("this file is not a readable image")
    return gray