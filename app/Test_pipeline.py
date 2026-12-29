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