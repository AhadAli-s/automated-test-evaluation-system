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


def test_keys():
    cfg = P.SheetConfig(questions=5, options=4)
    good = pd.DataFrame({"question": [1, 2, 3, 4, 5], "answer": ["a", "B", "c", "D", "A"]})
    buf = io.StringIO(good.to_csv(index=False))
    key = P.load_key(buf)
    check("key reads lower case letters", key[1] == "A" and len(key) == 5)
    check("good key has no problems", P.check_key(key, cfg) == [])
    check("missing question found", any("no answer" in p for p in P.check_key({1: "A", 2: "B"}, cfg)))
    check("wrong letter found", any("other than" in p for p in P.check_key({1: "A", 2: "B", 3: "C", 4: "D", 5: "E"}, cfg)))
    check("extra question found", any("outside" in p for p in P.check_key({**key, 9: "A"}, cfg)))
    try:
        P.load_key(io.StringIO("q,a\n1,A\n"))
        check("reject key with wrong columns", False)
    except ValueError:
        check("reject key with wrong columns", True)