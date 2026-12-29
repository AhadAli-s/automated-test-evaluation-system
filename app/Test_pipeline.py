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