import os
import json
import random
import numpy as np
import cv2
import pandas as pd
from PIL import Image

DPI = 150
W, H = 1240, 1754
OUT_DIR = "data/processed/omr_samples"
FONT = cv2.FONT_HERSHEY_SIMPLEX
LETTERS = ["A", "B", "C", "D", "E"]

LAYOUTS = {
    "layout_30q_4opt_1col": {
        "questions": 30, "options": 4, "columns": 1,
        "radius": 12, "row_pitch": 36, "opt_gap": 90,
    },
    "layout_50q_5opt_2col": {
        "questions": 50, "options": 5, "columns": 2,
        "radius": 12, "row_pitch": 40, "opt_gap": 70,
    },
    "layout_60q_4opt_3col": {
        "questions": 60, "options": 4, "columns": 3,
        "radius": 10, "row_pitch": 44, "opt_gap": 55,
    },
}

ROLL_DIGITS = 6
ROLL_X0 = 300
ROLL_X_PITCH = 60
ROLL_Y0 = 230
ROLL_Y_PITCH = 28
ROLL_RADIUS = 10
HEADER_Y = 540
FIRST_ROW_Y = 580
MARGIN = 100
MARKER = 40


def make_layout(name, cfg):
    q = cfg["questions"]
    opts = cfg["options"]
    cols = cfg["columns"]
    letters = LETTERS[:opts]

    img = np.full((H, W), 255, dtype=np.uint8)

    corner_positions = [
        (40, 40),
        (W - 40 - MARKER, 40),
        (40, H - 40 - MARKER),
        (W - 40 - MARKER, H - 40 - MARKER),
    ]
    markers = []
    for (x, y) in corner_positions:
        cv2.rectangle(img, (x, y), (x + MARKER, y + MARKER), 0, -1)
        markers.append([x, y, MARKER])

    cv2.putText(img, "ANSWER SHEET", (W // 2 - 170, 110), FONT, 1.3, 0, 3, cv2.LINE_AA)
    cv2.putText(img, "Name: ______________________   Class: ________", (100, 160),
                FONT, 0.7, 0, 2, cv2.LINE_AA)
    cv2.putText(img, "ROLL NO", (100, 245), FONT, 0.7, 0, 2, cv2.LINE_AA)

    roll_centers = []
    for c in range(ROLL_DIGITS):
        cx = ROLL_X0 + c * ROLL_X_PITCH
        col_pts = []
        for d in range(10):
            cy = ROLL_Y0 + d * ROLL_Y_PITCH
            cv2.circle(img, (cx, cy), ROLL_RADIUS, 0, 2, cv2.LINE_AA)
            col_pts.append([cx, cy])
            if c == 0:
                cv2.putText(img, str(d), (ROLL_X0 - 40, cy + 6), FONT, 0.55, 0, 2, cv2.LINE_AA)
        roll_centers.append(col_pts)

    rows_per_col = -(-q // cols)
    colw = (W - 2 * MARGIN) // cols
    q_centers = {}

    for c in range(cols):
        x0 = MARGIN + c * colw
        for j, letter in enumerate(letters):
            cx = x0 + 70 + j * cfg["opt_gap"]
            cv2.putText(img, letter, (cx - 8, HEADER_Y), FONT, 0.7, 0, 2, cv2.LINE_AA)
        for r in range(rows_per_col):
            qn = c * rows_per_col + r + 1
            if qn > q:
                break
            y = FIRST_ROW_Y + r * cfg["row_pitch"]
            cv2.putText(img, str(qn), (x0, y + 7), FONT, 0.6, 0, 2, cv2.LINE_AA)
            pts = []
            for j in range(opts):
                cx = x0 + 70 + j * cfg["opt_gap"]
                cv2.circle(img, (cx, y), cfg["radius"], 0, 2, cv2.LINE_AA)
                pts.append([cx, y])
            q_centers[str(qn)] = pts

    meta = {
        "layout": name,
        "width": W,
        "height": H,
        "dpi": DPI,
        "questions": q,
        "options": letters,
        "columns": cols,
        "radius_q": cfg["radius"],
        "radius_roll": ROLL_RADIUS,
        "markers": markers,
        "question_centers": q_centers,
        "roll_centers": roll_centers,
    }
    return img, meta


def main():
    for name, cfg in LAYOUTS.items():
        folder = os.path.join(OUT_DIR, name)
        os.makedirs(folder, exist_ok=True)

        img, meta = make_layout(name, cfg)

        cv2.imwrite(os.path.join(folder, "blank_sheet.png"), img)
        Image.fromarray(img).convert("RGB").save(
            os.path.join(folder, "blank_sheet.pdf"), "PDF", resolution=DPI
        )
        with open(os.path.join(folder, "meta.json"), "w") as f:
            json.dump(meta, f)

        rng = random.Random(name)
        letters = LETTERS[:cfg["options"]]
        key = pd.DataFrame({
            "question": list(range(1, cfg["questions"] + 1)),
            "answer": [rng.choice(letters) for _ in range(cfg["questions"])],
        })
        key.to_csv(os.path.join(folder, "answer_key.csv"), index=False)

        print(name, "| questions:", cfg["questions"], "| options:", cfg["options"],
              "| columns:", cfg["columns"], "| saved to", folder)


if __name__ == "__main__":
    main()