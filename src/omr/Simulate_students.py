import os
import json
import random
import cv2
import pandas as pd

OUT_DIR = "data/processed/omr_samples"
STUDENTS_PER_LAYOUT = 12
SEED = 42
BLANK_RATE = 0.03


def fill_bubble(img, cx, cy, r, rng):
    dx = rng.randint(-2, 2)
    dy = rng.randint(-2, 2)
    rr = int(r * rng.uniform(0.75, 1.0))
    gray = rng.randint(15, 70)
    cv2.circle(img, (cx + dx, cy + dy), rr, gray, -1, cv2.LINE_AA)


def simulate_layout(folder, rng):
    with open(os.path.join(folder, "meta.json")) as f:
        meta = json.load(f)
    key_df = pd.read_csv(os.path.join(folder, "answer_key.csv"))
    key = dict(zip(key_df["question"], key_df["answer"]))
    letters = meta["options"]
    blank = cv2.imread(os.path.join(folder, "blank_sheet.png"), cv2.IMREAD_GRAYSCALE)

    out_clean = os.path.join(folder, "clean")
    os.makedirs(out_clean, exist_ok=True)

    truth_rows = []
    for s in range(1, STUDENTS_PER_LAYOUT + 1):
        img = blank.copy()
        ability = rng.uniform(0.4, 0.95)
        roll = "".join(str(rng.randint(0, 9)) for _ in range(len(meta["roll_centers"])))

        for col, digit in enumerate(roll):
            cx, cy = meta["roll_centers"][col][int(digit)]
            fill_bubble(img, cx, cy, meta["radius_roll"], rng)

        answers = {}
        for qn in range(1, meta["questions"] + 1):
            roll_dice = rng.random()
            if roll_dice < BLANK_RATE:
                chosen = ""
            elif roll_dice < ability:
                chosen = key[qn]
            else:
                chosen = rng.choice([x for x in letters if x != key[qn]])
            answers[qn] = chosen
            if chosen:
                j = letters.index(chosen)
                cx, cy = meta["question_centers"][str(qn)][j]
                fill_bubble(img, cx, cy, meta["radius_q"], rng)

        filename = f"student_{s:02d}.png"
        cv2.imwrite(os.path.join(out_clean, filename), img)

        row = {"file": filename, "roll_number": roll}
        correct = 0
        for qn in range(1, meta["questions"] + 1):
            row[f"Q{qn}"] = answers[qn]
            if answers[qn] == key[qn]:
                correct += 1
        row["true_score"] = correct
        truth_rows.append(row)

    pd.DataFrame(truth_rows).to_csv(os.path.join(folder, "truths.csv"), index=False)
    print(os.path.basename(folder), "| students:", STUDENTS_PER_LAYOUT, "| saved to", out_clean)


def main():
    rng = random.Random(SEED)
    for name in sorted(os.listdir(OUT_DIR)):
        folder = os.path.join(OUT_DIR, name)
        if os.path.isdir(folder) and os.path.exists(os.path.join(folder, "meta.json")):
            simulate_layout(folder, rng)


if __name__ == "__main__":
    main()