import os
import re
import pandas as pd

SRC = "data/raw/handwritten_asap/information/prompt-3.txt"
IMG_DIR = "data/raw/handwritten_asap/prompt-3"
OUT = "data/processed/handwritten_prompt3.csv"

pattern = re.compile(
    r"^(SAS_\d+_\d+\.png)\s+(\d+)\s+(.*?)\s+(blue|black|green)\s+(ok|oob|er|err)\s*$"
)

rows = []
skipped_lines = []
with open(SRC, encoding="utf-8", errors="replace") as f:
    for line in f:
        line = line.rstrip("\n")
        if not line.strip() or line.startswith("#"):
            continue
        m = pattern.match(line)
        if not m:
            skipped_lines.append(line)
            continue
        image, asap_id, text, pen, status = m.groups()
        if status == "err":
            status = "er"
        rows.append({
            "image": image,
            "asap_id": int(asap_id),
            "text": text.strip(),
            "pen": pen,
            "status": status,
            "path": os.path.join(IMG_DIR, image),
        })

df = pd.DataFrame(rows)
df["image_exists"] = df["path"].apply(os.path.exists)

os.makedirs("data/processed", exist_ok=True)
df.to_csv(OUT, index=False)

print("rows parsed:", len(df), "| lines skipped:", len(skipped_lines))
print(df["status"].value_counts().to_dict())
print(df["pen"].value_counts().to_dict())
print("images found on disk:", int(df["image_exists"].sum()))
print("words per answer, mean:", round(df["text"].str.split().str.len().mean(), 1))

if skipped_lines:
    print("\nSKIPPED LINES:")
    for s in skipped_lines:
        print(repr(s[:300]))

on_disk = set(os.listdir(IMG_DIR))
in_index = set(df["image"])
missing = sorted(x for x in on_disk if x.endswith(".png") and x not in in_index)
print("\nimages on disk but not in index:", missing)