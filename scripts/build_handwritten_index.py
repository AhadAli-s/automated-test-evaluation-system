import os
import re
import pandas as pd

SRC = "data/raw/handwritten_asap/information/prompt-3.txt"
IMG_DIR = "data/raw/handwritten_asap/prompt-3"
OUT = "data/processed/handwritten_prompt3.csv"

pattern = re.compile(
    r"^(SAS_\d+_\d+\.png)\s+(\d+)\s+(.*?)\s+(blue|black|green)\s+(ok|oob|er)\s*$"
)

rows = []
skipped = 0
with open(SRC, encoding="utf-8", errors="replace") as f:
    for line in f:
        line = line.rstrip("\n")
        if not line.strip() or line.startswith("#"):
            continue
        m = pattern.match(line)
        if not m:
            skipped += 1
            continue
        image, asap_id, text, pen, status = m.groups()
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

print("rows parsed:", len(df), "| lines skipped:", skipped)
print(df["status"].value_counts().to_dict())
print(df["pen"].value_counts().to_dict())
print("images found on disk:", int(df["image_exists"].sum()))
print("words per answer, mean:", round(df["text"].str.split().str.len().mean(), 1))
print(df[["image", "text"]].head(3).to_string())