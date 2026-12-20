import os
import glob
import pandas as pd

for folder in ["mohler", "scientsbank"]:
    for f in sorted(glob.glob(f"data/raw/{folder}/*.csv")):
        df = pd.read_csv(f)
        print(f, df.shape)
        print(df.columns.tolist())
        print(df.head(2), "\n")

for folder in ["handwritten_asap", "iam"]:
    path = f"data/raw/{folder}"
    if os.path.exists(path):
        print(folder, "contents:", os.listdir(path)[:15])
    else:
        print(folder, "folder not found")