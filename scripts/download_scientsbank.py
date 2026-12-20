import os
from datasets import load_dataset

os.makedirs("data/raw/scientsbank", exist_ok=True)
ds = load_dataset("nkazi/SciEntsBank")

for split_name, split in ds.items():
    df = split.to_pandas()
    names = split.features["label"].names
    df["label_name"] = df["label"].map(lambda i: names[i])
    path = f"data/raw/scientsbank/scientsbank_{split_name}.csv"
    df.to_csv(path, index=False)
    print("saved", path, df.shape)
    print(df["label_name"].value_counts().to_dict())