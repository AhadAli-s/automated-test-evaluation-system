import os
from datasets import load_dataset

os.makedirs("data/raw/mohler", exist_ok=True)
ds = load_dataset("yuh-anna/MohlerASAG")

for split_name, split in ds.items():
    path = f"data/raw/mohler/mohler_{split_name}.csv"
    split.to_pandas().to_csv(path, index=False)
    print("saved", path, split.shape)