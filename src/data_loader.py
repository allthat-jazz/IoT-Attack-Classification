import pandas as pd
from pathlib import Path

def load_all_data(data_dir):
    data_dir = Path(data_dir)
    dfs = []
    for csv_file in sorted(data_dir.glob("*.csv")):
        df = pd.read_csv(csv_file)
        dfs.append(df)
        print(f"{csv_file.name}: {len(df):,} rows")
    full = pd.concat(dfs, ignore_index=True)
    print(f"\nTotal: {len(full):,} rows, {full.shape[1]} columns")
    return full
