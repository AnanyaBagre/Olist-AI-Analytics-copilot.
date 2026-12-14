"""Load all Olist CSVs from data/ into MySQL tables."""
import glob, os
import pandas as pd
from db import get_engine

engine = get_engine()
for f in glob.glob("data/*.csv"):
    name = (os.path.basename(f)
            .replace("olist_", "")
            .replace("_dataset.csv", "")
            .replace(".csv", ""))
    pd.read_csv(f).to_sql(name, engine, if_exists="replace", index=False)
    print("loaded", name)
