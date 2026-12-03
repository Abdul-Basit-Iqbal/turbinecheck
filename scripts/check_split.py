"""Day 1 check: load the data, validate it, split by decay pair, print the summary
and write the held-out pairs to outputs/test_pairs.csv."""

import argparse
import json
from pathlib import Path

from propsense.data import load_dataset, validate
from propsense.split import check_no_overlap, lattice_split

ap = argparse.ArgumentParser()
ap.add_argument("--data", default=None, help="path to data.txt (default: $PROPSENSE_DATA)")
ap.add_argument("--out", default="outputs")
args = ap.parse_args()

df = load_dataset(args.data)
print("dataset:", json.dumps(validate(df)))
split = lattice_split(df)
print("split:", json.dumps(check_no_overlap(df, split)))
out = Path(args.out); out.mkdir(exist_ok=True)
split.to_frame().to_csv(out / "test_pairs.csv", index=False)
print(f"held-out pairs written to {out / 'test_pairs.csv'}")
