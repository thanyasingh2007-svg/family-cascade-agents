"""
analyze_errors.py
Explains WHERE a system goes wrong, using results/<system>_errors.csv from evaluate.py.

Run:  python analyze_errors.py baseline
"""

import json
import sys
from collections import Counter
from pathlib import Path

import pandas as pd

system = sys.argv[1] if len(sys.argv) > 1 else "baseline"
errors = pd.read_csv(Path("results") / f"{system}_errors.csv")
truths = json.loads(Path("data/ground_truth.json").read_text(encoding="utf-8"))
truth = {(t["family_id"], r["name"]): {**r, "inheritance": t["inheritance"]}
         for t in truths for r in t["relatives"]}


def info(row, key):
    return truth.get((row.family_id, row["name"]), {}).get(key)


errors["relationship"] = errors.apply(lambda r: info(r, "relationship"), axis=1)
errors["inheritance"] = errors.apply(lambda r: info(r, "inheritance"), axis=1)
errors["status"] = errors.apply(lambda r: info(r, "test_note"), axis=1)

pd.set_option("display.max_rows", 200)
pd.set_option("display.width", 120)

print(f"\n=== {system.upper()}: {len(errors)} errors ===\n")
print("Error types:")
print(errors["error"].value_counts().to_string(), "\n")

missed = errors[(errors["error"] == "at-risk wrong") & (errors["truth"].astype(str) == "True")]
print(f"At-risk relatives the system said were NOT at risk: {len(missed)}")
print("  by relationship and status:")
print(missed.groupby(["inheritance", "relationship", "status"]).size().to_string(), "\n")

probs = errors[errors["error"] == "probability wrong"]
print(f"Wrong probabilities: {len(probs)}  (inheritance, relationship, correct -> predicted)")
combos = Counter(zip(probs["inheritance"], probs["relationship"], probs["truth"], probs["predicted"]))
for (inh, rel, t, p), c in combos.most_common(15):
    print(f"  {c:3}x  {inh:20} {rel:13} {t} -> {p}")
