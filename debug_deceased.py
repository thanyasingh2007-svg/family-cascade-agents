"""
debug_deceased.py
Shows every case where a system recommended testing for someone who has died,
with the sentences from the history that mention them. Also checks whether the
multi-agent death check / safety override ran at all.

Run:  python debug_deceased.py multi_agent
"""

import json
import re
import sys
from collections import Counter
from pathlib import Path

DATA = Path("data")
system = sys.argv[1] if len(sys.argv) > 1 else "multi_agent"

outputs = json.loads((DATA / f"{system}_outputs.json").read_text(encoding="utf-8"))
families = {f["family_id"]: f for f in json.loads((DATA / "families.json").read_text(encoding="utf-8"))}
histories = {h["family_id"]: h for h in json.loads((DATA / "histories.json").read_text(encoding="utf-8"))}

# 1. did the v2 checks run?
overrides = sum(1 for o in outputs for line in o.get("log", []) if "safety override" in line)
attempts = Counter(o.get("tree_attempts") for o in outputs)
print(f"Families: {len(outputs)}")
print(f"Pedigree attempts per family: {dict(sorted(attempts.items(), key=lambda x: str(x[0])))}")
print(f"Safety overrides applied: {overrides}")
left = [o["family_id"] for o in outputs if o.get("tree_problems_left")]
print(f"Families still with tree problems after retries: {len(left)}\n")

# 2. every 'test a deceased person' mistake
n = 0
for o in outputs:
    fam = families[o["family_id"]]
    dead = {p["name"].lower() for p in fam["people"] if not p["alive"]}
    for r in o["output"]["relatives"]:
        if r["recommend_test_now"] and r["name"].lower() in dead:
            n += 1
            text = histories[o["family_id"]]["text"]
            sentences = [s for s in re.split(r"(?<=[.!?])\s+", text)
                         if re.search(rf"\b{re.escape(r['name'])}\b", s, re.IGNORECASE)]
            print(f"--- {o['family_id']}  {r['name']} ({r['relationship']})  predicted alive={r['alive']}")
            print(f"    tree attempts: {o.get('tree_attempts')}, problems left: {o.get('tree_problems_left')}")
            for s in sentences:
                print(f"    > {s.strip()}")
print(f"\nTotal: {n} tests recommended for deceased relatives")
