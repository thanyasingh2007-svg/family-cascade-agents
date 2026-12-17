"""
drop_outputs.py
Removes specific families from the saved system outputs, so that running
baseline.py / multi_agent.py again redoes ONLY those families.
Use it after rewriting some histories.

Run:  python drop_outputs.py F003 F022 F086
"""

import json
import sys
from pathlib import Path

ids = set(sys.argv[1:])
if not ids:
    sys.exit("Give the family IDs to remove, e.g.  python drop_outputs.py F003 F022")

for system in ("baseline", "multi_agent"):
    path = Path("data") / f"{system}_outputs.json"
    if not path.exists():
        continue
    saved = json.loads(path.read_text(encoding="utf-8"))
    kept = [o for o in saved if o["family_id"] not in ids]
    path.write_text(json.dumps(kept, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"{system}: removed {len(saved) - len(kept)} families, {len(kept)} left")
