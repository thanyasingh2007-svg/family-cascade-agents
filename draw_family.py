"""
draw_family.py
Draws one family tree as a picture, coloured by the answer key.

Run:  python draw_family.py              (draws family F007)
      python draw_family.py F012         (draws any family by ID)

Output: data/trees/<family_id>.png

Legend:
  box = male, oval = female, thick red border = the patient
  orange = at risk, offer testing now
  yellow = at risk, but not now (child who should wait, or deceased)
  white  = not at risk
  grey + dashed = deceased      dashed arrow = adopted
"""

import json
import subprocess
import sys
from pathlib import Path

DATA_DIR = Path("data")
OUT_DIR = DATA_DIR / "trees"


def load(family_id):
    families = json.loads((DATA_DIR / "families.json").read_text(encoding="utf-8"))
    truths = json.loads((DATA_DIR / "ground_truth.json").read_text(encoding="utf-8"))
    fam = next((f for f in families if f["family_id"] == family_id), None)
    truth = next((t for t in truths if t["family_id"] == family_id), None)
    if fam is None:
        sys.exit(f"Family {family_id} not found. Try F001 to F{len(families):03d}.")
    return fam, truth


def build_dot(fam, truth):
    risk = {r["id"]: r for r in truth["relatives"]}
    lines = [
        "digraph family {",
        '  rankdir=TB; splines=ortho; nodesep=0.3;',
        f'  labelloc="t"; fontname="Helvetica"; fontsize=18;',
        f'  label="{fam["family_id"]}: {fam["gene"]} ({truth["inheritance"].replace("_", " ")})";',
        '  node [fontname="Helvetica", fontsize=10, style=filled];',
    ]
    for p in fam["people"]:
        shape = "box" if p["sex"] == "M" else "ellipse"
        r = risk.get(p["id"])
        label = f'{p["name"]}\\n{p["relationship"].replace("_", " ")}, {p["age"]}'
        if p["relationship"] == "proband":
            fill, extra = "#ffd6d6", 'penwidth=3, color="#c00000"'
            label += "\\nPATIENT (tested positive)"
        else:
            if r["at_risk"]:
                label += f'\\n{int(r["probability"] * 100)}% {r["risk_type"].replace("_", " ")}'
            fill = ("#ffb347" if r["recommend_test_now"]
                    else "#fff3a0" if r["at_risk"] else "#ffffff")
            extra = ""
        if not p["alive"]:
            fill, extra = "#d9d9d9", 'style="filled,dashed"'
            label += "\\n(deceased)"
        lines.append(f'  "{p["id"]}" [label="{label}", shape={shape}, fillcolor="{fill}" {", " + extra if extra else ""}];')

    for p in fam["people"]:
        for parent_key in ("mother_id", "father_id"):
            if p[parent_key]:
                style = ' [style=dashed, label="adopted", fontsize=8]' if p["adopted"] else ""
                lines.append(f'  "{p[parent_key]}" -> "{p["id"]}"{style};')
    lines.append("}")
    return "\n".join(lines)


def main():
    family_id = sys.argv[1] if len(sys.argv) > 1 else "F007"
    fam, truth = load(family_id)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / f"{family_id}.png"
    subprocess.run(["dot", "-Tpng", "-o", str(out)], input=build_dot(fam, truth),
                   text=True, check=True)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()

