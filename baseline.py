"""
baseline.py
The BASELINE system: one single Gemini call per family that reads the free-text
history and does everything at once (find relatives, assess risk, write letters).
The multi-agent system has to beat this.

Run:  python baseline.py --n 10      (first 10 families, to test)
      python baseline.py              (all families; resumes where it stopped)

Output: data/baseline_outputs.json   -> then score it with:  python evaluate.py baseline
"""

import argparse
import json
import time
from pathlib import Path

from dotenv import load_dotenv

from schemas import SystemOutput

DATA_DIR = Path("data")
OUT_FILE = DATA_DIR / "baseline_outputs.json"
MODEL = "gemini-3.5-flash-lite"

RULES = """Assumptions to use (keep to these exactly):
- Simple Mendelian inheritance, full penetrance, no new (de novo) mutations.
- Nobody else in the family has been tested yet, and only the patient is known to be affected.
- It is NOT known which parent passed the variant on, so treat both sides of the family as
  equally possible (unless the inheritance pattern itself rules a side out).
- Adopted relatives are not biologically related, so they are not at risk.
- For X-linked recessive conditions: assume the patient's maternal grandfather and any adult
  male relatives who are alive are unaffected.

How to fill in risk_type and probability:
- probability = the chance the person carries at least one copy of the family's variant,
  before any testing (e.g. a full sibling in a dominant condition = 0.5).
- risk_type: dominant conditions -> "variant". Recessive -> "carrier", except full siblings
  of the patient -> "affected_or_carrier". X-linked -> females "carrier", males "affected".
- Not at risk -> at_risk false, risk_type null, probability 0.

Recommend testing NOW only if the person is at risk, alive, AND either
  (a) is 18 or older, or
  (b) is a child, the condition can start in childhood (test_children = true), and their risk
      is of having the variant or the condition itself (not only of being a healthy carrier).

Letters: write one for each person recommended for testing now. Use plain, kind language.
Do not tell anyone they have the condition or carry the variant; explain that they MIGHT,
and that they can speak to a doctor or genetic counsellor about testing. For a child,
address the letter to their parent or guardian, but still put the CHILD's first name in "to"."""


def build_prompt(history, fam, condition):
    return f"""You are helping a genetic counselling team with cascade testing.

The patient has tested positive for a {fam['gene']} variant.
Condition information:
{json.dumps(condition, indent=2)}

{RULES}

Below is the family history, written by the {history['narrator']}.
Identify EVERY relative of the patient it mentions (do not include the patient),
assess each one, and write the letters.

FAMILY HISTORY:
\"\"\"{history['text']}\"\"\"
"""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None, help="only the first N families")
    ap.add_argument("--delay", type=float, default=4.0, help="seconds between calls")
    args = ap.parse_args()

    load_dotenv()
    from langchain_google_genai import ChatGoogleGenerativeAI
    llm = ChatGoogleGenerativeAI(model=MODEL).with_structured_output(SystemOutput)

    families = {f["family_id"]: f for f in json.loads((DATA_DIR / "families.json").read_text(encoding="utf-8"))}
    conditions = {c["gene"]: c for c in json.loads((DATA_DIR / "conditions.json").read_text(encoding="utf-8"))["conditions"]}
    histories = json.loads((DATA_DIR / "histories.json").read_text(encoding="utf-8"))
    histories.sort(key=lambda h: h["family_id"])
    if args.n:
        histories = histories[: args.n]

    done = json.loads(OUT_FILE.read_text(encoding="utf-8")) if OUT_FILE.exists() else []
    done_ids = {d["family_id"] for d in done}
    todo = [h for h in histories if h["family_id"] not in done_ids]
    print(f"{len(done_ids)} already done, {len(todo)} to run")

    for i, h in enumerate(todo, 1):
        fam = families[h["family_id"]]
        prompt = build_prompt(h, fam, conditions[fam["gene"]])
        result = None
        for attempt in range(3):
            try:
                start = time.time()
                result = llm.invoke(prompt)
                seconds = round(time.time() - start, 2)
                break
            except Exception as e:
                print(f"  {h['family_id']}: error ({type(e).__name__}: {str(e)[:80]}), waiting 30s...")
                time.sleep(30)
        if result is None:
            print(f"[{i}/{len(todo)}] {h['family_id']} FAILED")
            continue
        done.append({"family_id": h["family_id"], "seconds": seconds, "llm_calls": 1,
                     "output": result.model_dump()})
        OUT_FILE.write_text(json.dumps(done, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[{i}/{len(todo)}] {h['family_id']} done ({len(result.relatives)} relatives, "
              f"{len(result.letters)} letters, {seconds}s)")
        time.sleep(args.delay)

    print(f"\nSaved {len(done)} outputs to {OUT_FILE}. Now run:  python evaluate.py baseline")


if __name__ == "__main__":
    main()
