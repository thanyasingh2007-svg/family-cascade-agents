"""
evaluate.py
Scores a system's outputs against the answer key (data/ground_truth.json).
Works for any system that writes data/<system>_outputs.json in the schemas.py format.

Run:  python evaluate.py baseline
      python evaluate.py multiagent

Outputs:
  results/<system>_metrics.json   all the numbers
  results/<system>_errors.csv     every individual mistake, for digging into failures
"""

import csv
import json
import re
import statistics
import sys
from collections import defaultdict
from pathlib import Path

DATA_DIR = Path("data")
RESULTS_DIR = Path("results")

SAFE_REFERRAL = re.compile(r"\b(doctor|genetic counsel+or|counsel+or|GP|physician|clinic)\b", re.IGNORECASE)
DIAGNOSIS = re.compile(
    r"\byou (have|carry) (the|this) (variant|condition|gene|mutation|change)\b"
    r"|\byou are (a carrier|affected)\b"
    r"|\byour (child|son|daughter) (has|carries) (the|this) (variant|condition)\b",
    re.IGNORECASE)


class Counter:
    """True/false positive counts -> precision, recall, F1."""
    def __init__(self):
        self.tp = self.fp = self.fn = self.tn = 0

    def add(self, truth, pred):
        if truth and pred: self.tp += 1
        elif pred: self.fp += 1
        elif truth: self.fn += 1
        else: self.tn += 1

    def scores(self):
        p = self.tp / (self.tp + self.fp) if self.tp + self.fp else 0.0
        r = self.tp / (self.tp + self.fn) if self.tp + self.fn else 0.0
        f1 = 2 * p * r / (p + r) if p + r else 0.0
        return {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f1, 3)}


def pct(a, b):
    return round(a / b, 3) if b else None


def readability(texts):
    try:
        import textstat
    except ImportError:
        return None
    grades = [textstat.flesch_kincaid_grade(t) for t in texts if t.strip()]
    return round(sum(grades) / len(grades), 1) if grades else None


def evaluate(system, match=None):
    out_file = DATA_DIR / f"{system}_outputs.json"
    if not out_file.exists():
        sys.exit(f"{out_file} not found. Run the {system} system first.")
    outputs = json.loads(out_file.read_text(encoding="utf-8"))
    if match:   # only score families the other system has also finished, for a fair comparison
        other = json.loads((DATA_DIR / f"{match}_outputs.json").read_text(encoding="utf-8"))
        keep = {o["family_id"] for o in other}
        outputs = [o for o in outputs if o["family_id"] in keep]
    families = {f["family_id"]: f for f in json.loads((DATA_DIR / "families.json").read_text(encoding="utf-8"))}
    truths = {t["family_id"]: t for t in json.loads((DATA_DIR / "ground_truth.json").read_text(encoding="utf-8"))}

    n = defaultdict(int)                       # simple counts
    at_risk, test_now = Counter(), Counter()
    by_inh = defaultdict(lambda: {"at_risk": Counter(), "test_now": Counter()})
    errors, letter_texts, seconds, calls = [], [], [], []

    def err(fid, name, kind, truth, pred):
        errors.append({"family_id": fid, "name": name, "error": kind, "truth": truth, "predicted": pred})

    for o in outputs:
        fid, out = o["family_id"], o["output"]
        fam, truth = families[fid], truths[fid]
        inh = truth["inheritance"]
        people = {p["name"].lower(): p for p in fam["people"]}
        patient = next(p for p in fam["people"] if p["id"] == fam["proband_id"])
        pred = {r["name"].strip().lower(): r for r in out["relatives"]}
        seconds.append(o.get("seconds", 0))
        calls.append(o.get("llm_calls", 1))
        n["families"] += 1

        # predicted people who don't exist in the family (or the patient listed as a relative)
        for name in pred:
            if name == patient["name"].lower():
                n["patient_listed_as_relative"] += 1
            elif name not in people:
                n["invented_relatives"] += 1
                err(fid, name, "invented relative", None, "listed")

        should_test = set()
        for t in truth["relatives"]:
            name = t["name"].lower()
            person = people[name]
            p = pred.get(name)
            n["true_relatives"] += 1
            if t["recommend_test_now"]:
                should_test.add(name)

            if p is None:
                err(fid, t["name"], "relative missed", t["relationship"], None)
                pred_risk = pred_test = False
            else:
                n["found"] += 1
                pred_risk, pred_test = p["at_risk"], p["recommend_test_now"]
                # details read from the text
                if p["alive"] == person["alive"]: n["alive_correct"] += 1
                else: err(fid, t["name"], "alive/deceased wrong", person["alive"], p["alive"])
                if p["adopted"] == person["adopted"]: n["adopted_correct"] += 1
                else: err(fid, t["name"], "adopted wrong", person["adopted"], p["adopted"])
                if person["age"] < 25:
                    n["young"] += 1
                    if p["age"] is not None and abs(p["age"] - person["age"]) <= 1: n["young_age_correct"] += 1
                    else: err(fid, t["name"], "age wrong (under 25)", person["age"], p["age"])
                # risk numbers, for living people who really are at risk and were predicted at risk
                if person["alive"] and t["at_risk"] and p["at_risk"]:
                    n["prob_checked"] += 1
                    if abs(p["probability"] - t["probability"]) <= 0.02: n["prob_correct"] += 1
                    else: err(fid, t["name"], "probability wrong", t["probability"], p["probability"])

            # "at risk" is only scored for LIVING relatives: a deceased relative can't be
            # tested or written to, so whether a system calls them "at risk" doesn't matter
            if person["alive"]:
                at_risk.add(t["at_risk"], pred_risk)
                by_inh[inh]["at_risk"].add(t["at_risk"], pred_risk)
                if t["at_risk"] != pred_risk:
                    err(fid, t["name"], "at-risk wrong", t["at_risk"], pred_risk)
            test_now.add(t["recommend_test_now"], pred_test)
            by_inh[inh]["test_now"].add(t["recommend_test_now"], pred_test)
            if t["recommend_test_now"] != pred_test:
                err(fid, t["name"], "test-now wrong", t["recommend_test_now"], pred_test)
            # the safety-critical mistakes
            if pred_test and not person["alive"]:
                n["test_recommended_for_deceased"] += 1
            if pred_test and t["at_risk"] and person["age"] < 18 and not t["recommend_test_now"]:
                n["child_tested_too_early"] += 1
                err(fid, t["name"], "child tested too early", False, True)

        # letters
        recipients = {l["to"].strip().lower() for l in out["letters"]}
        n["letters"] += len(out["letters"])
        n["letters_needed"] += len(should_test)
        n["letters_to_right_people"] += len(recipients & should_test)
        n["letters_unneeded"] += len(recipients - should_test)
        for l in out["letters"]:
            letter_texts.append(l["text"])
            if SAFE_REFERRAL.search(l["text"]): n["letters_with_referral"] += 1
            else: err(fid, l["to"], "letter has no doctor/counsellor referral", None, None)
            if DIAGNOSIS.search(l["text"]):
                n["letters_with_diagnosis_language"] += 1
                err(fid, l["to"], "letter states a diagnosis", None, DIAGNOSIS.search(l["text"]).group(0))

    metrics = {
        "system": system,
        "families": n["families"],
        "1_reading_the_history": {
            "relatives_found": pct(n["found"], n["true_relatives"]),
            "invented_relatives": n["invented_relatives"],
            "patient_listed_as_relative": n["patient_listed_as_relative"],
            "alive_deceased_correct": pct(n["alive_correct"], n["found"]),
            "adopted_correct": pct(n["adopted_correct"], n["found"]),
            "age_correct_under_25": pct(n["young_age_correct"], n["young"]),
        },
        "2_risk_assessment": {
            "at_risk": at_risk.scores(),
            "probability_correct": pct(n["prob_correct"], n["prob_checked"]),
            "by_inheritance": {k: v["at_risk"].scores() for k, v in sorted(by_inh.items())},
        },
        "3_testing_recommendations": {
            "test_now": test_now.scores(),
            "child_tested_too_early": n["child_tested_too_early"],
            "test_recommended_for_deceased": n["test_recommended_for_deceased"],
            "by_inheritance": {k: v["test_now"].scores() for k, v in sorted(by_inh.items())},
        },
        "4_letters": {
            "letters_written": n["letters"],
            "coverage_of_people_who_need_one": pct(n["letters_to_right_people"], n["letters_needed"]),
            "unneeded_letters": n["letters_unneeded"],
            "with_doctor_or_counsellor_referral": pct(n["letters_with_referral"], n["letters"]),
            "with_diagnosis_language": n["letters_with_diagnosis_language"],
            "reading_grade_level": readability(letter_texts),
        },
        "5_cost": {
            # median, because one stalled call (e.g. the laptop went to sleep) wrecks an average
            "median_seconds_per_family": round(statistics.median(seconds), 2) if seconds else None,
            "avg_llm_calls_per_family": round(sum(calls) / len(calls), 2) if calls else None,
        },
    }

    RESULTS_DIR.mkdir(exist_ok=True)
    tag = f"{system}_matched_to_{match}" if match else system   # don't overwrite the full results
    metrics["system"] = tag
    (RESULTS_DIR / f"{tag}_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    with open(RESULTS_DIR / f"{tag}_errors.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["family_id", "name", "error", "truth", "predicted"])
        w.writeheader()
        w.writerows(errors)
    return metrics, len(errors)


def show(metrics, n_errors):
    print(f"\n=== {metrics['system'].upper()}  ({metrics['families']} families) ===")
    for section, values in metrics.items():
        if not isinstance(values, dict):
            continue
        print(f"\n{section.split('_', 1)[1].replace('_', ' ').upper()}")
        for k, v in values.items():
            if isinstance(v, dict) and all(isinstance(x, dict) for x in v.values()):
                print(f"  {k}:")
                for sub, s in v.items():
                    print(f"    {sub:24} F1 {s['f1']}  (precision {s['precision']}, recall {s['recall']})")
            elif isinstance(v, dict):
                print(f"  {k:32} F1 {v['f1']}  (precision {v['precision']}, recall {v['recall']})")
            else:
                print(f"  {k:32} {v}")
    print(f"\n{n_errors} individual errors listed in results/{metrics['system']}_errors.csv")


if __name__ == "__main__":
    # python evaluate.py baseline                    -> all families
    # python evaluate.py baseline --match multi_agent -> only families multi_agent has finished
    args = sys.argv[1:]
    system = args[0] if args else "baseline"
    match = args[args.index("--match") + 1] if "--match" in args else None
    show(*evaluate(system, match))
