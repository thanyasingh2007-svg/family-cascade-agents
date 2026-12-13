"""
generate_families.py
Creates synthetic family trees + the correct answer (ground truth) for each.

Run:  python generate_families.py            (300 families, seed 42)
      python generate_families.py --n 50 --seed 7

Outputs:
  data/families.json      the family trees (what the AI system will see)
  data/ground_truth.json  who is at risk in each family (the answer key, for evals)

Simplifying assumptions (state these in your README):
  - Simple Mendelian inheritance, full penetrance, no new (de novo) mutations
  - Nobody else in the family has been tested yet
  - For X-linked: the maternal grandfather and adult males are assumed unaffected
"""

import argparse
import json
import random
from pathlib import Path

CURRENT_YEAR = 2026
DATA_DIR = Path("data")

FEMALE_NAMES = ["Priya", "Lakshmi", "Ananya", "Divya", "Meena", "Kavya", "Sneha", "Revathi",
                "Pooja", "Nithya", "Asha", "Deepa", "Harini", "Janani", "Kamala", "Sangeetha",
                "Shruti", "Uma", "Vidya", "Yamini", "Radha", "Geetha", "Bhavana", "Ishita"]
MALE_NAMES = ["Arjun", "Karthik", "Rahul", "Suresh", "Vikram", "Arun", "Ganesh", "Hari",
              "Manoj", "Naveen", "Prakash", "Rajesh", "Sanjay", "Vijay", "Aditya", "Bala",
              "Dinesh", "Gopal", "Krishna", "Mohan", "Ravi", "Siddharth", "Varun", "Yash"]


# ---------------------------------------------------------------- building trees

class FamilyBuilder:
    def __init__(self, family_id, rng):
        self.family_id = family_id
        self.rng = rng
        self.people = []
        self.used_names = set()

    def name(self, sex):
        pool = FEMALE_NAMES if sex == "F" else MALE_NAMES
        choices = [n for n in pool if n not in self.used_names] or pool
        n = self.rng.choice(choices)
        self.used_names.add(n)
        return n

    def add(self, relationship, sex, age, mother=None, father=None, side=None, adopted=False):
        age = max(0, age)
        # older people are more likely to have died
        death_chance = 0.6 if age > 80 else 0.2 if age > 65 else 0.03 if age > 18 else 0.0
        person = {
            "id": f"F{self.family_id:03d}_P{len(self.people) + 1:02d}",
            "name": self.name(sex),
            "sex": sex,
            "age": age,
            # nobody over 95 is alive (the random draw still happens, so the data stays reproducible)
            "alive": self.rng.random() > death_chance and age <= 95,
            "relationship": relationship,      # relationship TO the patient (proband)
            "side": side,                      # "maternal", "paternal" or None
            "mother_id": mother["id"] if mother else None,
            "father_id": father["id"] if father else None,
            "adopted": adopted,
        }
        self.people.append(person)
        return person

    def rand_sex(self):
        return self.rng.choice(["F", "M"])


def proband_age_for(condition, rng):
    if condition["inheritance"] == "autosomal_dominant":
        return rng.randint(25, 60) if condition["onset"] == "adult" else rng.randint(8, 50)
    return rng.randint(2, 12)  # recessive / X-linked: usually diagnosed in a child


def generate_family(family_id, condition, rng):
    b = FamilyBuilder(family_id, rng)
    p_age = proband_age_for(condition, rng)
    p_sex = "M" if condition["inheritance"] == "x_linked_recessive" else b.rand_sex()

    # generation 1 and 2: grandparents, parents
    mom_age = p_age + rng.randint(22, 36)
    dad_age = mom_age + rng.randint(0, 6)
    mgm = b.add("grandmother", "F", mom_age + rng.randint(22, 34), side="maternal")
    mgf = b.add("grandfather", "M", mgm["age"] + rng.randint(0, 6), side="maternal")
    pgm = b.add("grandmother", "F", dad_age + rng.randint(22, 34), side="paternal")
    pgf = b.add("grandfather", "M", pgm["age"] + rng.randint(0, 6), side="paternal")
    mom = b.add("mother", "F", mom_age, mother=mgm, father=mgf, side="maternal")
    dad = b.add("father", "M", dad_age, mother=pgm, father=pgf, side="paternal")
    if p_age < 18:  # a child patient's parents are alive
        mom["alive"] = dad["alive"] = True

    # aunts/uncles and their children (cousins)
    for parent, gm, gf, side in [(mom, mgm, mgf, "maternal"), (dad, pgm, pgf, "paternal")]:
        for _ in range(rng.randint(0, 3)):
            sex = b.rand_sex()
            sib = b.add("aunt" if sex == "F" else "uncle", sex, parent["age"] + rng.randint(-8, 8),
                        mother=gm, father=gf, side=side)
            for _ in range(rng.randint(0, 2)):
                csex = b.rand_sex()
                b.add("cousin", csex, p_age + rng.randint(-8, 8),
                      mother=sib if sib["sex"] == "F" else None,
                      father=sib if sib["sex"] == "M" else None, side=side)

    # the patient
    proband = b.add("proband", p_sex, p_age, mother=mom, father=dad)
    proband["alive"] = True

    # siblings: full, sometimes half, sometimes adopted
    for _ in range(rng.randint(0, 3)):
        sex = b.rand_sex()
        b.add("sister" if sex == "F" else "brother", sex, p_age + rng.randint(-7, 7), mother=mom, father=dad)
    if rng.random() < 0.15:
        sex = b.rand_sex()
        via_mom = rng.random() < 0.5
        b.add("half_sister" if sex == "F" else "half_brother", sex, p_age + rng.randint(-10, 10),
              mother=mom if via_mom else None, father=None if via_mom else dad,
              side="maternal" if via_mom else "paternal")
    if rng.random() < 0.08:
        sex = b.rand_sex()
        b.add("sister" if sex == "F" else "brother", sex, p_age + rng.randint(-7, 7),
              mother=mom, father=dad, adopted=True)

    # the patient's own children
    if p_age >= 25:
        for _ in range(rng.randint(0, 3)):
            sex = b.rand_sex()
            b.add("daughter" if sex == "F" else "son", sex, p_age - rng.randint(22, 35),
                  mother=proband if p_sex == "F" else None,
                  father=proband if p_sex == "M" else None)

    return {
        "family_id": f"F{family_id:03d}",
        "gene": condition["gene"],
        "condition": condition["condition"],
        "proband_id": proband["id"],
        "people": b.people,
    }


# ---------------------------------------------------------------- the answer key

GENERIC = {"brother": "sibling", "sister": "sibling", "half_brother": "half_sibling",
           "half_sister": "half_sibling", "son": "child", "daughter": "child",
           "aunt": "aunt_uncle", "uncle": "aunt_uncle"}

AD_RISK = {"mother": 0.5, "father": 0.5, "sibling": 0.5, "half_sibling": 0.25, "child": 0.5,
           "grandmother": 0.25, "grandfather": 0.25, "aunt_uncle": 0.25, "cousin": 0.125}

AR_RISK = {  # proband is affected (two copies)
    "mother": (1.0, "carrier"), "father": (1.0, "carrier"), "child": (1.0, "carrier"),
    "sibling": (0.75, "affected_or_carrier"), "half_sibling": (0.5, "carrier"),
    "grandmother": (0.5, "carrier"), "grandfather": (0.5, "carrier"),
    "aunt_uncle": (0.5, "carrier"), "cousin": (0.25, "carrier"),
}


def xlr_risk(person, by_id):
    """X-linked recessive, affected boy. Only the mother's side can carry it."""
    rel = GENERIC.get(person["relationship"], person["relationship"])
    female = person["sex"] == "F"
    if rel == "half_sibling" and person["side"] == "paternal":
        return 0.0, None                              # dads don't pass X to sons
    if person["side"] == "paternal" or rel == "father":
        return 0.0, None
    table = {"mother": 1.0, "grandmother": 1.0, "grandfather": 0.0,
             "sibling": 0.5, "half_sibling": 0.5, "aunt_uncle": 0.5}
    if rel in table:
        prob = table[rel]
    elif rel == "cousin":
        parent = by_id.get(person["mother_id"])       # only through a maternal aunt
        prob = 0.25 if parent and parent["relationship"] == "aunt" else 0.0
    else:
        prob = 0.0
    if prob == 0.0:
        return 0.0, None
    if female:
        return prob, "carrier"
    # males with the variant would be affected; an adult male alive and well is assumed unaffected
    return (prob, "affected") if person["age"] < 18 else (0.0, None)


def ground_truth(family, condition):
    by_id = {p["id"]: p for p in family["people"]}
    results = []
    for p in family["people"]:
        if p["relationship"] == "proband":
            continue
        rel = GENERIC.get(p["relationship"], p["relationship"])
        inh = condition["inheritance"]

        if p["adopted"]:
            prob, risk_type, reason = 0.0, None, "not biologically related (adopted)"
        elif inh == "autosomal_dominant":
            prob, risk_type = AD_RISK.get(rel, 0.0), "variant"
            reason = f"{rel} of patient; dominant inheritance"
        elif inh == "autosomal_recessive":
            prob, risk_type = AR_RISK.get(rel, (0.0, None))
            reason = f"{rel} of patient; recessive inheritance"
        else:
            prob, risk_type = xlr_risk(p, by_id)
            reason = f"{rel} ({p['side'] or 'n/a'} side) of patient; X-linked inheritance"

        at_risk = prob > 0
        if not at_risk:
            risk_type = None
        # who should be offered testing NOW
        if not at_risk:
            test_now, test_note = False, "not at risk"
        elif not p["alive"]:
            test_now, test_note = False, "deceased"
        elif p["age"] >= 18:
            test_now, test_note = True, "adult at risk"
        elif condition["test_children"] and risk_type in ("variant", "affected", "affected_or_carrier"):
            test_now, test_note = True, "child; condition starts in childhood"
        else:
            test_now, test_note = False, "child; testing usually waits until 18"

        results.append({
            "id": p["id"], "name": p["name"], "relationship": p["relationship"],
            "at_risk": at_risk, "risk_type": risk_type, "probability": round(prob, 3),
            "recommend_test_now": test_now, "reason": reason, "test_note": test_note,
        })
    return {"family_id": family["family_id"], "gene": family["gene"],
            "inheritance": condition["inheritance"], "relatives": results}


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=300, help="number of families")
    ap.add_argument("--seed", type=int, default=42, help="random seed (same seed = same data)")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    conditions = json.loads((DATA_DIR / "conditions.json").read_text(encoding="utf-8"))["conditions"]

    families, truths = [], []
    for i in range(1, args.n + 1):
        condition = conditions[(i - 1) % len(conditions)]   # equal mix of all conditions
        fam = generate_family(i, condition, rng)
        families.append(fam)
        truths.append(ground_truth(fam, condition))

    (DATA_DIR / "families.json").write_text(json.dumps(families, indent=2), encoding="utf-8")
    (DATA_DIR / "ground_truth.json").write_text(json.dumps(truths, indent=2), encoding="utf-8")

    n_people = sum(len(f["people"]) for f in families)
    n_risk = sum(r["at_risk"] for t in truths for r in t["relatives"])
    n_test = sum(r["recommend_test_now"] for t in truths for r in t["relatives"])
    print(f"Generated {len(families)} families, {n_people} people")
    print(f"At-risk relatives: {n_risk} | recommended for testing now: {n_test}")
    print("Saved data/families.json and data/ground_truth.json")


if __name__ == "__main__":
    main()