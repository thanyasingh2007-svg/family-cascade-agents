"""
inheritance_tool.py
A deterministic calculator for genetic risk in a family tree. The risk agent CALLS
this instead of doing probability maths itself (which LLMs get wrong).

It works from the tree's STRUCTURE (who is whose parent), not from relationship labels,
so it is independent of the answer key in generate_families.py.
  - Dominant:  risk = how much DNA two people share (coefficient of relationship),
               found by tracing paths through common ancestors.
  - Recessive: parents and children of an affected patient must be carriers;
               full siblings 3/4; everyone else 2 x relationship coefficient.
  - X-linked:  follows the X chromosome: only mothers pass it to sons,
               and fathers pass their X to every daughter.

Same simplifying assumptions as the answer key: Mendelian, full penetrance,
no new mutations, nobody else tested, unknown which parent passed it on,
and (X-linked) the maternal grandfather and adult males are unaffected.

Input person format (what the pedigree agent produces):
  {"name", "sex": "F"/"M", "age", "alive", "adopted", "mother": name|None, "father": name|None}

Self-test:  python inheritance_tool.py     (compares against the answer key for all families)
"""

from functools import lru_cache


def _parents(person, by_name):
    """Biological parents only: an adopted person's listed parents are not biological."""
    if person.get("adopted"):
        return []
    return [by_name[p] for p in (person.get("mother"), person.get("father")) if p in by_name]


def _ancestor_paths(name, by_name):
    """Every upward path from a person to each ancestor (including themself)."""
    paths = {name: [[name]]}
    frontier = [[name]]
    while frontier:
        new = []
        for path in frontier:
            for parent in _parents(by_name[path[-1]], by_name):
                p = path + [parent["name"]]
                paths.setdefault(parent["name"], []).append(p)
                new.append(p)
        frontier = new
    return paths


def relationship_coefficient(a, b, by_name):
    """Share of DNA two people have in common (parent 0.5, aunt 0.25, cousin 0.125...)."""
    pa, pb = _ancestor_paths(a, by_name), _ancestor_paths(b, by_name)
    r = 0.0
    for ancestor in set(pa) & set(pb):
        for path1 in pa[ancestor]:
            for path2 in pb[ancestor]:
                if set(path1) & set(path2) == {ancestor}:   # paths may only meet at the ancestor
                    r += 0.5 ** (len(path1) - 1 + len(path2) - 1)
    return r


def _x_linked(people, by_name, patient):
    """Chance each person carries the X-linked variant (patient = affected boy)."""
    mother = by_name.get(patient.get("mother"))
    known = {}
    # upward: the patient's mother must carry it; with her father unaffected, so must HER mother
    if mother:
        known[mother["name"]] = 1.0
        grandmother = by_name.get(mother.get("mother"))
        if grandmother:
            known[grandmother["name"]] = 1.0

    @lru_cache(maxsize=None)
    def carries(name):
        if name in known:
            return known[name]
        p = by_name[name]
        if p.get("adopted"):
            return 0.0
        m = by_name.get(p.get("mother"))
        f = by_name.get(p.get("father"))
        from_mother = 0.5 * carries(m["name"]) if m else 0.0
        if p["sex"] == "M":
            if p["age"] is not None and p["age"] >= 18:
                return 0.0                         # adult men alive and well: assumed unaffected,
                                                   # so they can't pass it on to daughters either
            return from_mother                     # a son gets his X from his mother only
        from_father = carries(f["name"]) if f else 0.0   # a daughter gets her father's X
        return min(1.0, from_mother + from_father)

    return {p["name"]: carries(p["name"]) for p in people}


def compute_risks(people, patient_name, condition):
    """The tool. Returns one assessment per relative (everyone except the patient)."""
    by_name = {p["name"]: p for p in people}
    patient = by_name[patient_name]
    inheritance = condition["inheritance"]
    xl = _x_linked(people, by_name, patient) if inheritance == "x_linked_recessive" else {}
    patient_parents = {patient.get("mother"), patient.get("father")} - {None}

    results = []
    for p in people:
        if p["name"] == patient_name:
            continue
        if p.get("adopted"):
            prob, risk_type = 0.0, None
        elif inheritance == "autosomal_dominant":
            prob, risk_type = relationship_coefficient(patient_name, p["name"], by_name), "variant"
        elif inheritance == "autosomal_recessive":
            is_parent = p["name"] in patient_parents
            is_child = patient_name in (p.get("mother"), p.get("father"))
            is_full_sibling = (p.get("mother") and p.get("father") and
                               {p.get("mother"), p.get("father")} == patient_parents)
            if is_parent or is_child:
                prob, risk_type = 1.0, "carrier"
            elif is_full_sibling:
                prob, risk_type = 0.75, "affected_or_carrier"
            else:
                prob = min(1.0, 2 * relationship_coefficient(patient_name, p["name"], by_name))
                risk_type = "carrier"
        else:
            prob = xl[p["name"]]
            risk_type = "carrier" if p["sex"] == "F" else "affected"

        at_risk = prob > 0
        age = p["age"] if p["age"] is not None else 99
        test_now = bool(at_risk and p["alive"] and (
            age >= 18 or (condition["test_children"] and
                          risk_type in ("variant", "affected", "affected_or_carrier"))))
        results.append({"name": p["name"], "at_risk": at_risk,
                        "risk_type": risk_type if at_risk else None,
                        "probability": round(prob, 3), "recommend_test_now": test_now})
    return results


# ---------------------------------------------------------------- self-test

if __name__ == "__main__":
    import json
    from pathlib import Path

    families = json.loads(Path("data/families.json").read_text(encoding="utf-8"))
    truths = {t["family_id"]: t for t in json.loads(Path("data/ground_truth.json").read_text(encoding="utf-8"))}
    conditions = {c["gene"]: c for c in json.loads(Path("data/conditions.json").read_text(encoding="utf-8"))["conditions"]}

    checked = mismatches = 0
    for fam in families:
        by_id = {p["id"]: p for p in fam["people"]}
        people = [{"name": p["name"], "sex": p["sex"], "age": p["age"], "alive": p["alive"],
                   "adopted": p["adopted"],
                   "mother": by_id[p["mother_id"]]["name"] if p["mother_id"] else None,
                   "father": by_id[p["father_id"]]["name"] if p["father_id"] else None}
                  for p in fam["people"]]
        patient = by_id[fam["proband_id"]]["name"]
        tool = {r["name"]: r for r in compute_risks(people, patient, conditions[fam["gene"]])}
        for t in truths[fam["family_id"]]["relatives"]:
            got = tool[t["name"]]
            checked += 1
            same = (got["at_risk"] == t["at_risk"] and got["risk_type"] == t["risk_type"]
                    and abs(got["probability"] - t["probability"]) < 0.001
                    and got["recommend_test_now"] == t["recommend_test_now"])
            if not same:
                mismatches += 1
                if mismatches <= 10:
                    print(f"{fam['family_id']} {t['name']} ({t['relationship']}): answer key {t['probability']} "
                          f"{t['risk_type']} test={t['recommend_test_now']} | tool {got['probability']} "
                          f"{got['risk_type']} test={got['recommend_test_now']}")
    print(f"\nChecked {checked} relatives in {len(families)} families: {mismatches} disagreements")
