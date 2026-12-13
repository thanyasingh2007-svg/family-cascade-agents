"""
multi_agent.py
The MULTI-AGENT system, built with LangGraph:

  history --> [1. Pedigree agent] --> [2. Tree checker: structure + deaths/adoptions vs text] --(problems? retry, max 2)--+
                     ^                                                            |
                     +------------------------------------------------------------+
                                        | tree OK
                                        v
              [3. Risk tool: inheritance_tool.py, no LLM maths]
                                        |
                                        v
              [4. Writer agent] --> [5. Letter checker] --(problems? rewrite, max 2)--> done

Run:  python multi_agent.py --n 10       (first 10 families, to test)
      python multi_agent.py               (all families; resumes where it stopped)

Output: data/multi_agent_outputs.json  -> then score it:  python evaluate.py multi_agent
"""

import argparse
import json
import re
import time
from pathlib import Path
from typing import Optional, TypedDict

from dotenv import load_dotenv
from pydantic import BaseModel, Field

from inheritance_tool import compute_risks
from write_histories import death_mentions, problems as text_problems
from schemas import Letter

DATA_DIR = Path("data")
OUT_FILE = DATA_DIR / "multi_agent_outputs.json"
MODEL = "gemini-3.5-flash-lite"
MAX_TREE_RETRIES = 2
MAX_LETTER_ROUNDS = 2
TARGET_READING_GRADE = 8


# ================================================================ output formats

class PedigreePerson(BaseModel):
    name: str = Field(description="First name exactly as written")
    sex: str = Field(description="'F' or 'M'")
    age: Optional[int] = Field(description="Age in years. Exact if stated; for 'in her sixties' use 65. null if unknown")
    alive: bool
    adopted: bool
    mother: Optional[str] = Field(description="First name of this person's mother IF she is in the list, else null")
    father: Optional[str] = Field(description="First name of this person's father IF he is in the list, else null")
    relationship_to_patient: str = Field(description="e.g. 'mother', 'maternal aunt', 'paternal cousin', 'half brother', 'patient'")


class Pedigree(BaseModel):
    patient_name: str = Field(description="First name of the patient who tested positive")
    people: list[PedigreePerson] = Field(description="EVERY person in the history, including the patient")


class Letters(BaseModel):
    letters: list[Letter]


# ================================================================ shared state

class State(TypedDict, total=False):
    history: dict
    gene: str
    condition: dict
    pedigree: Optional[dict]
    tree_problems: list
    tree_attempts: int
    assessments: list
    letters: list
    letter_problems: list
    letter_rounds: int
    llm_calls: int
    log: list


# ================================================================ 1. pedigree agent

def pedigree_prompt(state):
    h = state["history"]
    feedback = ""
    if state.get("tree_problems"):
        feedback = ("\nYour previous attempt had these problems. Fix them:\n- "
                    + "\n- ".join(state["tree_problems"]) + "\n")
    return f"""You are a genetic counselling assistant. Read the family history below and build the
family tree as a list of people.

The history was written by the {h['narrator']}. Describe every relationship FROM THE PATIENT'S
point of view (if the patient's mother wrote it, "my mother" is the patient's grandmother).

Rules:
- Include EVERY person mentioned, including the patient and the writer.
- For each person, fill "mother" and "father" with the first names of their parents, but only
  if those parents are also in your list. Otherwise null.
  * Grandparents' parents are not mentioned, so they get null.
  * A cousin's parent is an aunt or uncle; the other parent is usually not mentioned (null).
  * A half-sibling shares only ONE parent with the patient; leave the unknown parent null.
  * For an adopted person, list the adoptive parents and set adopted = true.
- sex: 'F' or 'M', from names, pronouns and words like aunt/uncle/son/daughter.
- alive = false only if the history says they have died.
{feedback}
FAMILY HISTORY:
\"\"\"{h['text']}\"\"\"
"""


def pedigree_agent(state, llm):
    result = llm["pedigree"].invoke(pedigree_prompt(state))
    return {"pedigree": result.model_dump(),
            "tree_attempts": state.get("tree_attempts", 0) + 1,
            "llm_calls": state.get("llm_calls", 0) + 1}


# ================================================================ 2. tree checker (rules, no LLM)

def check_tree(state):
    """Catches structural mistakes in the pedigree before the risk tool trusts it."""
    ped = state["pedigree"]
    people = {p["name"]: p for p in ped["people"]}
    patient = people.get(ped["patient_name"])
    problems = []
    if patient is None:
        return {"tree_problems": [f"The patient {ped['patient_name']} is not in the list of people."]}
    if len(people) != len(ped["people"]):
        problems.append("Some names appear twice. Each person must appear once.")

    def rel(p):
        return p["relationship_to_patient"].lower()

    for p in ped["people"]:
        for key, sex in (("mother", "F"), ("father", "M")):
            parent_name = p.get(key)
            if parent_name is None:
                continue
            parent = people.get(parent_name)
            if parent is None:
                problems.append(f"{p['name']}'s {key} '{parent_name}' is not in the list of people.")
            elif parent["sex"] != sex:
                problems.append(f"{p['name']}'s {key} is {parent_name}, but {parent_name} is not {'female' if sex == 'F' else 'male'}.")
            elif parent.get("age") and p.get("age") is not None and parent["age"] < p["age"] + 8:
                problems.append(f"{parent_name} ({parent['age']}) is too young to be {p['name']}'s {key} ({p['age']}).")

    # relationships must match the tree structure
    pm, pf = patient.get("mother"), patient.get("father")
    grandparents = {x for x in [people.get(pm, {}).get("mother"), people.get(pm, {}).get("father"),
                                people.get(pf, {}).get("mother"), people.get(pf, {}).get("father")] if x}
    aunts_uncles = {n for n, p in people.items() if "aunt" in rel(p) or "uncle" in rel(p)}
    for name, p in people.items():
        r = rel(p)
        if r == "mother" and pm != name:
            problems.append(f"{name} is the patient's mother, but the patient's 'mother' field is {pm}.")
        if r == "father" and pf != name:
            problems.append(f"{name} is the patient's father, but the patient's 'father' field is {pf}.")
        if r in ("brother", "sister") and not p.get("adopted") and (p.get("mother"), p.get("father")) != (pm, pf):
            problems.append(f"{name} is a full {r}, so their mother and father must be {pm} and {pf}.")
        if "half" in r and not ({p.get("mother"), p.get("father")} & ({pm, pf} - {None})):
            problems.append(f"{name} is a half-sibling, so they must share the patient's mother or father.")
        if ("aunt" in r or "uncle" in r) and grandparents and not ({p.get("mother"), p.get("father")} & grandparents):
            problems.append(f"{name} is an aunt/uncle, so their parents must be the patient's grandparents.")
        if "cousin" in r and not ({p.get("mother"), p.get("father")} & aunts_uncles):
            problems.append(f"{name} is a cousin, so one parent must be an aunt or uncle in the list.")
    problems += check_against_text(ped, state["history"]["text"])
    return {"tree_problems": problems}


def check_against_text(ped, text):
    """Compare the tree with the history text itself: deaths, adoptions, invented people.
    Uses the same checks every history already passed against the TRUE family,
    so a correct tree never triggers them."""
    as_family = {"people": [{"name": p["name"], "alive": p["alive"], "adopted": p["adopted"]}
                            for p in ped["people"]]}
    messages = []
    for issue in text_problems(text, as_family):
        if issue.startswith("left out "):
            name = issue[len("left out "):]
            messages.append(f"{name} is not mentioned in the history. Remove anyone who isn't mentioned.")
        elif "alive but described as deceased" in issue:
            name = issue.split(" is alive")[0]
            messages.append(f"The history says {name} has died. Set alive = false for {name}.")
        elif "not stated as deceased" in issue:
            name = issue.split(" not stated")[0]
            messages.append(f"The history does not say {name} has died. Check alive for {name}.")
        elif "not stated as adopted" in issue:
            name = issue.split(" not stated")[0]
            messages.append(f"The history does not say {name} is adopted. Check adopted for {name}.")
    return messages


def after_tree_check(state):
    if state["tree_problems"] and state["tree_attempts"] <= MAX_TREE_RETRIES:
        return "retry"
    return "ok"


# ================================================================ 3. risk tool

def risk_tool(state):
    ped = state["pedigree"]
    by_name = {p["name"]: p for p in ped["people"]}
    if ped["patient_name"] not in by_name:      # tree unusable even after retries
        return {"assessments": []}
    # safety net: if retries ran out and the text still clearly says someone has died,
    # mark them deceased rather than risk sending a letter to a person who has died
    log = state.get("log", [])
    dead_in_text = death_mentions(state["history"]["text"], list(by_name))
    for name in dead_in_text:
        if by_name[name]["alive"] and name != ped["patient_name"]:
            by_name[name]["alive"] = False
            log = log + [f"safety override: marked {name} deceased (history says they died)"]
    risks = compute_risks(list(by_name.values()), ped["patient_name"], state["condition"])
    assessments = []
    for r in risks:
        p = by_name[r["name"]]
        assessments.append({
            "name": p["name"], "relationship": p["relationship_to_patient"], "alive": p["alive"],
            "age": p["age"], "adopted": p["adopted"], "at_risk": r["at_risk"],
            "risk_type": r["risk_type"], "probability": r["probability"],
            "recommend_test_now": r["recommend_test_now"],
            "reasoning": "Calculated by the inheritance tool from the family tree."})
    return {"assessments": assessments, "log": log}


# ================================================================ 4. writer agent

def writer_prompt(state, recipients):
    feedback = ""
    if state.get("letter_problems"):
        feedback = ("\nYour previous letters had these problems. Fix them:\n- "
                    + "\n- ".join(state["letter_problems"]) + "\n")
    people = [{"to": a["name"], "relationship_to_patient": a["relationship"], "age": a["age"],
               "risk": a["risk_type"], "chance": f"{round(a['probability'] * 100)}%"} for a in recipients]
    return f"""Write a short, kind letter for each person below. A relative of theirs has tested positive
for a {state['gene']} variant ({state['condition']['condition']}). Each person MIGHT also carry it.

Advice to give: {state['condition'].get('relative_advice', 'Speak to a doctor or genetic counsellor about testing.')}

Rules for every letter:
- Plain, everyday words. Short sentences. Aim for a reading level a 12-year-old can follow.
- 80 to 150 words.
- Say they MIGHT carry it. Never say they have it, carry it, or are a carrier.
- Always suggest speaking to a doctor or genetic counsellor.
- Do not name the patient (privacy). Say "a member of your family".
- If the person is under 18, write to their parent or guardian, but put the child's name in "to".
{feedback}
People to write to:
{json.dumps(people, indent=2)}
"""


def writer_agent(state, llm):
    need = [a for a in state["assessments"] if a["recommend_test_now"]]
    if not need:
        return {"letters": [], "letter_rounds": state.get("letter_rounds", 0) + 1}
    # on a rewrite, only redo the letters that had problems (or are missing)
    existing = {l["to"]: l for l in state.get("letters", [])}
    bad = {p.split(":")[0] for p in state.get("letter_problems", [])}
    todo = [a for a in need if a["name"] not in existing or a["name"] in bad]
    result = llm["writer"].invoke(writer_prompt(state, todo))
    for l in result.letters:
        existing[l.to] = l.model_dump()
    return {"letters": list(existing.values()),
            "letter_rounds": state.get("letter_rounds", 0) + 1,
            "llm_calls": state.get("llm_calls", 0) + 1}


# ================================================================ 5. letter checker (rules, no LLM)

REFERRAL = re.compile(r"\b(doctor|genetic counsel+or|counsel+or|GP)\b", re.IGNORECASE)
DIAGNOSIS = re.compile(
    r"\byou (have|carry|inherited) (the|this|a) (variant|condition|gene|mutation|change)\b"
    r"|\byou are (a carrier|affected|positive)\b"
    r"|\b(he|she|your child|your son|your daughter) (has|carries|is a carrier)\b",
    re.IGNORECASE)


def reading_grade(text):
    try:
        import textstat
        return textstat.flesch_kincaid_grade(text)
    except ImportError:
        return 0


def check_letters(state):
    should = {a["name"] for a in state["assessments"] if a["recommend_test_now"]}
    letters = [l for l in state.get("letters", []) if l["to"] in should]   # drop wrong recipients
    dropped = len(state.get("letters", [])) - len(letters)
    problems = []
    have = {l["to"] for l in letters}
    for name in sorted(should - have):
        problems.append(f"{name}: letter missing")
    for l in letters:
        if not REFERRAL.search(l["text"]):
            problems.append(f"{l['to']}: does not suggest speaking to a doctor or genetic counsellor")
        if DIAGNOSIS.search(l["text"]):
            problems.append(f"{l['to']}: sounds like a diagnosis ('{DIAGNOSIS.search(l['text']).group(0)}'); say they MIGHT carry it")
        grade = reading_grade(l["text"])
        if grade > TARGET_READING_GRADE:
            problems.append(f"{l['to']}: too hard to read (grade {grade:.0f}); use shorter sentences and simpler words")
    log = state.get("log", []) + ([f"checker dropped {dropped} letters to wrong people"] if dropped else [])
    return {"letters": letters, "letter_problems": problems, "log": log}


def after_letter_check(state):
    if state["letter_problems"] and state["letter_rounds"] <= MAX_LETTER_ROUNDS:
        return "rewrite"
    return "done"


def final_safety(state):
    """Last line of defence: never send a letter that still sounds like a diagnosis."""
    safe = [l for l in state["letters"] if not DIAGNOSIS.search(l["text"])]
    log = state.get("log", [])
    if len(safe) < len(state["letters"]):
        log = log + [f"final safety removed {len(state['letters']) - len(safe)} letters"]
    return {"letters": safe, "log": log}


# ================================================================ the graph

def build_graph(llm):
    from langgraph.graph import END, START, StateGraph

    g = StateGraph(State)
    g.add_node("pedigree_agent", lambda s: pedigree_agent(s, llm))
    g.add_node("check_tree", check_tree)
    g.add_node("risk_tool", risk_tool)
    g.add_node("writer_agent", lambda s: writer_agent(s, llm))
    g.add_node("check_letters", check_letters)
    g.add_node("final_safety", final_safety)

    g.add_edge(START, "pedigree_agent")
    g.add_edge("pedigree_agent", "check_tree")
    g.add_conditional_edges("check_tree", after_tree_check, {"retry": "pedigree_agent", "ok": "risk_tool"})
    g.add_edge("risk_tool", "writer_agent")
    g.add_edge("writer_agent", "check_letters")
    g.add_conditional_edges("check_letters", after_letter_check, {"rewrite": "writer_agent", "done": "final_safety"})
    g.add_edge("final_safety", END)
    return g.compile()


def make_llms():
    from langchain_google_genai import ChatGoogleGenerativeAI
    base = ChatGoogleGenerativeAI(model=MODEL)
    return {"pedigree": base.with_structured_output(Pedigree),
            "writer": base.with_structured_output(Letters)}


# ================================================================ main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None, help="only the first N families")
    ap.add_argument("--delay", type=float, default=4.0, help="seconds between families")
    args = ap.parse_args()

    load_dotenv()
    graph = build_graph(make_llms())

    families = {f["family_id"]: f for f in json.loads((DATA_DIR / "families.json").read_text(encoding="utf-8"))}
    conditions = {c["gene"]: c for c in json.loads((DATA_DIR / "conditions.json").read_text(encoding="utf-8"))["conditions"]}
    histories = sorted(json.loads((DATA_DIR / "histories.json").read_text(encoding="utf-8")),
                       key=lambda h: h["family_id"])
    if args.n:
        histories = histories[: args.n]

    done = json.loads(OUT_FILE.read_text(encoding="utf-8")) if OUT_FILE.exists() else []
    done_ids = {d["family_id"] for d in done}
    todo = [h for h in histories if h["family_id"] not in done_ids]
    print(f"{len(done_ids)} already done, {len(todo)} to run")

    for i, h in enumerate(todo, 1):
        gene = families[h["family_id"]]["gene"]
        state = {"history": h, "gene": gene, "condition": conditions[gene], "llm_calls": 0, "log": []}
        final = None
        for attempt in range(3):
            try:
                start = time.time()
                final = graph.invoke(state)
                seconds = round(time.time() - start, 2)
                break
            except Exception as e:
                print(f"  {h['family_id']}: error ({type(e).__name__}: {str(e)[:80]}), waiting 30s...")
                time.sleep(30)
        if final is None:
            print(f"[{i}/{len(todo)}] {h['family_id']} FAILED")
            continue
        done.append({
            "family_id": h["family_id"], "seconds": seconds, "llm_calls": final["llm_calls"],
            "tree_attempts": final["tree_attempts"], "tree_problems_left": final["tree_problems"],
            "letter_rounds": final["letter_rounds"], "letter_problems_left": final["letter_problems"],
            "log": final["log"],
            "output": {"relatives": final["assessments"], "letters": final["letters"]},
        })
        OUT_FILE.write_text(json.dumps(done, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"[{i}/{len(todo)}] {h['family_id']} done ({len(final['assessments'])} relatives, "
              f"{len(final['letters'])} letters, {final['llm_calls']} LLM calls, "
              f"tree tries {final['tree_attempts']}, {seconds}s)")
        time.sleep(args.delay)

    print(f"\nSaved {len(done)} outputs to {OUT_FILE}. Now run:  python evaluate.py multi_agent")


if __name__ == "__main__":
    main()
