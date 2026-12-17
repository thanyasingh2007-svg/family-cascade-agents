"""
write_histories.py
Uses Gemini to turn each structured family into a free-text family history,
written the way a real person would describe their family.

Run:  python write_histories.py --n 5        (test on the first 5 families)
      python write_histories.py               (all families; resumes where it stopped)

Output: data/histories.json

Who writes the history:
  - adult patient  -> the patient, about their own family
  - child patient  -> the child's mother, about her family
Names are unique within each family, so evals can match people by name.
"""

import argparse
import json
import random
import re
import time
from pathlib import Path

from dotenv import load_dotenv

DATA_DIR = Path("data")
OUT_FILE = DATA_DIR / "histories.json"
MODEL = "gemini-3.5-flash-lite"

STYLES = [
    "casual and chatty, like a message to a doctor's clinic",
    "short and to the point, a bit disorganised",
    "detailed and careful, like filling in a form in sentences",
    "worried and a little rambling, mentions people out of order",
]


# ---------------------------------------------------------------- describing people

def he_she(p):
    return "son" if p["sex"] == "M" else "daughter"


def describe_for_adult(p, by_id):
    """Relationship phrase when the adult patient is writing."""
    rel, side = p["relationship"], p["side"]
    if rel in ("grandmother", "grandfather", "aunt", "uncle"):
        return f"my {side} {rel}"
    if rel == "cousin":
        parent = by_id.get(p["mother_id"]) or by_id.get(p["father_id"])
        return f"my cousin ({parent['name']}'s {he_she(p)})"
    if rel in ("half_brother", "half_sister"):
        via = "mother" if side == "maternal" else "father"
        return f"my {rel.replace('_', ' ')} (same {via}, different other parent)"
    return f"my {rel}"


def describe_for_mother(p, by_id):
    """Relationship phrase when the child patient's mother is writing."""
    rel, side = p["relationship"], p["side"]
    if rel == "proband":
        return f"my {he_she(p)} (the patient)"
    if rel == "mother":
        return "me (the writer)"
    if rel == "father":
        return "my husband (the patient's father)"
    if rel in ("grandmother", "grandfather"):
        word = "mother" if rel == "grandmother" else "father"
        return f"my {word}" if side == "maternal" else f"my husband's {word}"
    if rel in ("aunt", "uncle"):
        word = "sister" if rel == "aunt" else "brother"
        return f"my {word}" if side == "maternal" else f"my husband's {word}"
    if rel == "cousin":
        parent = by_id.get(p["mother_id"]) or by_id.get(p["father_id"])
        return f"{parent['name']}'s {he_she(p)}"
    if rel in ("brother", "sister"):
        return f"my {he_she(p)}"
    if rel in ("half_brother", "half_sister"):
        if side == "maternal":
            return f"my {he_she(p)} from my earlier marriage"
        return f"my husband's {he_she(p)} from his earlier marriage"
    if rel in ("son", "daughter"):
        return f"my grand{rel}"
    return rel


def people_list(fam):
    by_id = {p["id"]: p for p in fam["people"]}
    proband = by_id[fam["proband_id"]]
    narrator_is_mother = proband["age"] < 18
    lines = []
    for p in fam["people"]:
        if narrator_is_mother:
            phrase = describe_for_mother(p, by_id)
        elif p["relationship"] == "proband":
            phrase = "me (the writer and patient)"
        else:
            phrase = describe_for_adult(p, by_id)
        status = "deceased" if not p["alive"] else f"age {p['age']}"
        adopted = ", adopted" if p["adopted"] else ""
        lines.append(f"- {p['name']}: {phrase}, {status}{adopted}")
    narrator = "mother of the patient" if narrator_is_mother else "patient"
    return narrator, proband, "\n".join(lines)


def build_prompt(fam, style):
    narrator, proband, plist = people_list(fam)
    who = (f"You are the mother of {proband['name']}, a child who just tested positive"
           if narrator == "mother of the patient"
           else f"You are {proband['name']}, who just tested positive")
    return f"""{who} for a {fam['gene']} variant ({fam['condition']}).
A genetic counsellor asked you to describe your family. Write that description in first person.

Writing style: {style}.

People to include (EVERY person must be mentioned by first name):
{plist}

Rules:
- Mention every person above by first name, with how they are related to you.
- Give exact ages for anyone under 25. For others you may be approximate ("in her sixties").
- Make it clear who has passed away and who is adopted.
- Even if your style is rambling, never contradict yourself about how someone is related,
  whether they have died, or whether they are adopted.
- Do NOT invent extra relatives, and do NOT guess anyone's genetic risk or test results.
- Plain text only, 120 to 350 words, no headings or bullet points.
"""


# ---------------------------------------------------------------- calling Gemini

def response_text(resp):
    content = resp.content
    if isinstance(content, str):
        return content
    return "".join(block.get("text", "") for block in content if isinstance(block, dict))


def missing_names(text, fam):
    # whole-word match, so "Hari" is not counted as found inside "Harini"
    return [p["name"] for p in fam["people"]
            if not re.search(rf"\b{re.escape(p['name'])}\b", text, re.IGNORECASE)]


DEATH_PHRASES = re.compile(
    r"\b(passed away|passed on|died|deceased|no longer with us|lost (?:him|her)|death|late)\b",
    re.IGNORECASE)
AGE_AFTER_LATE = re.compile(
    r"\s+(teens|twenties|thirties|forties|fifties|sixties|seventies|eighties|nineties|\d)",
    re.IGNORECASE)
NEGATIONS = {"no", "nobody", "none", "not", "never", "neither", "nor", "without"}


def death_mentions(text, names):
    """Return the set of names the text says have died.
    Each death phrase is linked to the NEAREST name, ignoring
    'late sixties'-style ages and negated phrases like 'nobody has passed away'."""
    words = [(m.group(0), m.start()) for m in re.finditer(r"[A-Za-z']+", text)]
    # sentence number of each word, so a death phrase only links to names in its own sentence
    ends = [m.end() for m in re.finditer(r"[.!?](\s|$)", text)]
    sent_of = [sum(1 for e in ends if e <= pos) for _, pos in words]
    lower_names = {n.lower(): n for n in names}
    name_positions = []
    for i, (w, _) in enumerate(words):
        base = re.sub(r"'s$", "", w).lower()
        if base in lower_names:
            name_positions.append((i, lower_names[base]))

    described_dead = set()
    pronouns = {"he", "she", "they", "him", "her", "them"}
    for m in DEATH_PHRASES.finditer(text):
        phrase = m.group(1).lower()
        if phrase == "late" and AGE_AFTER_LATE.match(text, m.end()):
            continue                                   # "late sixties" is an age
        if phrase in ("death", "lost him", "lost her"):
            continue                                   # "since we lost her": can't tell who
        idx = next(i for i, (_, pos) in enumerate(words) if pos >= m.start())
        before = [w.lower() for w, _ in words[max(0, idx - 6): idx]]
        if set(before) & NEGATIONS or any(w.endswith("n't") for w in before):
            continue                                   # "nobody has passed away"
        if set(before[-2:]) & pronouns:
            continue                                   # "after he died": a pronoun, not a name
        # names in this sentence, skipping possessives ("Rajesh's parents passed away")
        candidates = [(i, n) for i, n in name_positions
                      if sent_of[i] == sent_of[idx] and not words[i][0].lower().endswith("'s")]
        if phrase == "late":                           # "the late Sanjay" / "late father Sanjay"
            after = [n for i, n in candidates if idx < i <= idx + 3]
            if after:
                described_dead.add(after[0])
            continue
        # "Radha, who is deceased" / "Sanjay passed away": the person comes BEFORE the phrase
        prior = [(i, n) for i, n in candidates if i < idx and idx - i <= 10]
        if prior:
            described_dead.add(max(prior)[1])
    return described_dead


ALIVE_SIGNAL = re.compile(
    r"\bstill (alive|going|around|with us|living|here)\b"
    r"|\bis (now |somehow |remarkably |amazingly )?(about |around |approximately |roughly |nearly )?(an? \w+ )?\d+\b"
    r"|\b(at|aged?) (age )?\d+\b|\byears old\b"
    r"|\bin (his|her) (twenties|thirties|forties|fifties|sixties|seventies|eighties|nineties)\b",
    re.IGNORECASE)
SEGMENT_END = re.compile(r";|\b(while|but|though|although|whereas)\b|[.!?]", re.IGNORECASE)


def described_as_alive(text, name, other_names):
    """True if the text gives this person a living age or says they are still alive,
    e.g. 'grandfather Karthik is still going strong at 112'.
    Looks only at the words right after the name, up to the next person or clause change."""
    # skip possessives: in "Rajesh's son is 26", the age belongs to the son, not Rajesh
    for m in re.finditer(rf"\b{re.escape(name)}\b(?!['\u2019]s\b)", text, re.IGNORECASE):
        rest = text[m.end():]
        stops = [x.start() for x in [SEGMENT_END.search(rest)] if x]
        for other in other_names:
            o = re.search(rf"\b{re.escape(other)}\b", rest, re.IGNORECASE)
            if o:
                stops.append(o.start())
        segment = rest[: min(stops)] if stops else rest
        if ALIVE_SIGNAL.search(segment) and not DEATH_PHRASES.search(segment):
            return True
    return False


def sentences_with(name, text):
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s for s in sentences if re.search(rf"\b{re.escape(name)}\b", s, re.IGNORECASE)]


def problems(text, fam):
    """Everything wrong with a history. Empty list = good."""
    issues = [f"left out {n}" for n in missing_names(text, fam)]
    dead_by_text = death_mentions(text, [p["name"] for p in fam["people"]])
    names = [p["name"] for p in fam["people"]]
    for p in fam["people"]:
        sents = sentences_with(p["name"], text)
        if not sents:
            continue
        if p["alive"] and p["name"] in dead_by_text:
            issues.append(f"{p['name']} is alive but described as deceased")
        if not p["alive"] and (not any(DEATH_PHRASES.search(s) for s in sents)
                               or described_as_alive(text, p["name"], [n for n in names if n != p["name"]])):
            issues.append(f"{p['name']} not stated as deceased")
        if p["adopted"] and not any("adopt" in s.lower() for s in sents):
            issues.append(f"{p['name']} not stated as adopted")
    return issues


def write_one(llm, fam, rng, retries=3):
    style = rng.choice(STYLES)
    prompt = build_prompt(fam, style)
    for attempt in range(1, retries + 1):
        try:
            text = response_text(llm.invoke(prompt)).strip()
        except Exception as e:  # usually a rate limit: wait and try again
            print(f"  {fam['family_id']}: API error ({type(e).__name__}), waiting 30s...")
            time.sleep(30)
            continue
        issues = problems(text, fam)
        if not issues:
            narrator, _, _ = people_list(fam)
            return {"family_id": fam["family_id"], "narrator": narrator,
                    "style": style, "text": text}
        print(f"  {fam['family_id']}: attempt {attempt} problems: {issues}, retrying")
    return None


def recheck(apply=False):
    families = {f["family_id"]: f for f in json.loads((DATA_DIR / "families.json").read_text(encoding="utf-8"))}
    saved = json.loads(OUT_FILE.read_text(encoding="utf-8"))
    keep, removed = [], 0
    for h in saved:
        issues = problems(h["text"], families[h["family_id"]])
        if issues:
            print(f"{h['family_id']}: {issues}")
            removed += 1
        else:
            keep.append(h)
    print(f"\n{len(keep)} look good, {removed} have problems.")
    if not apply:
        print("Nothing was deleted. Add --apply to remove the bad ones so they get rewritten.")
        return
    backup = OUT_FILE.with_suffix(".backup.json")
    backup.write_text(json.dumps(saved, indent=2, ensure_ascii=False), encoding="utf-8")
    OUT_FILE.write_text(json.dumps(keep, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Removed {removed} (backup of everything saved to {backup}). "
          "Run without --recheck to rewrite them.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=None, help="only the first N families")
    ap.add_argument("--recheck", action="store_true",
                    help="check saved histories and REPORT problems (deletes nothing)")
    ap.add_argument("--apply", action="store_true",
                    help="with --recheck: actually remove the bad ones so they get rewritten")
    ap.add_argument("--redo", nargs="+", default=[],
                    help="family IDs to delete and rewrite, e.g. --redo F056 F122")
    ap.add_argument("--delay", type=float, default=4.0, help="seconds between calls (free-tier limits)")
    args = ap.parse_args()

    if args.recheck:
        recheck(apply=args.apply)
        return
    if args.redo and OUT_FILE.exists():
        saved = json.loads(OUT_FILE.read_text(encoding="utf-8"))
        kept = [h for h in saved if h["family_id"] not in args.redo]
        OUT_FILE.write_text(json.dumps(kept, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"Removed {len(saved) - len(kept)} histories to rewrite: {args.redo}")

    load_dotenv()
    from langchain_google_genai import ChatGoogleGenerativeAI
    llm = ChatGoogleGenerativeAI(model=MODEL, temperature=0.9)

    families = json.loads((DATA_DIR / "families.json").read_text(encoding="utf-8"))
    if args.n:
        families = families[: args.n]

    done = json.loads(OUT_FILE.read_text(encoding="utf-8")) if OUT_FILE.exists() else []
    done_ids = {h["family_id"] for h in done}
    rng = random.Random(42)

    todo = [f for f in families if f["family_id"] not in done_ids]
    print(f"{len(done_ids)} already done, {len(todo)} to write")
    failed = []
    for i, fam in enumerate(todo, 1):
        result = write_one(llm, fam, rng)
        if result:
            done.append(result)
            OUT_FILE.write_text(json.dumps(done, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"[{i}/{len(todo)}] {fam['family_id']} done")
        else:
            failed.append(fam["family_id"])
            print(f"[{i}/{len(todo)}] {fam['family_id']} FAILED")
        time.sleep(args.delay)

    print(f"\nFinished. {len(done)} histories saved to {OUT_FILE}")
    if failed:
        print(f"Failed (run the script again to retry): {failed}")


if __name__ == "__main__":
    main()
