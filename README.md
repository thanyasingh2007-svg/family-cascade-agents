# Family Cascade Agents

**A multi-agent LLM system that finds which relatives of a genetic-test patient may be at risk, and writes them safe, plain-language letters, evaluated against a single-prompt baseline on 300 synthetic families.**

> ⚠️ Research prototype for learning and evaluation. **Not a clinical tool**, and not medical advice. All families, names and histories are synthetic.

---

## The problem

When someone tests positive for an inherited genetic variant (for example in *BRCA1*, linked to breast and ovarian cancer), their relatives may carry it too. **Cascade testing** means contacting those relatives so they can get tested, but working out *who* is at risk, *how likely* it is, and *whether they should be tested now* takes careful reasoning about the family tree.

This project asks: **can LLMs do this reliably from a messy, free-text family history, and does a multi-agent design with a deterministic tool beat a single prompt?**

## Results

Both systems were scored on the same **209 families** (about 3,000 relatives) by the same evaluator. *(Final 300-family numbers coming soon.)*

| Metric | Single-prompt baseline | Multi-agent system |
|---|---|---|
| **Risk probability correct** | 74.6% | **99.8%** |
| At-risk relatives, F1 | 0.932 | **0.979** |
| — X-linked conditions | 0.742 | **0.981** |
| — Recessive conditions | 0.889 | **0.970** |
| — Dominant conditions | 0.984 | 0.984 |
| "Offer testing now", F1 | 0.940 | **0.980** |
| Relatives found in the history | 97.2% | **100%** |
| Patient listed as their own relative | 13 | **1** |
| Letters sent to people who didn't need one | 65 | **16** |
| Letters with diagnosis-style wording\* | 35 | **0** |
| Letter reading grade level\* | 11.7 | **6.0** |
| Testing recommended for a deceased relative | 14 | 15 *(fix in progress, see below)* |
| LLM calls per family | 1 | 2.25 |
| Median time per family | 5.7 s | 6.0 s |

\* The multi-agent letter checker uses rules similar to the evaluator's for these two metrics, so they partly measure what the system was optimised for. An independent LLM-as-judge for letter quality is planned.

**Key takeaway:** the LLM *reads* family histories well, but *calculates* risk poorly. Moving the maths into a deterministic tool took probability accuracy from 75% to almost 100%.

## How it works

```mermaid
flowchart LR
    H[Free-text family history] --> P[Pedigree agent<br/>LLM builds the family tree]
    P --> C1{Tree checker<br/>structure + text}
    C1 -- problems, retry up to 2x --> P
    C1 -- OK --> T[Inheritance tool<br/>deterministic risk maths]
    T --> W[Writer agent<br/>LLM writes letters]
    W --> C2{Letter checker<br/>safety + readability}
    C2 -- problems, rewrite up to 2x --> W
    C2 -- OK --> O[Risk assessments + letters]
```

1. **Pedigree agent (Gemini):** reads the history and builds the family tree, including each person's mother and father, age, and whether they are alive or adopted. It handles histories written by the patient *or* by a child patient's mother ("my mother" = the patient's grandmother).
2. **Tree checker (rules):** catches structural errors (a full sibling with the wrong parents, an aunt whose parents aren't the grandparents, a male "mother") and contradictions with the text (someone described as having died but marked alive, or people who aren't mentioned at all). Problems go back to the agent as feedback.
3. **Inheritance tool (Python, no LLM):** computes each relative's risk from the tree's structure: shared-DNA coefficients for dominant conditions, obligate carriers for recessive ones, and X-chromosome tracing for X-linked ones.
4. **Writer agent (Gemini):** writes a short, kind letter for each person who should be offered testing, without naming the patient.
5. **Letter checker (rules):** drops letters to the wrong people, and sends back letters that state a diagnosis, lack a doctor or genetic-counsellor referral, or are too hard to read.

Built with **LangGraph**, **Gemini (gemini-3.5-flash-lite)** with structured outputs via **Pydantic**, and **networkx/Graphviz** for family trees.

## The data

Real family genetic data is private, and a synthetic dataset gives an **exact answer key** for every relative, so I generated it:

- **300 families, 4,309 relatives**, across 7 conditions: *BRCA1*, *BRCA2* (hereditary breast and ovarian cancer), *MLH1* (Lynch syndrome), *LDLR* (familial hypercholesterolemia), *HBB* (beta-thalassemia), *CFTR* (cystic fibrosis) and *DMD* (Duchenne muscular dystrophy), covering **dominant, recessive and X-linked** inheritance.
- Families include **half-siblings, adopted relatives and deceased relatives**: the cases most likely to trip up an AI.
- **Gemini wrote a free-text history for each family** in four styles (casual, brief, careful, rambling), checked automatically for missing people and wrong deaths or adoptions.

Example family tree (Duchenne muscular dystrophy, X-linked): risk runs only through the mother's side.

![Example family tree](data/trees/F007.png)

**Simplifying assumptions** (used by both the answer key and the systems): Mendelian inheritance with full penetrance, no new mutations, nobody else tested, unknown which parent passed the variant on; for X-linked conditions, the maternal grandfather and adult males are assumed unaffected. Children are only offered testing for conditions that start in childhood.

## How it's evaluated

`evaluate.py` scores any system against the answer key in five areas:

1. **Reading the history:** relatives found, invented relatives, alive/deceased, adoption, ages
2. **Risk assessment:** at-risk precision/recall/F1 (overall and per inheritance pattern), probability accuracy
3. **Testing recommendations:** test-now F1, plus safety counts (children tested too early, testing recommended for deceased relatives)
4. **Letters:** coverage, unneeded letters, doctor/counsellor referral, diagnosis language, reading grade
5. **Cost:** LLM calls and median time per family

Every individual mistake is logged to a CSV, and `analyze_errors.py` breaks errors down by relationship and inheritance pattern.

## What I learned

- **One missing assumption made the baseline look much worse than it was.** In early tests, the baseline silently assumed it knew which parent passed the variant on, doubling risk on one side and ignoring the other. Stating "it is not known which parent passed it on" raised at-risk recall from **0.61 to 0.94** (10-family pilot). Implicit assumptions are a major source of LLM error.
- **The baseline's remaining errors were maths, not reading.** It consistently doubled second- and third-degree risks (aunts 25% → 50%, cousins 12.5% → 25%) and missed obligate carriers (parents of a child with a recessive condition must be carriers). A deterministic tool fixed both.
- **Small evals hide rare failures.** A 10-family test showed 0–2 safety issues; 300 families revealed dozens (letters with diagnosis language, testing recommended for deceased relatives).
- **Validate every component independently.** The inheritance tool was checked against the answer key using a *different* method (tree structure vs relationship lookup tables). They disagreed on 8 of 4,309 relatives, which exposed a real bug: the tool let an unaffected uncle pass an X-linked variant to his daughters. After the fix: **0 disagreements**.
- **An over-strict checker is as harmful as a lenient one.** My first check on the generated histories flagged 100 of 182 as wrong, mostly because "in her *late* sixties" was read as "*the late*". Measuring the checker's false-alarm rate before trusting it became a habit.
- **The data generator had bugs too.** Gemini faithfully described a living 120-year-old grandfather because my age rules let ages stack up. Data quality checks caught it.

## Limitations and next steps

- Synthetic families and simplified genetics (no reduced penetrance, new mutations or prior test results).
- **Deceased relatives:** both systems occasionally read a death as alive. A text-vs-tree death check with a safety override has been added and is being evaluated (multi-agent v2).
- **Letter evaluation:** add an independent LLM-as-judge with a rubric (clarity, kindness, accuracy, safety), plus human spot-checks.
- Test other models and compare cost vs accuracy.
- English-only histories; Tamil and Hindi histories would be a natural extension.

## Run it yourself

```bash
python -m venv .venv
.venv\Scripts\activate            # Windows  (Mac/Linux: source .venv/bin/activate)
pip install -r requirements.txt
# add GOOGLE_API_KEY=... to a .env file (free key from aistudio.google.com)

python generate_families.py       # 300 families + answer key
python inheritance_tool.py        # self-test: tool vs answer key
python write_histories.py         # free-text histories (Gemini)
python baseline.py                # single-prompt baseline
python multi_agent.py             # multi-agent system
python evaluate.py baseline
python evaluate.py multi_agent
python analyze_errors.py multi_agent
python draw_family.py F007        # draw any family tree
```

## Project structure

| File | What it does |
|---|---|
| `generate_families.py` | Synthetic family trees and the answer key |
| `write_histories.py` | Gemini writes free-text histories, with automatic quality checks |
| `inheritance_tool.py` | Deterministic risk calculator (with self-test) |
| `schemas.py` | Shared output format for all systems |
| `baseline.py` | Single-prompt baseline |
| `multi_agent.py` | LangGraph multi-agent system |
| `evaluate.py` | Scores any system against the answer key |
| `analyze_errors.py` | Breaks down where a system goes wrong |
| `draw_family.py` | Draws a family tree coloured by risk |
| `data/` | Conditions, families, answer key, histories, outputs |
| `results/` | Metrics and error logs |

---

Built by **Thanya Singh**, B.Tech AI & Data Science, Sri Venkateswara College of Engineering.