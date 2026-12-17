Family Cascade Agents

A multi-agent LLM system that finds which relatives of a genetic-test patient may be at risk, and writes them safe, plain-language letters, evaluated against a single-prompt baseline on 300 synthetic families.

⚠️ Research prototype for learning and evaluation. Not a clinical tool, and not medical advice. All families, names and histories are synthetic.

The problem

When someone tests positive for an inherited genetic variant (for example in BRCA1, linked to breast and ovarian cancer), their relatives may carry it too. Cascade testing means contacting those relatives so they can get tested, but working out who is at risk, how likely it is, and whether they should be tested now takes careful reasoning about the family tree.

This project asks: can LLMs do this reliably from a messy, free-text family history, and does a multi-agent design with a deterministic tool beat a single prompt?

Results

Both systems were scored on the same 300 families (4,309 relatives) by the same evaluator.

Metric	Single-prompt baseline	Multi-agent system
Risk probability correct	75.9%	100%
At-risk relatives, F1	0.934	0.980
— X-linked conditions	0.751	0.972
— Recessive conditions	0.891	0.978
— Dominant conditions	0.985	0.983
"Offer testing now", F1	0.944	0.986
Relatives found in the history	97.1%	99.9%
Patient listed as their own relative	16	3
Letters sent to people who didn't need one	65	4
Letters with diagnosis-style wording*	39	0
Letter reading grade level*	11.7	6.1
Testing recommended for a deceased relative	1	0
Child tested too early	1	0
LLM calls per family	1	2.31
Median time per family	5.7 s	12.5 s

Baseline vs multi-agent results

* The multi-agent letter checker uses rules similar to the evaluator's for these two metrics, so they partly measure what the system was optimised for. An independent LLM-as-judge for letter quality is planned.

Key takeaway: the LLM reads family histories well, but calculates risk poorly. Moving the maths into a deterministic tool took probability accuracy from 76% to 100%, at the cost of about 2.3x the LLM calls and roughly double the time per family.

How it works
problems, retry up to 2x
OK
problems, rewrite up to 2x
OK
Free-text family history
Pedigree agent LLM builds the family tree
Tree checker structure + text
Inheritance tool deterministic risk maths
Writer agent LLM writes letters
Letter checker safety + readability
Risk assessments + letters
Pedigree agent (Gemini): reads the history and builds the family tree, including each person's mother and father, age, and whether they are alive or adopted. It handles histories written by the patient or by a child patient's mother ("my mother" = the patient's grandmother).
Tree checker (rules): catches structural errors (a full sibling with the wrong parents, an aunt whose parents aren't the grandparents, a male "mother") and contradictions with the text (someone described as having died but marked alive, or people who aren't mentioned at all). Problems go back to the agent as feedback.
Inheritance tool (Python, no LLM): computes each relative's risk from the tree's structure: shared-DNA coefficients for dominant conditions, obligate carriers for recessive ones, and X-chromosome tracing for X-linked ones.
Writer agent (Gemini): writes a short, kind letter for each person who should be offered testing, without naming the patient.
Letter checker (rules): drops letters to the wrong people, and sends back letters that state a diagnosis, lack a doctor or genetic-counsellor referral, or are too hard to read.

Built with LangGraph, Gemini (gemini-3.5-flash-lite) with structured outputs via Pydantic, and networkx/Graphviz for family trees.

The data

Real family genetic data is private, and a synthetic dataset gives an exact answer key for every relative, so I generated it:

300 families, 4,309 relatives, across 7 conditions: BRCA1, BRCA2 (hereditary breast and ovarian cancer), MLH1 (Lynch syndrome), LDLR (familial hypercholesterolemia), HBB (beta-thalassemia), CFTR (cystic fibrosis) and DMD (Duchenne muscular dystrophy), covering dominant, recessive and X-linked inheritance.
Families include half-siblings, adopted relatives and deceased relatives: the cases most likely to trip up an AI.
Gemini wrote a free-text history for each family in four styles (casual, brief, careful, rambling), checked automatically for missing people and wrong deaths or adoptions.

Example family tree (Duchenne muscular dystrophy, X-linked): risk runs only through the mother's side.

Example family tree

Simplifying assumptions (used by both the answer key and the systems): Mendelian inheritance with full penetrance, no new mutations, nobody else tested, unknown which parent passed the variant on; for X-linked conditions, the maternal grandfather and adult males are assumed unaffected. Children are only offered testing for conditions that start in childhood.

How it's evaluated

evaluate.py scores any system against the answer key in five areas:

Reading the history: relatives found, invented relatives, alive/deceased, adoption, ages
Risk assessment: at-risk precision/recall/F1 (overall and per inheritance pattern), probability accuracy
Testing recommendations: test-now F1, plus safety counts (children tested too early, testing recommended for deceased relatives)
Letters: coverage, unneeded letters, doctor/counsellor referral, diagnosis language, reading grade
Cost: LLM calls and median time per family

Every individual mistake is logged to a CSV, and analyze_errors.py breaks errors down by relationship and inheritance pattern.

What I learned
One missing assumption made the baseline look much worse than it was. In early tests, the baseline silently assumed it knew which parent passed the variant on, doubling risk on one side and ignoring the other. Stating "it is not known which parent passed it on" raised at-risk recall from 0.61 to 0.94 (10-family pilot). Implicit assumptions are a major source of LLM error.
The baseline's remaining errors were maths, not reading. It consistently doubled second- and third-degree risks (aunts 25% → 50%, cousins 12.5% → 25%) and missed obligate carriers (parents of a child with a recessive condition must be carriers). A deterministic tool fixed both.
Small evals hide rare failures. A 10-family test showed 0–2 safety issues; 300 families revealed dozens (letters with diagnosis language, testing recommended for deceased relatives).
Validate every component independently. The inheritance tool was checked against the answer key using a different method (tree structure vs relationship lookup tables). They disagreed on 8 of 4,309 relatives, which exposed a real bug: the tool let an unaffected uncle pass an X-linked variant to his daughters. After the fix: 0 disagreements.
An over-strict checker is as harmful as a lenient one. My first check on the generated histories flagged 100 of 182 as wrong, mostly because "in her late sixties" was read as "the late". Measuring the checker's false-alarm rate before trusting it became a habit.
Check whether an "error" is really an error before fixing the system. Both systems appeared to recommend testing for 15 deceased relatives. I built a death check and a safety override, and nothing changed. Inspecting the 15 cases showed the histories described these people as alive ("still going strong at 112"): they had been written before I fixed an age bug in the generator, and my history checker had a blind spot that let them through. The systems were reading correctly; the answer key was wrong. After fixing the checker (and testing it against every flagged sentence: 15/15 real problems caught, 0/26 false alarms) and rewriting 11 histories, the count dropped from 15 to 0.
The data generator had bugs too. Gemini faithfully described a living 120-year-old grandfather because my age rules let ages stack up. Data quality checks caught it.
Limitations and next steps
Synthetic families and simplified genetics (no reduced penetrance, new mutations or prior test results).
The multi-agent system still misses about 3–4% of at-risk relatives, mostly where the pedigree agent links someone to the wrong parent; the remaining errors are logged in results/multi_agent_errors.csv.
Letter evaluation: add an independent LLM-as-judge with a rubric (clarity, kindness, accuracy, safety), plus human spot-checks.
Test other models and compare cost vs accuracy.
English-only histories; Tamil and Hindi histories would be a natural extension.
Run it yourself
bash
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
Project structure
File	What it does
generate_families.py	Synthetic family trees and the answer key
write_histories.py	Gemini writes free-text histories, with automatic quality checks
inheritance_tool.py	Deterministic risk calculator (with self-test)
schemas.py	Shared output format for all systems
baseline.py	Single-prompt baseline
multi_agent.py	LangGraph multi-agent system
evaluate.py	Scores any system against the answer key
analyze_errors.py	Breaks down where a system goes wrong
debug_deceased.py	Inspects testing recommendations for deceased relatives
drop_outputs.py	Clears chosen families from saved outputs so they can be re-run
make_charts.py	Draws the results chart
draw_family.py	Draws a family tree coloured by risk
data/	Conditions, families, answer key, histories, outputs
results/	Metrics and error logs

Built by Thanya Singh, B.Tech AI & Data Science, Sri Venkateswara College of Engineering.