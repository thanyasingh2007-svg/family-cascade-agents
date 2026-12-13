"""
make_charts.py
Draws the baseline vs multi-agent comparison chart for the README.

Run:  python make_charts.py
      python make_charts.py --baseline baseline --system multi_agent

By default it compares results/baseline_matched_to_multi_agent_metrics.json
(the baseline scored on the same families) with results/multi_agent_metrics.json.

Output: results/comparison.png
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt

RESULTS = Path("results")
COLORS = {"Baseline (single prompt)": "#f47230", "Multi-agent system": "#257de0"}
TEXT, MUTED, GRID = "#1a1a1a", "#6b6b6b", "#e6e6e6"


def load(name):
    return json.loads((RESULTS / f"{name}_metrics.json").read_text(encoding="utf-8"))


def panels(m):
    """Three groups with different scales -> three separate panels (never a dual axis)."""
    risk, test, letters, read = (m["2_risk_assessment"], m["3_testing_recommendations"],
                                 m["4_letters"], m["1_reading_the_history"])
    accuracy = {  # higher is better, shown as %
        "Probability correct": risk["probability_correct"] * 100,
        "At-risk F1: X-linked": risk["by_inheritance"]["x_linked_recessive"]["f1"] * 100,
        "At-risk F1: recessive": risk["by_inheritance"]["autosomal_recessive"]["f1"] * 100,
        "At-risk F1: dominant": risk["by_inheritance"]["autosomal_dominant"]["f1"] * 100,
        "Test-now F1": test["test_now"]["f1"] * 100,
    }
    mistakes = {  # lower is better, counts
        "Diagnosis wording in letters": letters["with_diagnosis_language"],
        "Unneeded letters": letters["unneeded_letters"],
        "Patient listed as a relative": read["patient_listed_as_relative"],
        "Testing suggested for deceased": test["test_recommended_for_deceased"],
    }
    grade = {"Letter reading grade": letters["reading_grade_level"]}
    return accuracy, mistakes, grade


def grouped_barh(ax, labels, series, title, fmt, xmax=None):
    n = len(series)
    height = 0.36
    gap = 0.03                                    # surface gap between paired bars
    ys = range(len(labels))
    for i, (name, values) in enumerate(series.items()):
        offset = (i - (n - 1) / 2) * (height + gap)
        y = [yy + offset for yy in ys]
        bars = ax.barh(y, values, height=height, color=COLORS[name], label=name)
        for bar, v in zip(bars, values):          # direct value labels in text ink
            ax.text(bar.get_width() + (xmax or max(values) or 1) * 0.01, bar.get_y() + bar.get_height() / 2,
                    fmt(v), va="center", ha="left", fontsize=9, color=TEXT)
    ax.set_yticks(list(ys), labels, fontsize=10, color=TEXT)
    ax.invert_yaxis()
    ax.set_title(title, loc="left", fontsize=11, color=TEXT, fontweight="bold", pad=8)
    ax.xaxis.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left"):
        ax.spines[side].set_visible(False)
    ax.spines["bottom"].set_color(GRID)
    ax.tick_params(axis="x", colors=MUTED, labelsize=8.5)
    ax.tick_params(axis="y", length=0)
    if xmax:
        ax.set_xlim(0, xmax)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--baseline", default="baseline_matched_to_multi_agent")
    ap.add_argument("--system", default="multi_agent")
    args = ap.parse_args()

    base, multi = load(args.baseline), load(args.system)
    b_panels, m_panels = panels(base), panels(multi)
    names = list(COLORS)

    fig, axes = plt.subplots(3, 1, figsize=(9, 9.2), gridspec_kw={"height_ratios": [5, 4, 1.4]})
    titles = ["Accuracy (%, higher is better)", "Mistakes (count, lower is better)",
              "Letter reading grade (lower is easier to read)"]
    fmts = [lambda v: f"{v:.1f}%", lambda v: f"{int(v)}", lambda v: f"{v:.1f}"]
    xmaxes = [112, None, None]
    for ax, b, m, title, fmt, xmax in zip(axes, b_panels, m_panels, titles, fmts, xmaxes):
        labels = list(b)
        values = {names[0]: [b[k] for k in labels], names[1]: [m[k] for k in labels]}
        if xmax is None:
            xmax = max(max(v) for v in values.values()) * 1.15 or 1
        grouped_barh(ax, labels, values, title, fmt, xmax)
    if xmaxes[0]:
        axes[0].set_xticks([0, 25, 50, 75, 100])

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper left", bbox_to_anchor=(0.01, 0.975), ncol=2,
               frameon=False, fontsize=10, labelcolor=TEXT)
    fig.suptitle(f"Baseline vs multi-agent on the same {multi['families']} synthetic families",
                 x=0.01, y=0.995, ha="left", fontsize=13, fontweight="bold", color=TEXT)
    fig.tight_layout(rect=(0, 0, 1, 0.955), h_pad=2.2)
    out = RESULTS / "comparison.png"
    fig.savefig(out, dpi=200, facecolor="white")
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
