"""Regenerate the README report excerpt and full sample (synthetic, offline).

From a checkout with the optional examples extra installed:
    python3 examples/checkup_preview.py
Only drawing the PNG needs matplotlib; sample_report() uses numpy and scipy.
"""

import re
import sys
import textwrap
from pathlib import Path

from numpy.random import default_rng

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))

from oss_backtest_kit.checkup import checkup  # noqa: E402

SAMPLE_NOTE = ("# Synthetic demo\n\n"
               "Not a trading result. Seed 0 generates 365 daily returns for each of 40 pure-noise "
               "variants; all 40 trials are counted.\n\n"
               "Regenerate this full report and its PNG excerpt offline with "
               "`python3 examples/checkup_preview.py` (PNG needs the optional examples extra).\n\n")


def sample_report():
    """The same input and defaults as the three-line README example in 0.2.0."""
    return checkup(default_rng(0).normal(0, 0.01, (365, 40)), n_trials=40)


def first_sentence(text):
    """The first sentence of a report line, verbatim (the full text is in the Markdown sample)."""
    return re.split(r"(?<=\.) (?=[A-Z])", text, maxsplit=1)[0]


def draw_preview(report, path):
    """Render key report rows verbatim; no numbers or verdicts are hand-copied."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"pass": "#166534", "fail": "#b42318", "caution": "#854d0e"}
    fig = plt.figure(figsize=(11, 5.6), dpi=100, facecolor="white")
    fig.text(.04, .92, "Overfitting checkup", fontsize=23, weight="bold", color="#172b4d")
    fig.text(.96, .93, "Synthetic demo", ha="right", fontsize=14, color="#854d0e")
    fig.text(.04, .84, "Overall: " + report.overall.upper(), fontsize=18, weight="bold",
             color=colors[report.overall])
    fig.text(.30, .845, "%d daily returns | %d trials | best: %s" % (
        report.n_obs, report.n_trials, report.selected), fontsize=12, color="#475569")
    ax = fig.add_axes([.04, .20, .92, .56])
    ax.axis("off")
    metrics = [report.metric(k) for k in ("sharpe", "psr", "dsr", "pbo")]
    rows = [[textwrap.fill(m.label, 28), m.shown, m.verdict.upper(),
             textwrap.fill(first_sentence(m.text), 56)] for m in metrics]
    table = ax.table(cellText=rows, colLabels=["Check", "Value", "Verdict", "What it means"],
                     colWidths=[.27, .09, .10, .54], cellLoc="left", colLoc="left", bbox=[0, 0, 1, 1])
    table.auto_set_font_size(False)
    table.set_fontsize(10)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor("#dce3ed")
        cell.PAD = .045
        cell.set_facecolor("#edf2f7" if row == 0 else "#f8fafc" if row % 2 == 0 else "white")
        if row == 0:
            cell.set_text_props(weight="bold", color="#172b4d")
        elif col == 2:
            cell.set_text_props(weight="bold", color=colors[metrics[row - 1].verdict])
    fig.text(.04, .12, "Report excerpt: PSR and Sharpe describe the winner; DSR counts the tries.",
             fontsize=12, color="#172b4d")
    fig.text(.04, .055, "Not a trading result. This checkup cannot show that a strategy will make money.",
             fontsize=11, color="#475569")
    fig.savefig(path, dpi=100, metadata={"Software": None})
    plt.close(fig)


def main():
    report = sample_report()
    draw_preview(report, HERE / "checkup_preview.png")
    (HERE / "checkup_sample.md").write_text(SAMPLE_NOTE + report.to_markdown(), encoding="ascii")


if __name__ == "__main__":
    main()
