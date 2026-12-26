"""Writes the supplementary table on costs at a few thresholds from run/exploratory/reported_costs.json.

python table_reported_costs.py --json <json> --out <tex>
"""
import argparse
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--json", type=Path, required=True)
p.add_argument("--out", type=Path, required=True)
a = p.parse_args()
R = json.loads(a.json.read_text(encoding="utf-8"))["m"]
pct = lambda x, n: "--" if n == 0 else "%.1f" % (100 * x / n)  # noqa: E731
rows = []
for m, r in R.items():
    n, b = r["nonnegative"], r["two_best"]
    bound = "--" if m == "0" else "%.4f" % r["largest_gap_of_the_theorem"]
    rows.append(" & ".join([m, bound, "%.4f" % r["width"], "%.1f" % (100 * r["empty_share"]), pct(n["settled"], n["comparisons"]), pct(n["contradicted"], n["settled"]), pct(b["settled"], b["comparisons"]), pct(b["contradicted"], b["settled"]), "%d" % b["panels_with_one"]]) + r" \\")
head = r"""\begin{tabular}{@{}rcccccccr@{}}
\toprule
Reported & \multicolumn{3}{c}{Cost interval} & \multicolumn{2}{c}{All pairs} & \multicolumn{3}{c}{Two best classifiers} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(l){7-9}
costs & Bound & Mean width & Empty (\%) & Settled (\%) & Contrad. (\%) & Settled (\%) & Contrad. (\%) & Panels \\
\midrule"""
a.out.write_text(head + "\n" + "\n".join(rows) + "\n\\bottomrule\n\\end{tabular}\n", encoding="utf-8", newline="\n")
print("\n".join(rows))
