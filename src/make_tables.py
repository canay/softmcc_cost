"""LaTeX tables of the test from the files of analyse.py and simulate.py. Presentation only: every number is copied from results.json, dataset_table.csv or simulation.csv.

python make_tables.py --run <folder with analysis_1600, analysis_400, analysis_full, analysis_without_1053, simulation> --records data_records.json --out <folder>
"""
import argparse
import json
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path

import pandas as pd

RIVAL, MARGIN, PLAIN = "skill_difference_nonnegative_between_class_means", "calibrated_margin", "skill_difference"


def pct(x, d=2):
    """Percentage with halves rounded up."""
    return "--" if x is None else str(Decimal(repr(round(100 * float(x), 9))).quantize(Decimal(1).scaleb(-d), ROUND_HALF_UP))


def count(n):
    s = "%d" % n
    return s if len(s) < 4 else format(n, ",")


def write(f, lines):
    f.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")
    print(f.name, len(lines), "lines")


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--run", type=Path, required=True)
    a.add_argument("--records", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    a = a.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    load = lambda k: json.loads((a.run / k / "results.json").read_text(encoding="utf-8")) if (a.run / k / "results.json").exists() else None  # noqa: E731
    R = {k: load("analysis_" + k) for k in ("1600", "400", "full", "without_1053")}
    main_ = R["1600"]["strata"]["all"]

    # main article: orders by tolerance, with the rivals at the same number of named orders
    rows = ["\\begin{tabular*}{\\linewidth}{@{\\extracolsep{\\fill}}lrrrrrr@{}}", "\\toprule",
            " & \\multicolumn{4}{c}{Orders named by the rule} & \\multicolumn{2}{c}{Contradicted, same number} \\\\", "\\cmidrule(lr){2-5}\\cmidrule(l){6-7}",
            "Tolerance & Named (\\%) & Contradicted (\\%) & Clearly (\\%) & Datasets above 1\\% & Rival (\\%) & Margin (\\%) \\\\", "\\midrule"]
    for rho, n in main_["named"].items():
        r = main_["rivals"][rho]
        rows.append("%s & %s & %s & %s & %d of %d & %s & %s \\\\" % (rho if float(rho) else "0", pct(n["coverage"]["share"], 1), pct(n["contradicted"]["share"]), pct(n["clearly_contradicted"]["share"]), n["datasets_over_limit"], n["datasets_naming"],
                                                                   pct(r[RIVAL]["contradicted"]) if RIVAL in r else "--", pct(r[MARGIN]["contradicted"]) if MARGIN in r else "--"))
    write(a.out / "table_exclusion_test.tex", rows + ["\\bottomrule", "\\end{tabular*}"])

    # supplement: datasets with named and contradicted orders
    rec, d = json.loads(a.records.read_text(encoding="utf-8")), pd.read_csv(a.run / "analysis_1600/dataset_table.csv").set_index("data_id")
    rows = ["\\begin{tabular}{@{}lrrrrrrr@{}}", "\\toprule", " & & & & \\multicolumn{2}{c}{Tolerance 0} & \\multicolumn{2}{c}{Tolerance 0.05} \\\\", "\\cmidrule(lr){5-6}\\cmidrule(l){7-8}",
            "Dataset (OpenML ID) & Rows & Features & Prevalence & Named & Contradicted & Named & Contradicted \\\\", "\\midrule"]
    for k in d.index:
        v = dict(rec[str(k)])
        u = json.loads((a.run / ("units/d%d_s1729/unit.json" % k)).read_text(encoding="utf-8"))   # sizes after exact duplicates were dropped; the blocks are stratified
        v["n"], v["positive_share"] = u["rows_distinct"], sum(u["positives"].values()) / sum(u["sizes"].values())
        rows.append("%s (%d) & %s & %d & %.3f & %s & %s & %s & %s \\\\" % (v["name"].replace("_", "\\_"), k, count(v["n"]), v["p"], v["positive_share"], count(d.at[k, "named_0.00"]), count(d.at[k, "contradicted_0.00"]), count(d.at[k, "named_0.05"]), count(d.at[k, "contradicted_0.05"])))
    rows += ["\\midrule", "All & & & & %s & %s & %s & %s \\\\" % tuple(count(int(d[c].sum())) for c in ("named_0.00", "contradicted_0.00", "named_0.05", "contradicted_0.05")), "\\bottomrule", "\\end{tabular}"]
    write(a.out / "tableS_test_datasets.tex", rows)

    # supplement: strata and sensitivity at tolerance 0.05
    rows = ["\\begin{tabular}{@{}lrrrrrr@{}}", "\\toprule", " & & \\multicolumn{3}{c}{Exclusion rule (\\%)} & \\multicolumn{2}{c}{Contradicted (\\%)} \\\\", "\\cmidrule(lr){3-5}\\cmidrule(l){6-7}", "Setting & Orders & Named & Contradicted & Clearly & Rival & Margin \\\\", "\\midrule"]
    items = [("All pairs, 1,600 rows", main_), ("Pairs with a raw forecast", R["1600"]["strata"]["with_raw"]), ("Pairs of recalibrated forecasts", R["1600"]["strata"]["both_recalibrated"])]
    items += [(label, R[k]["strata"]["all"]) for k, label in (("400", "400 rows"), ("full", "Full report sample"), ("without_1053", "Without jm1 (1053)")) if R[k]]
    for label, s in items:
        n, r = s["named"]["0.05"], s["rivals"]["0.05"]
        rows.append("%s & %s & %s & %s & %s & %s & %s \\\\" % (label, count(n["coverage"]["count"]), pct(n["coverage"]["share"], 1), pct(n["contradicted"]["share"]), pct(n["clearly_contradicted"]["share"]), pct(r[RIVAL]["contradicted"]) if RIVAL in r else "--", pct(r[MARGIN]["contradicted"]) if MARGIN in r else "--"))
    write(a.out / "tableS_test_sensitivity.tex", rows + ["\\bottomrule", "\\end{tabular}"])

    # supplement: strata at every tolerance and in the groups between them
    st = [R["1600"]["strata"][k] for k in ("all", "with_raw", "both_recalibrated")]
    rows = ["\\begin{tabular}{@{}l*{12}{r}@{}}", "\\toprule", " & \\multicolumn{4}{c}{All pairs} & \\multicolumn{4}{c}{Pairs with a raw forecast} & \\multicolumn{4}{c}{Recalibrated pairs} \\\\",
            "\\cmidrule(lr){2-5}\\cmidrule(lr){6-9}\\cmidrule(l){10-13}", "Tolerance" + " & Pairs & Named & Contr. & Clear" * 3 + " \\\\", "\\midrule"]
    for rho in ("0.00", "0.02", "0.05", "0.10"):
        rows.append("Above %s & %s \\\\" % (rho if float(rho) else "0", " & ".join("%s & %s & %s & %s" % (pct(v["named"][rho]["pairs_named_somewhere"], 1), pct(v["named"][rho]["coverage"]["share"], 1), pct(v["named"][rho]["contradicted"]["share"]), pct(v["named"][rho]["clearly_contradicted"]["share"])) for v in st)))
    rows.append("\\midrule")
    for i, label in enumerate(("0 to 0.02", "0.02 to 0.05", "0.05 to 0.10")):
        rows.append("%s & %s \\\\" % (label, " & ".join("-- & %s & %s & %s" % (pct(v["bins"][i]["contradicted"]["of"] / v["named"]["0.00"]["coverage"]["of"], 1), pct(v["bins"][i]["contradicted"]["share"]), pct(v["bins"][i]["clearly_contradicted"]["share"])) for v in st)))
    write(a.out / "tableS_test_strata.tex", rows + ["\\bottomrule", "\\end{tabular}"])

    # supplement: all prespecified rankings at the same numbers of named orders
    rows = ["\\begin{tabular}{@{}lrrrrrrrr@{}}", "\\toprule", " & \\multicolumn{2}{c}{Named by the rule} & \\multicolumn{6}{c}{Contradicted orders} \\\\", "\\cmidrule(lr){2-3}\\cmidrule(l){4-9}",
            "Tolerance & Pairs & Clear orders & Rule & Rival & Rival, all $t$ & Plain & Ratio & Margin \\\\", "\\midrule"]
    for rho, n in main_["named"].items():
        r = main_["rivals"][rho]
        rows.append("%s & %s & %s & %s & %s \\\\" % (rho if float(rho) else "0", pct(n["pairs_named_somewhere"], 1), pct(n["settled_share_of_clearly_ordered"], 1), pct(n["contradicted"]["share"]),
                                                  " & ".join(pct(r[k]["contradicted"]) for k in (RIVAL, "skill_difference_nonnegative", PLAIN, "brier_ratio", MARGIN))))
    write(a.out / "tableS_test_rankings.tex", rows + ["\\bottomrule", "\\end{tabular}"])

    # supplement: estimated calibration errors by family and treatment
    names = (("logistic_l2", "Logistic regression"), ("gaussian_nb", "Gaussian naive Bayes"), ("knn_distance", "Nearest neighbors"), ("random_forest", "Random forest"), ("extra_trees", "Extremely randomized trees"), ("hist_gradient_boosting", "Histogram gradient boosting"))
    rows = ["\\begin{tabular}{@{}lrrrrrr@{}}", "\\toprule", " & \\multicolumn{2}{c}{Raw} & \\multicolumn{2}{c}{Sigmoid} & \\multicolumn{2}{c}{Isotonic} \\\\", "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(l){6-7}", "Model family" + " & Median & At most 0.05 (\\%)" * 3 + " \\\\", "\\midrule"]
    c = R["1600"]["calibration_error"]
    for k, label in names:
        rows.append("%s & %s \\\\" % (label, " & ".join("%.3f & %s" % (c[t + ":" + k]["median"], pct(c[t + ":" + k]["share_up_to_0.05"], 0)) for t in ("raw", "sigmoid", "isotonic"))))
    rows += ["\\midrule", "All & %s \\\\" % " & ".join("%.3f & %s" % (c[t]["median"], pct(c[t]["share_up_to_0.05"], 0)) for t in ("raw", "sigmoid", "isotonic"))]
    write(a.out / "tableS_test_calibration.tex", rows + ["\\bottomrule", "\\end{tabular}"])

    # supplement: thresholds between the class means and reference sets of the same size
    c = main_["class_means"]
    rows = ["\\begin{tabular}{@{}lrrr@{}}", "\\toprule", "Set of thresholds & Inside (\\%) & Outside (\\%) & One-sided $p$ \\\\", "\\midrule"]
    for k, label in (("profile", "Between the class means of the profile"), ("implied", "Between the class means implied by $\\pi$ and $B$"), ("around_half", "Same number, nearest to $1/2$"), ("around_prevalence", "Same number, nearest to $\\pi$")):
        v = c[k + "_clearly_contradicted"]
        rows.append("%s & %s & %s & %s \\\\" % (label, pct(v["share_between"]), pct(v["share_outside"]), "--" if v["one_sided_p"] is None else "$<0.0001$" if v["one_sided_p"] < 1e-4 else "%.4f" % v["one_sided_p"]))
    write(a.out / "tableS_test_thresholds.tex", rows + ["\\bottomrule", "\\end{tabular}"])

    # supplement: simulation
    f = a.run / "simulation/simulation.csv"
    if f.exists():
        s = pd.read_csv(f)
        name = [("true numbers", "True numbers"), ("reported, r = 0", "Reported, $r=0$"), ("reported, tolerance 0.05", "Reported, tolerance 0.05"), ("limits, r = 0", "Limits, $r=0$"), ("limits, true r", "Limits, true $r$")]
        rows = ["\\begin{tabular}{@{}llrrrrrr@{}}", "\\toprule", " & & \\multicolumn{3}{c}{True orders named (\\%)} & \\multicolumn{3}{c}{Panels with a false order (\\%)} \\\\", "\\cmidrule(lr){3-5}\\cmidrule(l){6-8}",
                "Design & Reading & 400 & 1,600 & 6,400 & 400 & 1,600 & 6,400 \\\\", "\\midrule"]
        for i, design in enumerate(("smooth", "adversarial")):
            if i:
                rows.append("\\midrule")
            for k, label in name:
                g = s[(s.design == design) & (s.coupling == "independent") & (s.reading == k)].set_index("report_size")
                rows.append("%s & %s & %s & %s \\\\" % (design.capitalize(), label, " & ".join(pct(g.at[n, "yield"], 1) for n in (400, 1600, 6400)), " & ".join(pct(g.at[n, "panels_with_false"], 1) for n in (400, 1600, 6400))))
        write(a.out / "tableS_test_simulation.tex", rows + ["\\bottomrule", "\\end{tabular}"])


if __name__ == "__main__":
    main()
