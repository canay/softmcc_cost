"""Compares results.json of analyse.py with the output of the independent second program (independent/recompute.py).

python compare_independent.py <results.json> <recompute.json>
Counts have to be equal, real numbers have to agree to 1e-9. Exit code 1 on any difference.
"""
import json
import sys

A, I = (json.load(open(f, encoding="utf-8")) for f in sys.argv[1:3])
S, bad, done = A["strata"]["all"], [], 0


def same(name, x, y):
    global done
    done += 1
    if x is None or y is None:
        ok = x is y
    elif isinstance(x, bool) or isinstance(y, bool):
        ok = x == y
    else:
        ok = abs(x - y) <= 1e-9
    if not ok:
        bad.append("%s: %r against %r" % (name, x, y))


same("cells", A["cells"], I["cells"])
same("pairs", A["pairs"], I["meta"]["pairs"])
for k, v in I["named"].items():
    n = S["named"]["%.2f" % float(k)]
    same("named " + k, n["coverage"]["count"], v["named"])
    same("contradicted " + k, n["contradicted"]["count"], v["contradicted"])
    same("clearly contradicted " + k, n["clearly_contradicted"]["count"], v["clearly_contradicted"])
h, n = I["H1"], S["named"]["0.05"]
same("H1 pooled share", n["contradicted"]["share"], h["pooled_share"])
same("H1 mean of datasets", n["contradicted"]["mean_of_datasets"], h["mean_dataset_share"])
same("H1 datasets that name", n["datasets_naming"], h["datasets_that_name"])
same("H1 datasets above the limit", n["datasets_over_limit"], h["datasets_above_1_percent"])
same("H1 upper limit", n["datasets_over_limit_upper_95"], h["upper_limit_95_datasets_above_1_percent"])
same("H1 verdict", A["hypotheses"]["H1"]["verdict"] == "met", h["met"])
h, t = I["H2"], S["trend"]
same("H2 datasets", t["datasets"], h["number"])
same("H2 mean", t["mean_difference"], h["mean"])
same("H2 p", t["one_sided_p"], h["test"]["p_zeros_removed_first"] if h["test"]["positive_values"] + h["test"]["negative_values"] >= 5 else None)
same("H2 verdict", A["hypotheses"]["H2"]["verdict"] == "supported", bool(h["supported"]))
for d, v in h["dataset_values"].items():
    same("H2 dataset " + d, A["per_dataset"]["weak_minus_primary"].get(d), v)
h, t = I["H3"], S["class_means"]["profile_clearly_contradicted"]
same("H3 datasets", t["datasets"], h["number"])
same("H3 pairs", t["pairs"], h["pairs"])
same("H3 share between", t["share_between"], h["mean_over_pairs_share_between"])
same("H3 share outside", t["share_outside"], h["mean_over_pairs_share_outside"])
same("H3 mean", t["mean_difference_of_datasets"], h["mean"])
same("H3 p", t["one_sided_p"], h["test"]["p_zeros_removed_first"])
same("H3 verdict", A["hypotheses"]["H3"]["verdict"] == "supported", bool(h["supported"]))
for d, v in h["dataset_values"].items():
    same("H3 dataset " + d, A["per_dataset"]["outside_minus_between"].get(d), v)
for k in ("around_half", "around_prevalence"):
    if "H3_reference" not in I:
        break
    h, t, m = I["H3_reference"][k], S["class_means"][k + "_clearly_contradicted"], S["class_means"][k + "_minus_profile"]
    same(k + " datasets", t["datasets"], h["number"])
    same(k + " share inside", t["share_between"], h["mean_over_pairs_share_inside"])
    same(k + " share outside", t["share_outside"], h["mean_over_pairs_share_outside"])
    same(k + " mean contrast", t["mean_difference_of_datasets"], h["mean_contrast"])
    same(k + " p", t["one_sided_p"], h["p_one_sided"])
    d = h["reference_minus_class_means"]
    same(k + " minus class means", m["mean_difference_of_datasets"], d["mean"])
    same(k + " minus class means, positive", m["positive"], d["positive_values"])
    same(k + " minus class means, negative", m["negative"], d["negative_values"])
    same(k + " minus class means, p", m["two_sided_p"], d["p_two_sided"])
if "datasets_with_at_least_100_named_cells" in I["H1"]:
    same("H1 datasets with 100 named", S["named"]["0.05"]["datasets_with_100_named"], I["H1"]["datasets_with_at_least_100_named_cells"])
h, r = I["R1"], S["rivals"]["0.05"]["skill_difference_nonnegative_between_class_means"]
same("R1 rule", A["hypotheses"]["R1"]["rule"], h["rule_share"])
same("R1 rival", r["contradicted"], h["rival_share"])
same("R1 difference", -r["difference_to_rule"], h["difference_rule_minus_rival"])
same("R1 cut", r["cut"], h["cut"])
same("R1 datasets where the rival is better", r["datasets_rival_better"], h["test"]["positive_values"])
same("R1 datasets where the rival is worse", r["datasets_rival_worse"], h["test"]["negative_values"])
same("R1 p", r["two_sided_p"], h["test"]["p_zeros_removed_first"] if h["test"]["positive_values"] + h["test"]["negative_values"] >= 5 else None)
print("%d numbers compared, %d differ" % (done, len(bad)))
print("\n".join(bad))
sys.exit(bool(bad))
