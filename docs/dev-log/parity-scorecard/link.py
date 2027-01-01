#!/usr/bin/env python3
"""Keyword-match non-PASS scorecard rows to OPEN issues/PRs (JSON lists from `gh issue/pr list --json number,title`).
usage: link.py scorecard.csv issues_dir out_linked.tsv   (issues_dir has jl_issues.json jl_prs.json r_issues.json r_prs.json)
Candidates only: nothing is filed or commented."""
import sys, csv, json, re, os
sc, d, out = sys.argv[1:4]
items = []
for f, tag in [("jl_issues", "DRModels.jl#"), ("jl_prs", "DRModels.jl#"), ("r_issues", "drmTMB#"), ("r_prs", "drmTMB#")]:
    p = os.path.join(d, f + ".json")
    if os.path.exists(p):
        for it in json.load(open(p)): items.append((tag + str(it["number"]), it["title"].lower()))
FAM = {"poisson": r"poisson|\bzip\b|zero-infl", "nbinom2": r"nb2|nbinom|negbin", "beta_family": r"\bbeta\b", "beta_binomial": r"beta.?binom|betabin", "binomial": r"binomial|probit|cloglog",
       "Gamma": r"gamma", "student": r"student", "skew": r"skew", "tweedie": r"tweedie", "lognormal": r"lognormal|log-normal", "zero_one": r"zero.?one|zob|zoi",
       "cumulative": r"cumulative|ordinal", "truncated": r"truncat|hurdle", "biv": r"bivariate|biv_|rho12", "gaussian": r"gaussian"}
FEAT = {"phylo": r"phylo", "relmat": r"relmat|animal|\bk\b matrix", "animal": r"animal|heritab", "spatial": r"spatial|coords", "temporal": r"temporal|ar1|\bou\b|toep",
        "meta": r"meta[_ -]?v|meta-analys", "crossed": r"crossed", "slope": r"slope|corr", "reml": r"reml", "sd(": r"\bsd\(|lss|location.scale.scale|sd-regression",
        "sigma re": r"sigma.*random|scale.axis|sigma ~", "prior": r"prior", "mi(": r"missing|\bmi\(|impute", "bootstrap": r"bootstrap", "profile": r"profile", "confint": r"confint|interval",
        "simulate": r"simulate|simulation", "predict": r"predict", "residual": r"residual", "laplace": r"laplace|marginal|\bla\b|aghq|1677", "icc": r"\bicc\b|repeatab|heritab",
        "quantile": r"quantile", "plot": r"plot|figure|worm|qq", "coevo": r"coevol", "penalty": r"penalty", "fitted": r"fitted", "weights": r"weights", "converge": r"converg|check_drm",
        "AIC": r"\baic|\bbic|aicc|loglik", "vcov": r"vcov|\bse\b|standard error"}
def keys(row):
    t = (row["row_id"] + " " + row["family"] + " " + row["feature"]).lower()
    fam = [k for k, v in FAM.items() if re.search(v, t)]
    ft = [k for k, v in FEAT.items() if re.search(v, t.replace("_", " ")) or k.rstrip("(") in t]
    return fam, ft
res = {}
for r in csv.DictReader(open(sc)):
    if r["status"] == "PASS": continue
    fam, ft = keys(r)
    scored = []
    for ref, title in items:
        s = 0
        for k in fam:
            if re.search(FAM[k], title): s += 1
        for k in ft:
            if re.search(FEAT[k], title): s += 2
        if r["rule"] == "Laplace" and "1677" in title: s += 3
        if re.search(r"parity|drmtmb|r twin|vs r", title): s += 1
        if s >= 3: scored.append((s, ref))
    scored.sort(reverse=True)
    if "DRModels.jl#1677" not in [x[1] for x in scored] and r["rule"] == "Laplace" and "logLik not compared" in r["notes"] and any(ref == "DRModels.jl#1677" for ref, _ in items):
        scored.append((3, "DRModels.jl#1677"))
    if scored: res[r["row_id"]] = ";".join(ref for _, ref in scored[:4])
with open(out, "w") as fh:
    for k, v in res.items(): fh.write(f"{k}\t{v}\n")
print(len(res), "rows linked")
