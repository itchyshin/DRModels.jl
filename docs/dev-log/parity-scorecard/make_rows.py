#!/usr/bin/env python3
"""Generate rows.tsv for the drmTMB <-> DRModels.jl parity scorecard (table-driven; edit here, not in the TSV)."""
import re, sys, csv
ROWS = []
COLS = ["row_id","family","feature","kind","data","r_code","jl_code","rule","hint","tol","notes"]

def split_top(s):
    out, depth, cur = [], 0, ""
    for ch in s:
        if ch in "([": depth += 1
        if ch in ")]": depth -= 1
        if ch == "," and depth == 0: out.append(cur.strip()); cur = ""
        else: cur += ch
    if cur.strip(): out.append(cur.strip())
    return out

def jl_formula(rform):
    """R bf() args -> (julia bf() args, extra kwargs) ; strips structured-marker data args into kwargs."""
    kw = []
    def strip(m):
        kw.append({"tree":"tree = tree","K":"K = Kmat","A":"A = A","coords":"coords = coords"}[m.group(1)])
        return ""
    s = re.sub(r",\s*(tree|K|A|coords)\s*=\s*\w+", strip, rform)
    s = re.sub(r"meta_V\(V\s*=\s*(\w+)\)", r"meta_V(\1)", s)
    parts = split_top(s); outp = []
    for p in parts:
        if "~" in p: outp.append("@formula(" + p + ")")
        else: outp.append(p)
    return ", ".join(outp), sorted(set(kw))

def add(rid, fam, feat, data, r, j, kind="fit", rule="exact", hint="", tol="", notes=""):
    ROWS.append(dict(row_id=rid, family=fam, feature=feat, kind=kind, data=data, r_code=r, jl_code=j,
                     rule=rule, hint=hint, tol=tol, notes=notes))

RFAM = dict(gaussian="gaussian()", student="student()", skew="skew_normal()", lognormal="lognormal()", gamma='Gamma(link = "log")',
            tweedie="tweedie()", poisson="poisson()", nbinom2="nbinom2()", tnb="truncated_nbinom2()", beta="beta_family()",
            zob="zero_one_beta()", binomial="binomial()", bb="beta_binomial()", ord="cumulative_logit()")
JFAM = dict(gaussian="Gaussian()", student="Student()", skew="SkewNormal()", lognormal="LogNormal()", gamma="Gamma()",
            tweedie="Tweedie()", poisson="Poisson()", nbinom2="NegBinomial2()", tnb="TruncatedNegBinomial2()", beta="Beta()",
            zob="ZeroOneBeta()", binomial="Binomial()", bb="BetaBinomial()", ord="CumulativeLogit()", tpois="TruncatedPoisson()")

def fit(rid, fam, feat, data, rform, famkey, rule="exact", rfam=None, jfam=None, rkw="", jkw="", hint="", notes="", marginal=False, rcode=None, jcode=None, tol=""):
    jf, kw = jl_formula(rform)
    if marginal: kw = kw + ["marginal = :Laplace"]
    kws = ", ".join(["data = d"] + kw + ([jkw] if jkw else []))
    r = rcode or f"fit <- drmTMB(bf({rform}), family = {rfam or RFAM[famkey]}, data = d{', ' + rkw if rkw else ''})"
    j = jcode or f"fit = drm(bf({jf}), {jfam or JFAM[famkey]}; {kws})"
    add(rid, fam, feat, data, r, j, "fit", rule, hint, tol, notes)

def feat(rid, fam, feat_, data, r, j, rule="exact", hint="", tol="", notes=""):
    add(rid, fam, feat_, data, r, j, "feature", rule, hint, tol, notes)

import os
HERE = os.path.dirname(os.path.abspath(__file__))
exec(open(os.path.join(HERE, "rows_def.py")).read())

if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "rows.tsv"
    ids = [r["row_id"] for r in ROWS]; assert len(ids) == len(set(ids)), [i for i in ids if ids.count(i) > 1]
    with open(out, "w", newline="") as fh:
        fh.write("\t".join(COLS) + "\n")
        for r in ROWS: fh.write("\t".join(str(r[c]).replace("\t", " ").replace("\n", " ") for c in COLS) + "\n")
    print(len(ROWS), "rows ->", out)
