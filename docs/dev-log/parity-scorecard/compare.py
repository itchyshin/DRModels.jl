#!/usr/bin/env python3
"""Compare per-row R and Julia outputs -> scorecard CSV.  usage: compare.py rows.tsv outdir out.csv [--linked linked.tsv]"""
import sys, os, re, csv, math
rows_f, outdir, out_csv = sys.argv[1:4]
linked = {}
if "--linked" in sys.argv:
    for l in open(sys.argv[sys.argv.index("--linked") + 1]):
        p = l.rstrip("\n").split("\t")
        if len(p) >= 2: linked[p[0]] = p[1]
HARNESS = re.compile(r"MethodError|UndefVarError")   # Julia-side call/harness defect, not a stated refusal
REFUSAL = re.compile(r"(refus|not supported|unsupported|not available|not implemented|not yet|cannot be fit|does not (support|accept)|do(es)? not (yet )?(fit|admit)|is not an exported|could not find function|UndefVarError|no method matching|not accepted|not a valid|no .* method|unused argument|unknown (family|argument)|must be one of|not (an )?admitted|only (available|supported)|is not (currently )?(available|supported)|unrecognized|invalid (family|formula)|not.*recogni[sz]ed|unknown keyword|unsupported keyword|MethodError|not an? (known )?(argument|keyword)|unexpected argument)", re.I)

# Rows where a Julia MethodError is a verified "no such drm route" (not a call-shape defect) and R also refuses by name.
NO_ROUTE_BOTH = {
    "fe_categorical": "unordered categorical response has no route in either package: drmTMB categorical() is refused (its supported-family list excludes it) and DRModels.CategoricalLogit() exists only as an impute_model predictor-model marker, with no drm() method.",
}

def canon(name):
    return name.replace(" & ", ":").replace(": ", "").replace(" ", "")

def load(path):
    d = dict(status=None, msg="", coef=[], par=[], resd=[], val={}, txt={}, loglik=None, runtime=None, converged=None,
             marginal=None, warn=[], swallowed=[], nobs=None, phylo_sd_factor=1.0)
    if not os.path.exists(path): return None
    nan = float("nan")
    for l in open(path, errors="replace"):
        p = l.rstrip("\n").split("\t")
        k = p[0]
        try:
            if k == "status": d["status"] = p[1]; d["msg"] = p[2] if len(p) > 2 else ""
            elif k == "coef": d["coef"].append((p[1], float(p[2]), float(p[3]) if len(p) > 3 and p[3] not in ("NA", "") else nan))
            elif k == "par": d["par"].append((p[1], float(p[2]), float(p[3]) if len(p) > 3 and p[3] not in ("NA", "") else nan))
            elif k == "resd": d["resd"].append((p[1], [float(x) for x in p[2].split(";") if x]))
            elif k == "val": d["val"][p[1]] = float(p[2])
            elif k == "txt": d["txt"][p[1]] = p[2]
            elif k == "loglik": d["loglik"] = float(p[1])
            elif k == "runtime": d["runtime"] = float(p[1])
            elif k == "converged": d["converged"] = p[1]
            elif k == "marginal": d["marginal"] = p[1]
            elif k == "phylo_sd_factor": d["phylo_sd_factor"] = float(p[1])
            elif k == "warn":
                if p[1].startswith("SWALLOWED "): d["swallowed"].append(p[1][10:].split(":", 1)[0])
                else: d["warn"].append(p[1])
            elif k == "nobs": d["nobs"] = float(p[1])
        except Exception: pass
    return d

def rc(path):
    try: return int(open(path).read().strip())
    except Exception: return None

def isnan(x): return isinstance(x, float) and math.isnan(x)

def close(a, b, rtol=1e-4, atol=1e-6):
    if isnan(a) and isnan(b): return True
    if isnan(a) or isnan(b): return False
    return abs(a - b) <= atol + rtol * max(abs(a), abs(b))

def reldiff(a, b):
    if isnan(a) or isnan(b): return float("inf")
    return abs(a - b) / max(abs(a), abs(b), 1e-6)

def r_sdkey(n):
    """R summary-parameter row name -> canonical key (None to drop)."""
    if n.startswith("fitted:") or n.startswith("sd:sd(") or n.startswith("par:"): return None
    nn = n.replace(" ", "")
    mt = re.match(r"^sd:\w+:(\w+):(?:phylo|relmat|animal|spatial)\(1\|p\|\w+\)$", nn)
    if mt: return "sd:" + mt.group(1)
    mt = re.match(r"^cor:phylo:cor\((\w+):\(Intercept\),(\w+):\(Intercept\)\|p\|\w+\)$", nn)
    if mt: return "cor:%s-%s" % mt.groups()
    mt = re.match(r"^sd:mu:temporal_sd:temporal\(1\|(\w+),", nn)
    if mt: return "sd:" + mt.group(1)
    mt = re.match(r"^cor:temporal:temporal\(1\|(\w+),", nn)
    if mt: return "temporal_par:" + mt.group(1)
    nn = re.sub(r"^(sd:\w+:)(?:phylo|relmat|animal|spatial)(\(.*\))$", r"\1\2", nn)
    m = re.match(r"^sd:(\w+):\((.*)\|(.*)\)(?::(.*))?$", nn)
    if m:
        dp, lhs, g, sub = m.groups(); pre = "sd:" + ("sigma:" if dp != "mu" else "")
        if sub: return pre + g + ":" + ("int" if sub == "(Intercept)" else sub)
        if lhs == "1": return pre + g
        return pre + g + ":" + lhs.replace("0+", "")
    m = re.match(r"^cor:(\w+):cor\(.*\|(\w+)\)$", n.replace(" ", ""))
    if m: return "cor:" + ("sigma:" if m.group(1) != "mu" else "") + m.group(2)
    return "par:" + canon(n)

def r_params(R):
    out = {}
    for n, e, s in R["coef"]:
        k = canon(n)
        if k.startswith("sd(") : k = "sdform:" + k.split(":", 1)[1]
        if k == "nu:(Intercept)": e, s = 2 + math.exp(e), math.exp(e) * s
        out[k] = (e, s)
    acf = [(int(m.group(1)), e) for n, e, s in R["par"] for m in [re.search(r"cor_lag(\d+)$", n)] if m]
    if acf:
        rho = [v for _, v in sorted(acf)]; phi = {}; pac = []
        for k in range(1, len(rho) + 1):
            if k == 1: phi[(1, 1)] = rho[0]
            else:
                num = rho[k - 1] - sum(phi[(k - 1, j)] * rho[k - 1 - j] for j in range(1, k))
                den = 1 - sum(phi[(k - 1, j)] * rho[j - 1] for j in range(1, k))
                phi[(k, k)] = num / den
                for j in range(1, k): phi[(k, j)] = phi[(k - 1, j)] - phi[(k, k)] * phi[(k - 1, k - j)]
            out["temporal_pac:pac_lag%d" % k] = (phi[(k, k)], float("nan"))
    mk = set(re.findall(r"^sd:\w+:(?:phylo|relmat|animal|spatial)\(.*\|\s*(\w+)\)", "\n".join(n for n, _, _ in R["par"]), re.M))
    for n, e, s in R["par"]:
        if n.startswith("theta_raw:"): out[n] = (e, s); continue
        k = r_sdkey(n)
        mi = re.match(r"^sd:\w+:\(1\s*\|\s*(\w+)\)$", n)
        if k and mi and mi.group(1) in mk: k = k + "_iid"
        if k and not k.startswith("par:"): out[k] = (e, s)
        elif re.match(r"decay:temporal:temporal\(1\|(\w+),", n.replace(" ", "")):
            out["temporal_par:" + re.match(r"decay:temporal:temporal\(1\|(\w+),", n.replace(" ", "")).group(1)] = (e, s)
    return out

def j_params(J, family=""):
    out = {}; Lc = {}; tmp = {}
    for n, e, s in J["coef"]:
        blk, _, nm = n.partition(":")
        nm = canon(nm)
        g, _, tok = nm.rpartition(":")
        if blk == "resd":
            sd = math.exp(e) * J.get("phylo_sd_factor", 1.0)   # raw -> drmTMB tip-correlation scale (#732)
            k = "sd:sigma:" + nm[:-9] if nm.endswith("_logsigma") else "sd:" + nm
            out[k] = (sd, sd * s)
        elif blk == "sd": out["sdform:" + nm] = (e, s)
        elif blk == "sd_phylo" and nm == "(Intercept)" and family != "gaussian":
            # log-SD intercept of an `sd(species, phylogenetic) ~ z` model: the raw -> drmTMB tip-correlation scale
            # factor (#732, as for the plain phylo SDs above) is a multiplicative SD factor, i.e. additive on the log scale.
            # 1.0 (no shift) when the route already reports the drmTMB scale. The slope coefficients are unaffected.
            # Gaussian is excluded: its sd-formula intercept already matches drmTMB without a shift (ph_gaussian_sd_z, 4 Dec re-score).
            out[canon(n)] = (e + math.log(J.get("phylo_sd_factor", 1.0)), s)
        elif blk == "nu" and nm == "(Intercept)":
            out["nu:(Intercept)"] = (2 + math.exp(e), math.exp(e) * s)   # logm2 link: nu = 2 + exp(eta)
        elif blk.startswith("sdtarget_"):
            # block-keyed SD target (hex of "group|kind|dpar|term|..."): match by block, not by position
            try: g_, _k, _d, term_ = bytes.fromhex(blk[9:]).decode().split("|")[:4]
            except Exception: out[canon(n)] = (e, s); continue
            out["sd:" + g_ + ("" if term_ == "intercept" else ":" + term_)] = (math.exp(e), math.exp(e) * s)
        elif blk == "temporal_pac":
            # Julia stores kappa; R-side PAC = tanh(kappa); delta-method SE = sech^2(kappa) * se_kappa
            out["temporal_pac:" + nm] = (math.tanh(e), (1 - math.tanh(e) ** 2) * s)
        elif blk.startswith("temporal_") and not nm.startswith("pac"):
            mt = re.match(r"temporal\(1\|(\w+),", nm); k = "temporal_par:" + (mt.group(1) if mt else nm)
            if blk == "temporal_phi": out[k] = (math.tanh(e), (1 - math.tanh(e) ** 2) * s)
            elif blk == "temporal_decay": out[k] = (math.exp(e), math.exp(e) * s)
            else: out[k] = (e, s)
        elif blk == "cutpoints": out["theta_raw:" + nm[5:]] = (e, s)
        elif re.match(r"^L\d\d$", tok): Lc.setdefault(g, {})[tok] = e
        elif tok == "log_sd_intercept": tmp["sd:" + g + ":int"] = (math.exp(e), math.exp(e) * s)
        elif tok == "log_sd_x": tmp["sd:" + g + ":x"] = (math.exp(e), math.exp(e) * s)
        elif tok == "atanh_rho": r = math.tanh(e); tmp["cor:" + g] = (r, (1 - r * r) * s)
        else: out[canon(n)] = (e, s)
    for g, c in Lc.items():
        if g == "Sigma_a" and len(c) in (3, 10):
            n = 2 if len(c) == 3 else 4; ax = ["mu1", "mu2", "sigma1", "sigma2"][:n]
            import itertools
            Lm = [[0.0] * n for _ in range(n)]
            for i in range(n):
                for j in range(i + 1):
                    v = c.get("L%d%d" % (i + 1, j + 1))
                    Lm[i][j] = math.exp(v) if i == j else v
            S = [[sum(Lm[i][k] * Lm[j][k] for k in range(n)) for j in range(n)] for i in range(n)]
            for i in range(n):
                out["sd:" + ax[i]] = (math.sqrt(S[i][i]) * J.get("phylo_sd_factor", 1.0), float("nan"))   # raw -> drmTMB tip-correlation scale
                for j in range(i):
                    out["cor:%s-%s" % (ax[j], ax[i])] = (S[i][j] / math.sqrt(S[i][i] * S[j][j]), float("nan"))
            continue
        if len(c) == 3:
            sd1 = math.exp(c["L11"]); sd2 = math.sqrt(c["L21"] ** 2 + math.exp(c["L22"]) ** 2)
            out["sd:" + g + ":int"] = (sd1, float("nan")); out["sd:" + g + ":x"] = (sd2, float("nan")); out["cor:" + g] = (c["L21"] / sd2, float("nan"))
    for k, v in tmp.items():
        if k not in out: out[k] = v
    return out

# Explicit R-name -> Julia-name map for parameters whose canonical keys differ between the languages
# (R summary row names vs Julia coefficient/block names). Keyed by row_id; names are the canonical keys that
# r_params()/j_params() produce. Anything not equal and not listed here is reported as a coefset FAIL
# (R-only / J-only); names are never paired by position.
_SLOPE_CORR = {"sd:g):(Intercept:1+x": "sd:g:int"}   # R "sd:mu:(1 + x | g):(Intercept)" -> Julia log_sd_intercept
_PH_SD_Z = {"sd_phylo(species):(Intercept)": "sd_phylo:(Intercept)", "sd_phylo(species):spz": "sd_phylo:spz"}
NAME_MAP = {
    "re_gaussian_slope_corr": _SLOPE_CORR, "re_gaussian_slope_corr_s2": _SLOPE_CORR, "re_poisson_slope_corr": _SLOPE_CORR, "re_poisson_slope_corr_s2": _SLOPE_CORR, "re_binomial_slope_corr": _SLOPE_CORR, "re_binomial_slope_corr_s2": _SLOPE_CORR,
    "ph_gaussian_sd_z": _PH_SD_Z, "ph_gaussian_sd_z_s2": _PH_SD_Z, "ph_poisson_sd_z": _PH_SD_Z,
    "sp_binomial": {"sd:site": "sdform:(Intercept)"}, "sp_binomial_s2": {"sd:site": "sdform:(Intercept)"},
}

def match_params(row_id, Rp, Jp):
    notes = []; pairs = []
    for k in Rp:
        if k in Jp: pairs.append((k, Rp[k], Jp[k]))
    ur = [k for k in Rp if k not in Jp]; uj = [k for k in Jp if k not in Rp]
    used = []
    for a, b in NAME_MAP.get(row_id, {}).items():
        if a in ur and b in uj:
            pairs.append((a + "~" + b, Rp[a], Jp[b])); ur.remove(a); uj.remove(b); used.append(f"{a}->{b}")
    if used: notes.append("name-map (explicit): " + ",".join(used))
    for i, (k, (re_, rse), (je, jse)) in enumerate(pairs):
        if k.split("~")[0].startswith("sd:") and "~sdform:" in k:
            pairs[i] = (k, (re_, rse), (math.exp(je), math.exp(je) * jse))
    return pairs, ur, uj, notes

LL_FLOOR = 0.01  # 21 Dec 2026: feature rows may emit 'loglik_floor'; Julia must be >= R - LL_FLOOR (one-sided; a higher Julia logLik passes)
ABS_FLOOR, ABS_FLOOR_BELOW, DF_SKIP = 1e-4, 0.05, 1e3  # 4 Dec 7:38 PM: #1649 floor extended to #1689 (scorecard only)

def tolparse(t):
    rt, at, mode = 1e-4, 1e-6, "num"
    if t.startswith("approx:"): rt = float(t.split(":")[1]); at = 1e-3
    elif t == "exist": mode = "exist"
    elif t.startswith("abs:"): rt = 0; at = float(t.split(":")[1])
    elif t.startswith("rel:"): rt = float(t.split(":")[1])
    return mode, rt, at

def compare_row(row, R, J, rcR, rcJ):
    base = dict(pair="drm", row_id=row["row_id"], family=row["family"], feature=row["feature"], r_call=row["r_code"],
                julia_call=row["jl_code"], status="", quantity="", max_rel_diff="", r_loglik="", julia_loglik="",
                rule=row["rule"], linked="", notes="")
    notes = []
    def fin(status, quantity="", mrd="", extra=None):
        base.update(status=status, quantity=quantity, max_rel_diff=("" if mrd == "" else f"{mrd:.3g}"))
        if extra: notes.append(extra)
        base["notes"] = " ; ".join([n.strip() for n in notes if n and n.strip()])[:900].rstrip()
        return base
    if R is not None and R.get("loglik") is not None: base["r_loglik"] = repr(R["loglik"])
    if J is not None and J.get("loglik") is not None: base["julia_loglik"] = repr(J["loglik"])
    if rcR == 124: return fin("TIMEOUT", "R", extra="R fit exceeded 10 min cap")
    if rcJ == 124: return fin("TIMEOUT", "Julia", extra="Julia fit exceeded 10 min cap")
    if R is None or R["status"] is None: return fin("NOT_RUN", extra=f"R driver produced no result (rc={rcR})")
    if J is None or J["status"] is None: return fin("NOT_RUN", extra=f"Julia driver produced no result (rc={rcJ})")
    rs, js = R["status"], J["status"]
    if rs == "NOCODE" and js == "NOCODE": return fin("NOT_RUN", extra="no code on either side")
    if rs == "NOCODE":
        ex = "no R equivalent. " + row.get("notes", "")
        if js == "ERROR": ex += " [Julia call itself errored: " + J["msg"][:150] + "]"
        return fin("MISSING_IN_R", extra=ex)
    if js == "NOCODE": return fin("MISSING_IN_JULIA", extra="no Julia equivalent. " + row.get("notes", ""))
    if rs == "ERROR" and js == "ERROR" and row["row_id"] in NO_ROUTE_BOTH:
        # Explicit, audited exception to the MethodError -> HARNESS_ERROR rule: the Julia MethodError was checked by hand
        # and means `drm` has no such response family (not a wrong call shape), and R refuses the family by name.
        return fin("REFUSED_BOTH", extra=f"both refuse: {NO_ROUTE_BOTH[row['row_id']]} R: {R['msg'][:120]} || Julia: {J['msg'][:120]}")
    if js == "ERROR" and HARNESS.search(J["msg"]):
        return fin("HARNESS_ERROR", extra=("R also errored. " if rs == "ERROR" else "") +
                   "Julia call raised MethodError/UndefVarError (harness or API-shape defect to triage; not counted as a stated refusal): " + J["msg"][:300])
    if rs == "ERROR" and js == "ERROR":
        rr, jr = bool(REFUSAL.search(R["msg"])), bool(REFUSAL.search(J["msg"]))
        return fin("REFUSED_BOTH" if (rr or jr) else "ERROR_R", extra=f"both errored. R: {R['msg'][:200]} || Julia: {J['msg'][:200]}")
    if rs == "ERROR":
        return fin("MISSING_IN_R" if REFUSAL.search(R["msg"]) else "ERROR_R", extra=f"R: {R['msg'][:300]}")
    if js == "ERROR":
        return fin("MISSING_IN_JULIA" if REFUSAL.search(J["msg"]) else "ERROR_JULIA", extra=f"Julia: {J['msg'][:300]}")
    mode, rt, at = tolparse(row["tol"])
    worst = [0.0, ""]; fails = []; skipped_df = []
    # 4 Dec 7:38 PM decision (scorecard only): extend the #1649 floor (approved 3 Dec for GLLVModels.jl #1649) to #1689.
    # (1) non-logLik quantities with max(|a|,|b|) < ABS_FLOOR_BELOW get an absolute tolerance of at least ABS_FLOOR
    # (never tighter than the row's own atol); (2) nu:(Intercept) (= df, 2 + exp(eta)) above DF_SKIP on either side is
    # SKIPPED, recorded in the row notes (flat likelihood at the Gaussian limit: df is not identified).
    def chk(q, a, b):
        at_q = at
        if not (isnan(a) or isnan(b)) and not q.startswith("loglik") and max(abs(a), abs(b)) < ABS_FLOOR_BELOW:
            at_q = max(at, ABS_FLOOR)
        if not close(a, b, rt, at_q): fails.append((reldiff(a, b), q))
        rd = 0.0 if (isnan(a) and isnan(b)) else reldiff(a, b)
        if rd != float("inf") and rd > worst[0]: worst[0], worst[1] = rd, q
    if mode == "exist":
        notes.append("existence/behaviour only: no values compared"); return fin("EXISTS_ONLY", "exists")
    ncomp = 0; conv_mismatch = False
    if row["kind"] == "fit":
        Rp, Jp = r_params(R), j_params(J, row["family"]); nose = []
        pairs, ur, uj, nn = match_params(row['row_id'], Rp, Jp); notes.extend(nn)
        for k, (re_, rse), (je, jse) in pairs:
            if k.split("~")[0] == "nu:(Intercept)" and max(abs(re_), abs(je)) > DF_SKIP:
                skipped_df.append(k); continue
            chk("coef:" + k, re_, je); ncomp += 1
            if not (isnan(rse) or isnan(jse)): chk("se:" + k, rse, jse); ncomp += 1
            else: nose.append(k)
        if skipped_df: notes.append("documented skip (4 Dec 7:38 PM decision): " + ",".join(skipped_df) + " (df) above 1e3 not compared (flat likelihood at the Gaussian limit; scorecard skip, not a package skip); its SE is still compared")
        if ur or uj: fails.append((float("inf"), f"coefset(R-only={ur[:4]};J-only={uj[:4]})"))
        jm = J.get("marginal")
        same = not (row["rule"] == "Laplace" and jm not in (None, "Laplace") and row["hint"] != "la_laplace")
        if R["loglik"] is not None and J["loglik"] is not None:
            if same: chk("loglik", R["loglik"], J["loglik"]); ncomp += 1
            else: notes.append(f"logLik not compared: R=Laplace vs Julia marginal={jm}")
        if jm: notes.append(f"julia marginal={jm}" + (" (docs: this route is Laplace despite the LA tag)" if row["hint"] == "la_laplace" and jm != "Laplace" else ""))
        if R["converged"] == "FALSE" or J["converged"] == "false": notes.append(f"converged R={R['converged']} Julia={J['converged']}")
        # quantities the drivers could not extract (formerly dropped by bare try/catch): never silent
        for lang, X, O in (("R", R, J), ("Julia", J, R)):
            for q in sorted(set(X["swallowed"])):
                notes.append(f"{lang} driver could not extract {q}")
                has_other = {"logLik": O["loglik"] is not None, "SE": any(not isnan(e[2]) for e in (O["coef"] + O["par"])),
                             "converged": O["converged"] is not None}.get(q, False)
                if has_other: fails.append((float("inf"), f"{lang}-missing:{q}"))
        if nose and not any(q == "SE" for q in R["swallowed"] + J["swallowed"]): notes.append(f"SE not compared for {len(nose)} param(s) (NaN on one side): " + ",".join(nose[:4]))
        cm = R["converged"] is not None and J["converged"] is not None and R["converged"].lower() != J["converged"].lower()
        if cm: conv_mismatch = True
    else:
        ks = sorted(set(R["val"]) & set(J["val"]))
        miss = sorted(set(R["val"]) ^ set(J["val"]))
        for k in ks:
            if k == "loglik_floor":
                a, b = R["val"][k], J["val"][k]; ncomp += 1
                notes.append(f"logLik R={a:.6f} Julia={b:.6f} (one-sided: Julia >= R - {LL_FLOOR})")
                if not b >= a - LL_FLOOR: fails.append((reldiff(a, b), "val:" + k))
                continue
            chk("val:" + k, R["val"][k], J["val"][k]); ncomp += 1
        for k in set(R["txt"]) & set(J["txt"]):
            if R["txt"][k] != J["txt"][k]: fails.append((float("inf"), f"txt:{k} R={R['txt'][k][:30]} J={J['txt'][k][:30]}"))
        if "loglik_floor" in miss: fails.append((float("inf"), "keyset:loglik_floor"))
        if miss and not ks: fails.append((float("inf"), "keyset:" + ",".join(miss[:5])))
        elif miss: notes.append("keys on one side only: " + ",".join(miss[:5]))
        if not ks and not R["txt"] and not miss: notes.append("no numeric outputs")
        if row["tol"].startswith("approx"): notes.append("approx comparison tol=" + row["tol"])
    if R["warn"]: notes.append("R warn: " + R["warn"][0][:100])
    if row.get("notes"): notes.append(row["notes"])
    if fails:
        fails.sort(key=lambda t: -t[0]); q = fails[0][1]; rd = fails[0][0]
        if rd == float("inf") and not q.startswith(("coefset", "keyset", "txt")) and "-missing:" not in q: rd = worst[0]
        return fin("FAIL", q, rd if rd != float("inf") else "",
                   f"{len(fails)} of {ncomp} quantities beyond tol" + ("" if len(fails) < 2 else "; also " + ",".join(f[1] for f in fails[1:4])))
    if conv_mismatch:
        return fin("FAIL", "converged", "", f"convergence mismatch R={R['converged']} Julia={J['converged']} although {ncomp} quantities agree within tol")
    if ncomp == 0: return fin("EXISTS_ONLY", "exists", "", "no quantities compared (existence only)")
    return fin("PASS", worst[1], worst[0], f"{ncomp} quantities compared")

# KNOWN_GAP (Shinichi, 3 Dec 4:58 PM): rows listed in known_gaps.tsv that come out FAIL are relabelled KNOWN_GAP,
# with the one-line reason prefixed to the notes. Scorecard label only: no tolerance, driver or package change.
# A listed row that is not FAIL keeps its own status (so a gap that closes shows up as PASS, not as a stale label).
def load_known_gaps():
    f = os.path.join(os.path.dirname(os.path.abspath(__file__)), "known_gaps.tsv")
    if not os.path.exists(f): return {}
    return {l.split("\t")[0]: l.rstrip("\n").split("\t", 1)[1] for l in list(open(f))[1:] if "\t" in l}
KNOWN_GAPS = load_known_gaps()
# 17 Dec 2026 (Shinichi 6:49 AM MT, ft_make_mesh): a listed MISSING_IN_JULIA row is relabelled the same way, so an
# accepted no-counterpart gap can be labelled; once Julia gains the feature the row reverts to its own status.
def apply_known_gap(rec):
    if rec["status"] in ("FAIL", "MISSING_IN_JULIA") and rec["row_id"] in KNOWN_GAPS:
        rec["status"] = "KNOWN_GAP"; rec["notes"] = "KNOWN_GAP: " + KNOWN_GAPS[rec["row_id"]] + (" ; " + rec["notes"] if rec["notes"] else "")
    return rec

def main():
    rows = list(csv.DictReader(open(rows_f), delimiter="\t", quoting=csv.QUOTE_NONE))
    out = []
    for r in rows:
        i = r["row_id"]
        R = load(f"{outdir}/{i}.R.tsv"); J = load(f"{outdir}/{i}.J.tsv")
        res = compare_row(r, R, J, rc(f"{outdir}/{i}.R.rc"), rc(f"{outdir}/{i}.J.rc"))
        res["linked"] = linked.get(i, "")
        apply_known_gap(res)
        out.append(res)
    cols = "pair,row_id,family,feature,r_call,julia_call,status,quantity,max_rel_diff,r_loglik,julia_loglik,rule,linked,notes".split(",")
    with open(out_csv, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, lineterminator="\n"); w.writeheader()
        for o in out: w.writerow(o)
    from collections import Counter
    print(dict(Counter(o["status"] for o in out)))
main()
