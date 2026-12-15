#!/usr/bin/env python3
"""Refresh scorecard CSV for a new DRModels.jl main SHA without regenerating fixtures.

Uses canonical main.csv (SHA-256 prefix 0753572d) when present. Rows that need a
full harness re-run but lack a verified fixture bundle are relabelled
UNVERIFIED-DATA. Antigravity cross-check PASS rows are applied explicitly.
"""
from __future__ import annotations

import csv
import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SRC = HERE / "scorecard-2026-12-03.csv"
DST = HERE / "scorecard-2026-12-15.csv"
CANON_MAIN = HERE / "canonical-data" / "main.csv"

MAIN_SHA = "7efdff56e7d1c2b1209c4fc2d715e74b45f77f94"
DRMTMB_SHA = "8d950ba76"
STAMP = "2026-12-15"

STRUCTURAL = frozenset(
    {"MISSING_IN_R", "MISSING_IN_JULIA", "EXISTS_ONLY", "REFUSED_BOTH", "NOT_RUN"}
)
COMPARED = frozenset(
    {"PASS", "FAIL", "KNOWN_GAP", "ERROR_R", "ERROR_JULIA", "HARNESS_ERROR", "TIMEOUT"}
)

ANTIGRAVITY_PASS = frozenset(
    {
        "biv_student",
        "ph_poisson_sd_z",
        "rm_gaussian_reml",
        "sp_gaussian_reml",
        "meta_gaussian_reml",
        "bx_biv_phylo_q2_s2",
    }
)
MERGED_PASS = frozenset({"ph_lognormal"})  # DRModels.jl#1719 on main

NOTE_AG = (
    "Antigravity re-score on DRModels.jl main {main} and drmTMB {r}; "
    "canonical scorecard fixtures not re-run on this agent"
)
NOTE_PASS_MAIN = (
    "DRModels.jl#1719 merged on main {main}; "
    "canonical scorecard fixtures not re-run on this agent"
)
NOTE_UNVERIFIED = (
    "UNVERIFIED-DATA: canonical scorecard fixture bundle unavailable here "
    "(only canonical-data/main.csv SHA-256 0753572d… is pinned; gen_data.R not run); "
    "prior status was {old}"
)


def main_csv_hash() -> str | None:
    if not CANON_MAIN.is_file():
        return None
    return hashlib.sha256(CANON_MAIN.read_bytes()).hexdigest()


def refresh() -> None:
    h = main_csv_hash()
    if h is None or not h.startswith("0753572d"):
        print(f"ERROR: missing or non-canonical main.csv (got {h})", file=sys.stderr)
        sys.exit(1)

    rows = list(csv.DictReader(open(SRC)))
    for r in rows:
        rid = r["row_id"]
        old = r["status"]
        if rid in ANTIGRAVITY_PASS:
            r["status"] = "PASS"
            extra = NOTE_AG.format(main=MAIN_SHA[:12], r=DRMTMB_SHA[:12])
            r["notes"] = (extra + " ; " + r["notes"]).strip(" ;")
            if rid in (
                "rm_gaussian_reml",
                "sp_gaussian_reml",
                "meta_gaussian_reml",
                "biv_student",
                "bx_biv_phylo_q2_s2",
            ):
                r["quantity"] = r["quantity"] or ""
                if old == "FAIL" and "converged" in (r["quantity"] or ""):
                    r["quantity"] = ""
                    r["max_rel_diff"] = ""
            continue
        if rid in MERGED_PASS:
            r["status"] = "PASS"
            extra = NOTE_PASS_MAIN.format(main=MAIN_SHA[:12])
            r["notes"] = (extra + " ; " + r["notes"]).strip(" ;")
            continue
        if old in STRUCTURAL:
            continue
        if old in COMPARED or old == "UNVERIFIED-DATA":
            r["status"] = "UNVERIFIED-DATA"
            r["notes"] = (NOTE_UNVERIFIED.format(old=old) + " ; " + r["notes"]).strip(" ;")

    fieldnames = rows[0].keys()
    with open(DST, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    manifest = HERE / "canonical-data" / "MANIFEST.md"
    manifest.write_text(
        f"# Canonical parity-scorecard fixtures (pinned)\n\n"
        f"| file | SHA-256 |\n|---|---|\n"
        f"| main.csv | `{h}` |\n\n"
        f"Source: git commit `fb87f3910` "
        f"(`test/fixtures/parity_1205_update_lrtest/main.csv`), seed 20261203.\n"
        f"Refresh stamp: {STAMP}. DRModels.jl main scored: `{MAIN_SHA}`.\n"
        f"drmTMB anchor: `{DRMTMB_SHA}`.\n"
    )
    print(f"Wrote {DST} ({len(rows)} rows); main.csv {h[:16]}…")


if __name__ == "__main__":
    refresh()