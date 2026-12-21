#!/usr/bin/env bash
# One-command R<->Julia parity scorecard for the drmTMB / DRModels.jl pair.
# Usage:  bash run_scorecard.sh [row_id_regex]        (run from anywhere; resolves its own dir)
# Env (defaults in brackets):
#   DRM_R_REPO   [$HOME/drmTMB]        drmTMB checkout (only used to install drmTMB if not installed)
#   DRM_JL_REPO  [<script>/../../..]   DRModels.jl checkout (Julia --project)
#   JULIA        [julia]               julia binary;  RSCRIPT [Rscript]
#   RLIB         []                    extra R library path holding drmTMB
#   JOBS         [40]                  parallel processes (<= 60)
#   WORK         [./work-<date>]       scratch dir for data + per-row outputs
#   DEPOT        []                    JULIA_DEPOT_PATH override
#   STAMP        [2026-12-03]          date stamp of the output CSV
#   EXPECT_DRMTMB_VERSION []           if set, abort BEFORE any row when the installed drmTMB version differs (20 Dec 2026: a 0.7.0 library
#                                      scored against main 0.9.0 gave 88 false MISSING_IN_R rows and no error)
# Seeds are fixed inside gen_data.R (set.seed(20261203)); each fit is capped at 10 min (TIMEOUT).
set -u
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
STAMP="${STAMP:-2026-12-03}"; JOBS="${JOBS:-40}"; CAP="${CAP:-600}"
DRM_JL_REPO="${DRM_JL_REPO:-$(cd "$HERE/../../.." && pwd)}"; JULIA="${JULIA:-julia}"; RSCRIPT="${RSCRIPT:-Rscript}"
WORK="${WORK:-$HERE/work-$STAMP}"; FILTER="${1:-.}"
[ -n "${RLIB:-}" ] && export R_LIBS="$RLIB${R_LIBS:+:$R_LIBS}"
[ -n "${DEPOT:-}" ] && export JULIA_DEPOT_PATH="$DEPOT"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 JULIA_NUM_THREADS=${JULIA_NUM_THREADS:-4}  # lane edit 2026-12-20: let the caller cap threads
mkdir -p "$WORK/data" "$WORK/out"
# record what is being scored, once per run, and refuse a wrong drmTMB before any row launches
VERS="$WORK/versions.txt"
$RSCRIPT -e 'p <- suppressWarnings(tryCatch(packageDescription("drmTMB"), error = function(e) NA)); if (!is.list(p)) { cat("drmTMB_version=NOT_INSTALLED\n") } else { cat("drmTMB_version=", p$Version, "\n", sep = ""); cat("drmTMB_sha=", if (is.null(p$RemoteSha)) "unknown" else p$RemoteSha, "\n", sep = ""); cat("drmTMB_path=", find.package("drmTMB"), "\n", sep = "") }' > "$VERS" 2>/dev/null
echo "drmjl_sha=$(git -C "$DRM_JL_REPO" rev-parse --short=12 HEAD 2>/dev/null || echo unknown)" >> "$VERS"
GOT="$(sed -n 's/^drmTMB_version=//p' "$VERS")"; echo "scorecard: $(tr '\n' ' ' < "$VERS")" >&2
if [ -n "${EXPECT_DRMTMB_VERSION:-}" ] && [ "$GOT" != "$EXPECT_DRMTMB_VERSION" ]; then
  echo "ABORT: installed drmTMB is '${GOT:-none}', expected '$EXPECT_DRMTMB_VERSION' (check RLIB / R_LIBS)" >&2; exit 2
fi
python3 "$HERE/make_rows.py" "$WORK/rows.tsv" >/dev/null || exit 1
[ -f "$WORK/data/main.csv" ] || (cd "$WORK" && $RSCRIPT "$HERE/gen_data.R" data >/dev/null) || exit 1
rm -f "$WORK"/out/*.rc
# each job: <lang> <row>; writes out/<row>.<lang>.rc (exit code of timeout) -- DONE marker per job
run_job() {
  lang="$1"; id="$2"
  if [ "$lang" = R ]; then timeout "$CAP" $RSCRIPT "$HERE/run_row.R" "$WORK/rows.tsv" "$id" "$WORK/out" "$WORK/data" >"$WORK/out/$id.R.log" 2>&1
  else timeout "$CAP" $JULIA --project="$DRM_JL_REPO" "$HERE/run_row.jl" "$WORK/rows.tsv" "$id" "$WORK/out" "$WORK/data" >"$WORK/out/$id.J.log" 2>&1; fi
  echo $? > "$WORK/out/$id.${lang/J/J}.rc"
}
export -f run_job; export HERE WORK CAP RSCRIPT JULIA DRM_JL_REPO
tail -n +2 "$WORK/rows.tsv" | cut -f1 | grep -E "$FILTER" | while read -r id; do echo "R $id"; echo "J $id"; done \
  | xargs -P "$JOBS" -L1 bash -c 'run_job "$0" "$1"'
python3 "$HERE/compare.py" "$WORK/rows.tsv" "$WORK/out" "$HERE/scorecard-$STAMP.csv" --linked "${LINKED:-$HERE/linked.tsv}"
python3 "$HERE/summarize.py" "$HERE/scorecard-$STAMP.csv" "$HERE/SUMMARY-auto-$STAMP.md" "$STAMP" "$VERS" >/dev/null
# optional: refresh issue links (needs gh): python3 link.py scorecard.csv <dir with jl_issues.json ...> linked.tsv
echo "DONE $(date -u +%FT%TZ)" > "$WORK/DONE"
echo "scorecard: $HERE/scorecard-$STAMP.csv"
