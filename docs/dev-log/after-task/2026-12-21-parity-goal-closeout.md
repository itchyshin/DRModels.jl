# Parity goal close-out, 21 Dec 2026 (Claude lane, numeric and fit parity)

Goal: DRModels.jl at or above 97.7% PASS among rows where both sides ran, on current main, every red row fixed, owned by an open PR, or accepted with a stated cause.

## Result
On current origin/main (665167503) against drmTMB 0.9.0, through the patched scorecard script: 421 of 425 compared rows PASS (99.06%). The 6 bridge rows run only with Julia's libunwind preloaded (they pass). Not run: full test suite, cross-OS, Julia 1.10 versus 1.13, Codex or Rose review.

## Red and gap rows, with owner
| row | status | owner or cause |
|---|---|---|
| biv_student | FAIL | documented skip, no owner PR |
| sp_nbinom2 | FAIL | #1715 (Cursor), linked #1685, #1511 |
| ft_confint_bootstrap | FAIL | #1822 and #1714 |
| bx_biv_phylo_q2_s2 | FAIL | #1826 (Codex); fails on main and on #1835 alike |
| re_gaussian_mu_sigma_re | KNOWN_GAP (proposed) | boundary SD; sim shows neither side's SE is reliable at a zero boundary; #1408 sets flagged SEs to NaN |
| ph_gaussian_reml, ft_make_mesh, ft_coevolution, bx_biv_phylo_q4, bx_coevolution_cor | KNOWN_GAP | earlier accepted causes (SE convention, no mesh helper, flat q4 ridge) |
| 9 MISSING_IN_JULIA rows (plots, fitted_distribution, objective_at, provenance, resolve_priors, biv gaussian re corr) | API | Codex API lane |
Caveat: bx_biv_phylo_q2 moves PASS to FAIL (SE diff 9.7e-5 to 1.2e-4 vs 1e-4) if #1835 merges; logLik unchanged to 1e-10.

## What was built (all draft, none merged)
- #1832 Gaussian REML overflow guard (plus rank-deficiency error, review fixes pushed).
- #1833 bivariate REML overflow guard.
- #1834 closed-form logdet P, location-only (1.7 to 2x).
- #1835 closed-form logdet P, coevolution q2 (objective 1.4 to 1.6x; fits 1.4 to 2.7x in 7 of 8 cells).
- Comment on #1689 offering the scorecard version guard and MISSING_IN_R warning (tested: abort exit 2, full run 6 min at 48 jobs).

## Open leads
- #1832 and #1833 reviewer mutants were lost to a Totoro ssh outage; not rerun.
- Old build returns loglik = -Inf with converged = true at caterpillar 1600 REML: possible pre-existing bug on main, no issue filed.
- MISSING_IN_R warning fires on any run with 18 or more such rows (its baseline is the previous summary in the folder).
- bx_coevolution_vc: no restart or profile run.
- #1834 has no polytomy test case.
