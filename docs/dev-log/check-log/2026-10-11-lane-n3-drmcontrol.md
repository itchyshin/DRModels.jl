# 2026-10-11 — **DRMControl / gradient / hessian / weights** (lane N3; #942 #948 #994 #971 #931)

**By:** Shannon

Julia 1.10.4 (conda-forge), local.
New file `test/test_lane_n3_drmcontrol.jl`: **306/306 pass**.
Full suite via a per-file driver (`test/runtests.jl` order and list, each file in try/catch), 373 test files: **2 files failed on the first full run, 0 remain attributable to this change**.
(1) `test_bootstrap_formula_structured.jl:67` (Poisson phylo bootstrap CI): fails identically on clean `main` (same numbers, -8.925 < -9.120 < -1.048 check), so pre-existing in this environment.
(2) `test_crossed_se_forwarding.jl` (3 fails): caused by an early draft of this change that made `stderror` return NaN for an all-NaN vcov; reverted (the `se = false` contract stays all-`Inf`), file re-run: all pass, together with the 306 new tests.
Edited: `test_comparison.jl` (weights stub assertion -> `nothing`), `test_api_stability.jl` (new exports classified).
Environment caveats: the conda Julia warns CHOLMOD 5.3 linked vs 4.0 built (a sparse Cholesky solve was spot-checked); `Pkg.test()` fails here with "can not merge projects", so the suite was run through `runtests.jl` directly.
Not run: the full suite was not re-run end to end after the `stderror` revert (only the two files above), no Julia 1.12 run, no engine benchmark (q4 engine files untouched).
CI on the first push (run 38152870337): all four Julia 1.10 shards green; Julia 1.13 shard 1/4 failed in this lane's own test (an over-strict estimate comparison for a boundary log-scale parameter at about -8.3, log-likelihood agreed); fixed by comparing identified estimates only, not reproduced locally (no Julia 1.13 here).
After merging main (lane J4, #1058; one conflict in `src/negbinomial.jl`,
resolved by keeping the stable `_nb2_logpmf` with the row weight applied), local re-run on Julia 1.10.4: `test_lane_n3_drmcontrol.jl` 307/307, `test_lane_j4_predict_numerics.jl` 119/119, `test_api_stability.jl` 200/200, `test_comparison.jl` 12/12.
CI on `ad2f8e5` (before the merge): all 8 shards and `ci-ok` green.
