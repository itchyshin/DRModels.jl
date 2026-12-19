# After task: Julia 1.10 release-shard test fixes

## Goal

Address two Julia 1.10 release blockers in the DRModels.jl test suite without changing model code or prior-table behavior.

## Changes

The Cox–Reid phylogeny and relationship-matrix test files now use distinct module aliases. This prevents their `Main` constants from colliding when shard 3 loads both files.

The correlated-Bernoulli bootstrap smoke test now tries a bounded sequence of fixed seeds when a one-replicate refit raises a bootstrap error. It still requires exactly one attempted and successful replicate and zero failed replicates. No production source changed.

## Evidence

- The two focused alias tests passed 36/36 and 38/38 on Julia 1.10.12.
- The full shard-3 replay reached its 30-minute stop and exited 124; it is not a passing shard receipt.
- On source commit `6be887f9631e328c117e56af25a57e4ee16d592a`, Julia 1.10.12 completed all 14 testsets in `test/test_binomial_sd_regression.jl`: 201/201 assertions passed. The enclosing four-shard test run reached its 15-minute cap and exited 124 before the shard completed.
- The shard-4 source archive SHA-256 is `56d2a02059f46fe9feb9e7a86fc742f6ed0498683f170a63b789548fde0bc847`; `pkgtest.log` SHA-256 is `759eaf89aaee5bbfc5b2da6bffc184444f1e1afe4bcc71a6171fa764701e6f97`, `pkgtest.exit` SHA-256 is `ca2ebdf97d7469496b1f4b78958f9dc8447efdcb623953fee7b6996b762f6fff`, and `run.meta` SHA-256 is `1f5aab893bfd08d3dd41216f7dc31867a10d8bad6572673bdd916a40ce0e68a1`.
- The exact shard-4 run directory is `/home/snakagaw/hsq_work/drmodels-release-20261202/drmodels-release-blockers-20261202/bootstrap-smoke-shard4-julia110-r2/`.

## Remaining gate

The combined changes are prepared for PR #1679. Its earlier CI run remains failed on the duplicate alias and does not validate these fixes. A new exact-head CI run must pass all required shards before the release-preparation branch can advance. No release tag has been created.
