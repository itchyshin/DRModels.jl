# Prior-table parser test on Julia 1.10

The release-blocking Julia 1.10.14 shard failed while including `src/prior_table.jl` directly from `test/test_prior_table_parser.jl`. That re-evaluated package code in `Main` and attempted to extend the qualified `DRModels.resolve_priors` function without an explicit import. The test now calls the parser and table expander from the already-loaded `DRModels` module, avoiding a second evaluation of production source.

Exact source: DRModels.jl main `592e45cea11efbc40550f541c0d1088df321b957`; changed test patch SHA-256 `2d349ea7d54511d2da008195dbc3281f9baaf60cddb32645042419eac057d188`. Validation archive SHA-256 `7ff4a8c8171b9583d31788f0d72fb1e186083a959533cecb7de0035758a3efb9`; test project SHA-256 `24df19ec1e5273cd8dae6f55eb8a790543bc013a819a2c518a8794fd23cbbf3e`.

On Totoro, Julia 1.10.13, one Julia/BLAS thread, the exact parser test passed 40/40 in 0.1 s. Log: `/home/snakagaw/hsq_work/drmodels-prior-parser-20261202/parser-test-r3.log`, SHA-256 `d380f16b939a9bb9868802b4e9863451787c62e99a6d844ec6fed9dd35d79f85`. Two earlier scratch invocations stopped before tests because the package/test environment was not set up; they are not test outcomes.

This focused test does not clear the release gate. The latest main CI also has separate Julia 1.10 failures: shard 3 reports `invalid redefinition of constant Main.D`, and shard 4 reports a nonconverged bootstrap replicate. Current-head full CI and the manual release-platform job remain required.
