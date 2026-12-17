# After-task: independent-slope log-SD export (refs #1689)

**Lane.** Noether (location–scale export) with Fisher (vcov / `re_sd` / profile readers). No subagents.

**Decision.** D6 / W16D-12-F1: keep the padded 5-packing inside `_fit_slope_axis_re`, and export only the estimated log-SD for `(0 + x | g)`.

**What changed.**

- `_corr_build_drmfit(...; rk = :slope)` writes `:recov => ["<group>:L11"]` and the free covariance block `[βμ; βψ; logL11]`. `:corr` still exports the Cholesky triple.
- `_fit_corr_locscale` stores the reduced objective on that exported vector.
- `vc` / `re_sd` read a one-coordinate `:L11` block as a scalar SD. Bootstrap boundary checks score that coordinate as a log-SD.

**Evidence.** `test/test_slope_logsd_export.jl` (synthetic packing, bootstrap flag, one Gamma fit) and the updated slope cell in `test/test_corr_locscale_equiv.jl`.

**Rose.** The claim is the export shape, not a new speed or recovery headline. The Gamma fit checks the slope SD against the simulation truth with a wide tolerance; that is a smoke check, not a published recovery number. No drmTMB source was vendored.
