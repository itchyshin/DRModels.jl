# Parity scorecard decisions (DRModels.jl vs drmTMB)

## D1. ph_gaussian_reml: plug-in REML standard errors are kept by design (3 Dec 2026, 3 PM)

Decision (Shinichi, relayed 3 Dec 3 PM): DRModels.jl keeps the plug-in REML standard errors. No default is changed.

Evidence in the scorecard row `ph_gaussian_reml`: the coefficients and the REML logLik agree to 1e-9. The standard errors differ by 0.25 to 0.4% (worst `se:mu:x`, max_rel_diff 0.00392). The ML version of the same model (`ph_gaussian`) has agreeing SEs, so the gap comes only from how the two packages compute SEs under REML.

Status: the row stays FAIL. It is a known, accepted convention difference, not a harness artefact and not a hidden bug. The tolerance is not loosened and the row is not reclassified.
