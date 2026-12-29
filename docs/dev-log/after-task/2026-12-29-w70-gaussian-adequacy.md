# Gaussian Q–Q and worm plots at fitted group effects

## 1. Goal

Match the reference distribution and subtitle of the two grouped Gaussian plots in [#2088](https://github.com/itchyshin/DRModels.jl/issues/2088).

## 2. Implemented

With CairoMakie and AlgebraOfGraphics loaded, both calls use the Gaussian quantiles at the fitted group effects. They draw the same ordered residuals. The worm plot subtracts the theoretical quantile at each rank.

```julia
using DRModels, CairoMakie, AlgebraOfGraphics
i = 1:48
g = (i .- 1) .÷ 6 .+ 1
x = ((i .- 1) .% 6 .- 2.5) ./ 3
y = Union{Missing,Float64}[0.5 + 0.8*x[j] + sin(2*g[j]) + 0.3*cos(2*j) for j in i]
y[7] = missing
fit = drm(bf(@formula(y ~ x + (1 | g))), Gaussian();
          data=(; y, x, g=string.(g)), missing=miss_control(response="include"))
qq_plot(fit; rule=:drmtmb, seed=74, nsim=3)
worm_plot(fit; rule=:drmtmb, seed=74, nsim=3)
```

## 3a. Decisions and Rejected Alternatives

The ordinary plot uses marginal residuals for this model. Changing its subtitle alone would misdescribe those points. A Gaussian method in a separate extension selects the conditional reference when requested and sends the resulting table to the existing renderer. The extension loads with the same two optional dependencies. No new package is required.

## 4. Files Touched

- `Project.toml` registers `ext/DRModelsGaussianAdequacyExt/`.
- `test/test_w70_gaussian_adequacy.jl` checks the numbers. `test/makie/test_w70_gaussian_adequacy.jl` checks the figures.
- `test/fixtures/w70_gaussian_adequacy/` contains an R script and one 47-row reference table.
- The news fragment, check-log entry and this report describe #2088.

## 5. Checks Run

The R 4.6.2 replay used a local drmTMB 0.9.0 build. The plotted quantiles and both envelope edges agreed within 2e-15 with the stored results from drmTMB `99bb72f65` (Julia reference commit `aad8ab2ea`). Both missing-response policies gave the same R panel.

Julia 1.13.5 with bounds checking passed 798 checks without graphics, including 50 in the new file and nine in Aqua. With CairoMakie loaded, the same 50 checks and 142 more passed in the new file. The existing figure tests passed all eight checks. The largest absolute difference from the 47 R quantiles was 9.55e-15 under both policies. Both PNGs showed the complete subtitle and the expected reference line.

## 6. Tests of the Tests

Before the change, five calls failed because the renderer rejected `rule`. The largest gap between the native and R quantiles was 0.419. Substituting marginal residuals for the fitted-mode residuals in a scratch copy failed eight checks. A second case puts the missing response before two zero weights and checks all nine remaining ranks.

## 7a. Issue Ledger

Closes #2088 for the grouped Gaussian reproducer. The general treatment of nonfinite quantiles in the data helpers remains with #2037.

## 8. Consistency Audit

A separate review raised two questions about the subtitle. The worm guide now says that the trend should be near zero, since a flat trend can be displaced. The shorter guide fits the default width. Both subtitles retain R’s conditional label and its caution about calibration.

The implementation reuses the fitted-mode residuals, R plotting positions and drawing code. A continuous Gaussian residual has no random jump. With three realizations the lower and upper edges coincide. The tests evaluate the worm cubic at the actual Julia drawing coordinates because R and Julia draw different numbers of points along the curve.

## 9. What Did Not Go Smoothly

The issue described a candidate with an incorrect label. At `8928f7e` the explicit call stopped before it drew a label. A caller could also change the figure type with a second keyword while keeping the original subtitle. Four tests reproduced that mismatch. The explicit rule now rejects the conflicting keyword. The R package also needed the local framework build of R to load its compiled dependencies.

## 10. Known Residuals

The default Julia plots and the separate `qq_data` and `worm_data` methods retain their existing behavior. The new rule applies to the plotting calls with Makie and AlgebraOfGraphics loaded.

## 11. Team Learning

Memory receipt: the DRM.jl routing note, cross-repository guards and the Wave 69 reference check led to separate tests of the label and the plotted values.

Golden Set: checked the branch-drift cases. The baseline and the earlier candidate were checked separately.

## 12. Cross-Product Coverage

Covers the grouped Gaussian example under drop and include, one and three realizations, and a fixed Gaussian fit with missing and zero-weight rows.

Does NOT cover discrete responses, bivariate outcomes, a change to the fit or a full package run.
