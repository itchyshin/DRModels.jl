## 1. Goal

Compare the four Gaussian location and log-scale axes in [#2039](https://github.com/itchyshin/DRModels.jl/issues/2039) with drmTMB on the same tree scale.

## 2. Implemented

For a tree of height 1.26298, Julia estimated the first location variance as 1.57293 per branch unit. On the unit-height scale this becomes 1.98657. R estimated 1.98655.

With DRModels loaded and the fitted model in `fit`, run the following from the checkout root.

```julia
include("tools/DrmTMBCoevolution.jl")
using .DrmTMBCoevolution
rule = DrmTMBScale()
vc = coevolution_vc(fit, rule)
s = coevolution_summary(fit, rule)
r = coevolution_cor(fit, rule)
```

## 3a. Decisions and Rejected Alternatives

The fitted tree supplies the common tip depth h. Dividing the tip covariance by h requires multiplying the among-axis covariance by h to preserve the joint covariance. SDs gain a factor of √h. Correlations stay fixed.

I used a positional rule because the package source and module entry point were reserved. This assumption costs one explicit include. One-argument calls retain their original units. Unequal tip depths require separate factors, so the rule refuses that conversion.

## 4. Files Touched

The reporting methods live in `tools/DrmTMBCoevolution.jl`. The regression file is `test/test_w62_coevolution.jl`. The input table, tree, R generator and reference table are in `test/fixtures/w62_coevolution/`. The remaining files are this report, the check-log fragment and the news item.

## 5. Checks Run

On Julia 1.13.5, `julia --project=. --startup-file=no test/test_w62_coevolution.jl` passed 237 checks. Five neighboring files passed another 182. Fresh negative log likelihoods at matched parameters agreed within 1e-8. Stored log likelihoods differed from R by less than 3e-8.

I reran `generate.R` with drmTMB 0.9.0 and reproduced the reference table byte for byte. The 79 source and package files checked against drmTMB `99bb72f65` matched. The seed-548 inputs come from DRModels.jl `616a371c`.

## 6. Tests of the Tests

The first comparison using the native reports failed 33 checks. The matrix case passed all 63 of its initial checks. Making the multiplier one in a scratch copy of the final implementation caused 46 integration checks to fail. All 72 matrix checks still passed.

## 7a. Issue Ledger

Refs #2039. This branch adds the opt-in methods. A built-in keyword would need the reserved accessor file.

## 8. Consistency Audit

Both covariance triangles, four labelled SDs and variances, six pairs and four cross-block zeros agree across the report formats. Repeated calls leave the fitted covariance unchanged.

## 9. What Did Not Go Smoothly

Tighter optimizer tolerances left a variance difference of 4.22e-5 on the doubled tree. The tests bound the difference in fitted units at 2.5e-5 and in R units at 5e-5. They also check SDs to 2e-5 and each pair against R to 4e-5. Within a fit the conversion checks use relative tolerance 1e-12.

## 10. Known Residuals

Small differences remain between independent fits. The optimizer flag records termination only. The comparison concerns point estimates. It gives no assurance about curvature or interval coverage.

## 11. Team Learning

Memory receipt: The DRM.jl routing note and the split coevolution record identified the two scale conventions. The earlier comparison used a manual multiplier. Here the reporting methods read the fitted provider.

Golden Set: I checked branch drift and completion overclaims. A related local fixture existed outside this checkout.

## 12. Cross-Product Coverage

The checks cover split Gaussian ML on the original tree, twice its branch lengths and a supplied unit-diagonal relatedness matrix. This run does NOT cover REML, spatial or pedigree parity, interval estimates or the full package suite.
