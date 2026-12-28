- To compare four-axis Gaussian coevolution estimates with drmTMB, load
  `tools/DrmTMBCoevolution.jl` and pass `DrmTMBScale()` as the second argument
  to `coevolution_vc`, `coevolution_summary` or `coevolution_cor`. On a tree
  with equal tip depths, the rule reports the variance from root to tip
  and preserves the fitted correlations. One-argument calls keep the original
  branch units. See [#2039](https://github.com/itchyshin/DRModels.jl/issues/2039).
