- **Compare coevolution variances with drmTMB (#2138).**
  For bivariate Gaussian fits, `coevolution_vc(fit; rule = :drmtmb)` reports
  group variances and SDs in covariance matrix order. For ultrametric trees,
  it scales the covariance matrix to a tree of height one. The default keeps
  the original tree scale.
