- **Compare coevolution variances with drmTMB (#2138).**
  Use `coevolution_vc(fit; rule = :drmtmb)` to report variances and SDs
  in axis order. For phylogenetic fits, the rule scales the covariance
  matrix to a tree of height one. The default keeps the original tree scale.
