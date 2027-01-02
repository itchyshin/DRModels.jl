- **`coevolution_summary(fit; rule = :drmtmb)` adds unit-height drmTMB reporting (#2138, #2039).**
  The default `rule = :native` is unchanged. With `rule = :drmtmb`, phylogenetic
  q=4 fits rescale variances and covariances by ultrametric tree height and SDs
  by its square root while leaving correlations and `relmat`/`animal`/`spatial`
  providers at their fitted scale, returning named `variance`, `sd`,
  `correlation`, and `covariance` tuples matching `drmTMB::coevolution_summary()`.
