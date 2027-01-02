- **Four-axis (q=4) bivariate ML fits no longer stop at a false optimum of the group covariance (refs #1988).**
  The covariance is fitted through a Cholesky factor with positive diagonal entries. When one of
  them reached zero with the entries below it on the wrong side of zero, the optimiser stopped,
  although the log-likelihood could still rise. The fit now changes the sign of those entries and
  continues. In the example of the issue the log-likelihood goes from -1376.0844 to -1376.0119,
  the drmTMB value, and the group correlations agree with drmTMB. Fits that did not stop at such
  a point do not change. This covers phylogenetic and other structured q=4 ML fits of `Gaussian()`
  and `LogNormal()`. REML fits start from an ML fit, so their starting point can change.
