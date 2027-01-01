- **Correlated Binomial SD-formula fits no longer stop at a false perfect correlation (refs #2137;
  can change estimates).** A fit such as `bf(y ~ x + (1 + x | g), sd(g, coef(x)) ~ z)` could stop with
  a correlation of 1 or -1 and report convergence although the same likelihood was higher at an
  interior correlation. Whether it did could depend on rounding, so two machines could give different
  answers. When such a fit ends at the boundary, it now restarts from zero correlation and keeps the
  result if it is a converged optimum with a clearly higher log-likelihood. Fits whose best
  correlation is at the boundary keep their optimum but take one more optimisation.
