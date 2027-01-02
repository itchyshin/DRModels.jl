- **Zero-weight and zero-trial rows are left out of the separation and
  MLE-existence checks (#2063).** Such rows do not enter the likelihood, but
  they could hide complete separation in Binomial fits or a non-existent count
  MLE in Poisson and NB2 fits. Coefficients do not change; affected fits are now
  flagged and report infinite standard errors.
