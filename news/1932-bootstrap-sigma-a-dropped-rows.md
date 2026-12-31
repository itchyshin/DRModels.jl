- **`bootstrap_sigma_a` accepts the original table after rows were dropped (#1932).**
  When the fit dropped rows with missing values, passing the unfiltered table used
  to make every replicate fail; the same rows are now dropped to match the fit.
  For fits with `miss_control(response = "include")` and partly observed
  responses, each replicate now keeps the same missing responses as the data, so
  bootstrap intervals and standard errors change (in one check with half of one
  response missing, the `sd_mu2` standard error moved from 0.140 to 0.184).
