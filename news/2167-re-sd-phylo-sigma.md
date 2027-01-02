- **`re_sd` and `vc` report the SDs of Gaussian `phylo(1 | g)` fits on `sigma` (#2167).**
  Both returned an empty `Dict`. The field on `sigma` is under `:g_logsigma` and the field on `mu`
  under `:g`; `re_sd(fit; scale = :drmtmb, tree = tree)` converts both. `convergence_status` is
  unchanged for these fits.
