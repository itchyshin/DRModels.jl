- **`:VA` profile-likelihood intervals have a regression cell (#1246 item 5).**
  `confint(fit; method = :profile)` on a Poisson `(1 | g)` `marginal = :VA` fit
  was independently checked (cloud, 2026-12-02) and is locked by
  `test/test_va_profile_1246.jl`. Mean-coefficient profile sits next to Wald;
  the random-effect SD profile is finite on the log-SD scale. The profiler
  uses the stored negative ELBO. Items 1–3 of #1246 stay open.
