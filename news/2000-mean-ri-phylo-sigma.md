- **A Gaussian model with an ordinary mean random intercept and a phylogenetic `sigma` intercept now fits by maximum likelihood (Refs #2000).**
  `drm(bf(@formula(y ~ x + (1 | h)), @formula(sigma ~ 1 + phylo(1 | g))), Gaussian(); data, tree)`
  used to stop before optimisation with "the asymmetric σ-phylo route requires no additional random
  effects on the mean axis", although drmTMB fits it. It now runs one joint Laplace approximation over
  the mean effects `u_h ~ N(0, sd_h² I)` and the `log σ` effects `b_g ~ N(0, sd_g² C)` (`C` the tip
  covariance of the tree, no mean-sigma correlation), the objective drmTMB optimises. The blocks are
  `:mu`, `:sigma`, `:resd_mu` (SD of `(1 | h)`) and `:resd_sigma` (`"g:sd_sigma"`, as the plain σ-phylo
  route names it). `sd_sigma` is on the raw branch-length scale of the tree, as on that route, and the
  log-likelihood does not depend on the tree height. The plain σ-phylo route (mean without random effects)
  and the both-phylo route are unchanged. Not available for this shape: `method = :REML` (still the
  refusal it was; another branch is adding REML for mean intercepts beside crossed or phylogenetic
  `sigma` intercepts), `penalty`, `profile_ci = true`, `algorithm` / `sparse`, and rows with a missing
  response (each refused with a message). Two or more mean random effects, random slopes and labelled
  `(1 | p | g)` terms beside a σ-phylo term keep their refusal. The dense engine allows at most 600 latent
  coordinates (tips plus `h` levels). The test compares the fit with drmTMB 0.9.0 values computed on Totoro, both on a deterministic dataset and on the data of the issue.
  Two things do not work on this shape yet: `bootstrap_ci` stops with an error (every refit fails), and
  `vc` / `re_sd` return empty results. Read the two SDs from `coef(fit, :resd_mu)` and
  `coef(fit, :resd_sigma)` (log scale).
