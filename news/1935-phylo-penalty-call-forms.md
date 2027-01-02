- **The phylogenetic penalty accepts drmTMB's call forms (#1935).** `drm_phylo_penalty` also takes
  `sd_u`, `sd_alpha` and `cor_sd` by position, and `drm_phylo_penalty_sweep` can be called without
  a family, which then defaults to `Gaussian()`. These are new methods; existing calls are
  unchanged.
