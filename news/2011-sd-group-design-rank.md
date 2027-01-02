- **Gaussian `sd(g) ~ ...` now refuses an unidentifiable group-level design.** A design with more
  columns than groups that have observed responses, or with linearly dependent columns, raises an
  `ArgumentError` before fitting (ML and REML), as `drmTMB` does.
