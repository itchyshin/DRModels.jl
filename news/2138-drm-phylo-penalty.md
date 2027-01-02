- **`drm_phylo_penalty` accepts positional and mixed calls (#2138).**
  As in drmTMB, named arguments take their slots first. For example,
  `drm_phylo_penalty(0.4, 0.75; sd_alpha = 0.025)` sets `cor_sd` to 0.75.
  The constructor now rejects Boolean scales.
