- **Phylogenetic penalty sweeps now default to Gaussian (#2138).**
  `drm_phylo_penalty_sweep` accepts arguments in drmTMB order. Use
  `compat = :drmtmb` to scale an ultrametric tree to unit height and keep
  repeated fit names in order. The numeric optimizer code is `missing`
  when the fit records only a convergence flag.
