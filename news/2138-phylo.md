- **Study SDs keep their original units in phylogenetic meta-analysis (#2138).**
  For Gaussian fits with `phylo(1 | sp)`, `(1 | study)` and `meta_V(v)`,
  `re_sd(fit; scale = :drmtmb, tree = tree)` now rescales only the phylogenetic
  SD. Previously it also multiplied the study SD by the square root of tree height.
