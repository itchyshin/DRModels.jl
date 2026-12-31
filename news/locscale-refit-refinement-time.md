- **Some location-scale fits near a zero variance are much faster.** A coupled non-Gaussian
  location-scale fit (`(1 | p | g)` on the mean and on `sigma`, for example a `Gamma()` model with
  `phylo(species)`) whose first optimiser does not converge tries up to six further optimiser runs.
  One such run could spend minutes on objective values that cannot be computed near a zero variance,
  and then be rejected. In a bootstrap this could happen in a few refits. Such a run is now set aside
  after 500 failed values and is repeated in full only if none of the other runs is accepted. The test
  that accepts a run is unchanged. A fit for which no run is accepted can still take many minutes.
