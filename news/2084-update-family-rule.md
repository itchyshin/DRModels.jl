- `update` takes `rule = :drmtmb` (default `:native`, unchanged). With it, `family =` refits with
  another family and `evaluate = false` returns a function that runs the refit when called. Stored
  `priors` or a `penalty` must be passed again, or set to `nothing`, when the family changes. (#2084)
