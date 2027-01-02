- **`ZeroOneBeta()` now refuses a response with no interior value.** A response of only exact 0s
  and 1s carries no information about the interior beta `mu` and `sigma`. Such data now raise an
  `ArgumentError`, as `drmTMB` `zero_one_beta()` does. Fits with at least one value in `(0, 1)` do not change.
