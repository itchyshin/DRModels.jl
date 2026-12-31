- **`lrt_boundary` now warns when `q` does not match the variance components that differ (#1002).**
  It counts added standard deviations (and the `sigma` of `Poisson` in `NegBinomial2`). A pair that
  adds no standard deviation is not checked. Returned values are unchanged. Test: `test/test_1002_lrt_boundary_q.jl`.
