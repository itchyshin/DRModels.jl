- **`DRMControl(multi_start = k)` prefers a start that converged (#1669, #1470).**
  The lowest objective was kept even when that start had not converged. Now a
  converged start is kept over one that did not converge, and the lowest
  objective decides among starts of the same kind. Whether a start converged is
  judged by the same unit-free check that sets `converged` on the fit. Fits with
  one start do not change.
