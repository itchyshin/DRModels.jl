# Diagnostic cache and q4 boundary follow-up

The current-main failures in the diagnostic-cache and q4 REML tests are addressed in an isolated candidate. Convergence diagnostics now evaluate the AGHQ diagnostic objective from a copied cache snapshot, preserving the fit's warm-start state. The q4 feasible-tangent test now uses the public covariance order stored in `fit.theta`.

Both affected test files pass with Julia 1.13.4, bounds checking enabled, and one Julia/OpenBLAS thread: 70/70 assertions total. The candidate has not yet passed full package CI. The related current-main owner PRs remain unchanged, including PR #1651. MSPL remains out of scope.

The remaining acceptance work is to review the isolated diff, run full current-head package and documentation checks, and reconcile any failures without weakening tests. No merge, release, or tag is included in this phase.
