- **Bootstrap intervals leave out separated Binomial refits (#1570, #1571).** A refit with
  (quasi-)complete separation has no finite estimate. `bootstrap_result`, `bootstrap_summary` and
  `bootstrap_ci` counted such refits as good; with the default `check_converged = true` they now count
  them as failed refits, in `failed` and `failures`. You get a warning when the original fit is itself
  separated, and an error when no refit is usable. Refits on a variance boundary are still kept.
