- **Hurdle NB2 `fitted()` includes random-effect modes (refs #1598, #1606).**
  Laplace hurdle-NB2 fits store conditional modes, so `fitted(fit)` matches
  drmTMB 0.8.1 `fitted()` (commit `6fc0910ede9dff8312bd1bd0cd9ea5dd71d23c94`)
  row by row. Fixtures: `test/fixtures/zi_re_parity/hnb_g/fitted_r.csv` and
  `hnb_sx_hx/fitted_r.csv`.
