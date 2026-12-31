# Gamma simulation with a random intercept and a CV predictor

The fixture uses the same 320 synthetic training rows for both native fits.
The model is Gamma with a log mean, one group random intercept and
`sigma ~ z`, where `sigma` is the conditional coefficient of variation.
Julia uses `marginal = :Laplace` to match drmTMB's fitting approximation.

Both simulators use their default fresh-group draws. Each group has two rows
at every combination of `x` and `z`. The variance and covariance are
computed across simulation replicates within a row or pair, then averaged.
This requires the group effect to vary across draws while remaining shared
by the two rows. The analytic moments use each fit's population mean,
conditional CV and random-intercept variance.

`data.csv` and `reference.toml` are synthetic inputs and numerical outputs
generated with native drmTMB 0.9.0, source commit
`8d950ba76517d6edf189fdf96404626fcf546e21`. The generator invokes the installed
package and contains no copied package implementation.

Regenerate from this directory with a private library containing the source
build above.

```sh
R_LIBS_USER=/path/to/private/library Rscript --vanilla generate_reference.R .
```
