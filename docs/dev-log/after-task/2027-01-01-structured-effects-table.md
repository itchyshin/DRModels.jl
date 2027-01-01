## 1. Goal

Report structured blocks on request and keep the default marker rows from #1792.

## 2. Implemented

`structured_effects(fit; format = :table)` returns the 41 columns in drmTMB order, even when the table is empty. A shared phylogeny has one row with two parameters. The argument slot survives, but the R object name and the ID that depends on it are `missing`.

## 3a. Decisions and Rejected Alternatives

I used a vector of named tuples so Tables.jl can read the rows without a new dependency. The table describes the tree with its root fixed, as drmTMB does. For the eight species in the test this gives 14 random effects. The fit keeps its own scale.

## 4. Files Touched

- `src/introspection.jl` defines the table and documents both formats.
- `src/control.jl`, `src/gaussian_structured.jl` and `src/temporal.jl` retain provider details, a precision summary and sampling times.
- `test/test_structured_effects_table.jl` and `news/structured-effects-table.md` cover the new option.
- `docs/dev-log/check-log.d/2027-01-01-structured-effects-table.md` and this report record the checks. `PRBODY.md` stays local.

## 5. Checks Run

On one Totoro core, `pkgload::load_all()` built drmTMB main `58d51ecda9` in 36 seconds. Five R runs took about 23 seconds combined. The tests compare integer counts exactly and precision summaries within 1e-9 after R printed 12 significant digits.

With `JULIA_NUM_THREADS=1`, Julia 1.13.5 passed 89 checks in `test_structured_effects_table.jl` and 22 in `test_introspection.jl` in the final run (123 seconds). All 25 checks in `test_family_structured_effects_parity.jl` passed before the last table label changes.

## 6. Tests of the Tests

Before implementation, the new test stopped at the first table request with a MethodError for the unsupported keyword.

## 7a. Issue Ledger

Refs #2138. The change covers the structured_effects entry only.

## 8. Consistency Audit

The same identity matrix supplied as `A` and `Ainv` gives different input roles. A random slope and a shared mean and scale both have two coefficients, but only the latter has two distributional parameters.

## 9. What Did Not Go Smoothly

The December prototype commit was unavailable. I regenerated the reference values from drmTMB main and removed the temporary clone.

## 10. Known Residuals

A route that does not retain a precision summary reports a missing digest. The temporal fixture reached a variance boundary. Its checks use only metadata. The split four-parameter check uses the formula alone.

## 11. Team Learning

Memory receipt: #1792 and the December structured-effect report distinguish a formula marker from a fitted block.

Golden Set: outside the scope of this extractor check.

## 12. Cross-Product Coverage

The check covers Gaussian phylogeny, relatedness, animal covariance and precision, coordinates and temporal terms. It does NOT cover every family, two-tree interactions, or the R bridge.
