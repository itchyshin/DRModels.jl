# Post-fit receipts re-run with current packages (DRModels.jl #609)

25 December 2026, on Totoro: Julia 1.13.1, R 4.6.1, one thread, drmTMB 0.9.0 (source of commit
`5adfdaf9b`) and the DRModels.jl source of this branch (`src/` tree `51cb577c1fcd`). The older receipts in the
sibling folders are unchanged. They were pinned to source files from 30 August 2026, so their
checks stopped before comparing anything.

All seven leaves that #609 lists now pass, at their original tolerances.

| Leaf in #609 | Command (run from the DRModels.jl root unless stated) | Result |
|---|---|---|
| `leaf-S10-prediction` | `tools/parity_prediction.R` | `PREDICTION_CONTRACT_PASS cases=4 predictions=32` |
| `leaf-S10-stopping` | `tools/parity_stopping_diagnostic.R` | `STOPPING_ORACLE_PASS` |
| `leaf-S10-stopping-negative` | `tools/parity_stopping_negative.R` | `DAMAGED_GRADIENT_REJECTED=8` |
| `leaf-S10-conditional-pilot` | `tools/parity_conditional_prediction.R`, `tools/check_conditional_receipt.py` | `CONDITIONAL_FIT_PARITY_PASS` |
| `leaf-S10-components-ri-regression` | the same two commands (the random-intercept cases) | `CONDITIONAL_FIT_PARITY_PASS` |
| `leaf-S10-components-live` | `tools/parity_conditional_components.R`, `tools/check_component_receipt.py` | `FIT_PARITY_PASS`, 0 independent-fit failures |
| `leaf-S10-matched-native` | `tools/check_joint_frontend_fit.jl`, drmTMB `tools/run-julia-joint-public.R`, `tools/check_joint_bridge_public_receipt.py --native`, `tools/test_joint_bridge_public_receipt.py` | `JOINT_PUBLIC_ORACLE_PASS cases=2 rows=320 native_checked=true`, 24 damaged receipts rejected |

## The two cases that used to fail

Largest difference between the two packages' predictions, each fitted on its own (limit 4e-6):

| Case | Before | Now |
|---|---:|---:|
| `factors` (item 1) | 6.3e-6 | 7.3e-11 |
| `varying_scale` (item 2) | about 1.1e-5 | 4.7e-11 |

The earlier diagnosis in #609 was that drmTMB's optimiser stopped early (its gradient was 1.5e-3 on
the `factors` case). drmTMB 0.9.0 finishes these fits with Newton steps, and its gradient on that case is
now 8.2e-9. No tolerance and no DRModels.jl fitting code was changed for this.

## What to know when reading the files

- `R_head` and `Julia_head` in `prediction-20261225.json` are **not** the tested commits. The source copies
  on Totoro have no git history, so `git` answered for a repository in a folder above them. The file
  hashes identify the sources: the Julia hashes in the conditional and component receipts match
  that `src/` tree, and the R hashes match drmTMB `5adfdaf9b`.
- Three runners asked for `pathof(DRModels)`, which fails with the current drmTMB, because it now loads
  the Julia package under the name `drmTMB_backend`. They ask for `pathof(drmTMB_backend)` now.
- drmTMB's `tools/run-julia-joint-public.R` has the same problem (`pathof(DRM)`). It was changed in the
  test copy only, so the runner hash in `joint-public-20261225.json` is that of the changed copy, and
  `check_joint_bridge_public_receipt.py` accepts this receipt against drmTMB only after the same
  one-word change is made there. Eleven other scripts in drmTMB's `tools/` contain `pathof(DRM)` too (found by
  text search at `5adfdaf9b`, not run).
- `run.txt` and `run-joint.txt` hold the last lines of each command's output.
