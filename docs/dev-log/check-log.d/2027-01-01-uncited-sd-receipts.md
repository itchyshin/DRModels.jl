| Date | Slice | Command / Verification | Result | By |
|---|---|---|---|---|
| 2027-01-01 | Uncited SD bridge parity receipts (`tools/parity_uncited_sd.R`) | Totoro (`OPENBLAS_NUM_THREADS=1`, Julia 1.10.12, `drmTMB` `f2fc24f2f`, hash `2415fac2`): `Rscript tools/parity_uncited_sd.R` and `python3 tools/parity_crosscheck.py` | 13 `PARITY_PASS` (max coef diff `1.42e-07`, max logLik diff `3.37e-10`, all 13 `SE_PASS` max rel `1.12e-06`), 7 `REFUSED_BY_DRMTMB` with live positive controls, `CROSSCHECK: PASS` | Antigravity |
