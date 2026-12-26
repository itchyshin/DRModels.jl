- **`predict_parameters()` returns `:nu` for Student, SkewNormal and Tweedie fits without a `nu` formula (refs #1356, #1380).**
  It was left out, although it is estimated and `fixef()` reports it. The values
  equal those of the same model written with `nu ~ 1`. As a result, the bridge
  `newdata` payload (`dpars_newdata`) for Student and SkewNormal fits gains a
  `"nu"` entry, and `simulate` on a SkewNormal fit with missing responses returns
  different numbers: the old draws used a `nu` vector that was too short and
  were wrong.
