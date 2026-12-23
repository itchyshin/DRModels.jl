- **`cbind(y, trials - y)` works as a response (#1533, #1536).** `Binomial()` and `BetaBinomial()`
  formulas accept `+`, `-`, `*` and `/` arithmetic on columns for the failures, so a failures column no
  longer has to be made first. The successes must still be a plain column. The bootstrap stops with an
  error when the expression would change the number of trials, for example `cbind(y, trials - fail2)`.
