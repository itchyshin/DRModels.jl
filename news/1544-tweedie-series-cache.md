- **Tweedie random-intercept fits reuse the Dunn–Smyth series (#1544).**
  Coefficients of a repeated power are cached, a downward extension of the
  window no longer recomputes terms already stored, and dual evaluations use
  a Taylor of the cached log-sum-exp (degree 3 on the gradient, degree 4 on
  the Hessian) instead of `loggamma` in dual arithmetic. On the issue's
  reproducers, one thread, warm: `nu ~ 1` at n = 25 went from 83 s to 4.7 s
  (log-likelihood agrees to 1e-9; identified coefficients to 1e-10), and
  `sigma ~ x`, `nu ~ x` at n = 240 finished in 24 s with about 205 MB
  allocated. The clamped power coordinate stays a boundary value, not an
  estimand.
