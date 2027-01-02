# AI-REML for Gaussian models with one structured effect

Developer note for `src/aireml.jl` (issue 2065). Written before the solver, so that each term in the
code can be checked against a line here.

## 1. Model

Row `i` has `q` responses (`q` is 1 or 2) and belongs to level `t = s(i)` of the structured effect:

```
y_i = B' x_i + u_t + e_i,    e_i ~ N(0, D),    u ~ N(0, Q^-1 (x) Lambda)
V   = Z (Q^-1 (x) Lambda) Z' + I (x) D
```

`Q` is a known precision (a tree, or the inverse of a relatedness matrix). `Lambda` and `D` are `q x q`
and do not depend on `i`, so `sigma` must be a true intercept: `sigma ~ 0 + x` also has one column, but
its `D` varies by row. The average-information (AI) matrix needs an exactly Gaussian marginal with a
known smooth `V`. A random effect on log sigma breaks that, so the q = 4 route is excluded. `V` is also
linear in the entries of `Lambda` and `D`, which section 6 uses.

Write `Lambda = L L'` with `L` lower triangular, and `u = (I (x) L) v`, so `v ~ N(0, Q^-1 (x) I)`.
No formula below contains `Lambda^-1`, so all of them stay finite as `Lambda` approaches a singular
matrix. This does not hold for `D`: as a residual variance goes to 0, or `rho` to +-1, `R^-1 e` and
`n D^-1 - D^-1 M D^-1` lose digits by cancellation. The quadratic is therefore computed as
`y'Py = sum_i e_i' D^-1 e_i + vhat' (Q (x) I) vhat`, and `rho` stops at the
edge given in section 7. If a residual variance goes to 0, the solver hands over to L-BFGS.

## 2. Objective

With `X` the stacked fixed-effect design (`r = kq` columns), `W = [Z(I (x) L), X]`, `R = I (x) D`:

```
C    = W' R^-1 W + blockdiag(Q (x) I, 0)
H    = the v block of C,    F = H^-1 C_vb,    S = C_bb - C_bv F
P    = V^-1 - V^-1 X (X'V^-1 X)^-1 X'V^-1
f    = 1/2 [ (nq - r) log 2pi + n logdet D - q logdet Q + logdet H + logdet S + y'Py ]
```

`f` is the negative restricted log-likelihood. `logdet V = n logdet D - q logdet Q + logdet H`, and
`S = X'V^-1 X`.

## 3. Quantities at one parameter value

Solve `C (vhat, bhat) = W' R^-1 y`. Then `e = y - W (vhat, bhat)` and

```
Py = R^-1 e =: a          (row i: a_i = D^-1 e_i)
g  = Z' a                 (level t: g_t = sum of a_i over rows in t)
(Q (x) I) vhat = (I (x) L') g
```

## 4. Score

For any direction, `df = 1/2 [ tr(P dV) - a' dV a ]`.

**Residual direction**, `dV = I (x) dD`:

```
a' dV a  = sum_i a_i' dD a_i
tr(P dV) = tr( dD [ n D^-1 - D^-1 M D^-1 ] ),    M = sum_i W_i C^-1 W_i'
```

**Structured direction**, `dV = Z (Q^-1 (x) (dL L' + L dL')) Z'`:

```
a' dV a  = 2 sum_t g_t' dL vhat_t
tr(P dV) = 2 sum_i tr( D^-1 dL [ A_t L' + B_t X_i' ] ),   A_t = (C^-1)_{v_t v_t},  B_t = (C^-1)_{v_t b}
```

The second line uses `(Q^-1 (x) L') Z' P = (C^-1 W' R^-1)_v`. With the factor of `H` reused:

```
(C^-1)_bb = S^-1,   B_t = -F_t S^-1,   A_t = (H^-1)_tt + F_t S^-1 F_t'
```

Only the diagonal blocks of `H^-1` for levels with data are needed. The Takahashi selected inverse
supplies them for a sparse tree. A relatedness matrix has a dense `Q`, so dense code is used there.

## 5. AI matrix

```
AI[k,l] = 1/2 h_k' P h_l,    h_k = dV_k a
```

- residual direction: row `i` of `h_k` is `dD_k a_i`;
- structured direction: `h_k = Z z_k`, with
  `z_k = (I (x) dL_k) vhat + (I (x) L)(Q^-1 (x) I)(I (x) dL_k') g`.

`P h = R^-1 (h - W C^-1 W' R^-1 h)` costs one solve with the factors already in hand. A structured
direction also needs one solve with `Q`, which is factored once per fit.

## 6. Parameters

The step is taken on `phi = (log-Cholesky of Lambda, log residual SDs, eta)`,
`rho = RHO_GUARD tanh(eta)`, the scale of the present fitters. For q = 1 the present fitters store the
residual parameter first, so the order is mapped explicitly. `dL_k` and `dD_k` are derivatives with
respect to `phi_k`, so sections 4 and 5 give the score and the AI matrix on the `phi` scale.

The AI matrix is not the Hessian of `f`. With `E[k,l] = 1/2 tr(P V_k P V_l)` and
`T[k,l] = 1/2 [ tr(P V_kl) - a' V_kl a ]`, where `V_kl` is the second derivative of `V`:

```
Hessian = 2 AI - E + T,        average of Hessian and E = AI + T/2
```

`AI - E` is zero in expectation only. `V` is linear in `theta = (Lambda, D)`, so
`T[k,l] = sum_m (df/dtheta_m) d2theta_m / dphi_k dphi_l`. `T` is thus 0 at an interior optimum, but
not on the way there. As a variance goes to 0, the score on the log scale is O(sigma^2) and AI is
O(sigma^4), so a plain AI step grows like 1/sigma^2 and `T` is the leading term of the Hessian. The
solver therefore uses `AI + T/2`; in trials plain AI took up to 190 steps where this took 5 to 12. The AI matrix is never used for standard errors (section 10).

## 7. The loop

`_aireml_search(p, phi0; lo, hi)` works for any model `p` that supplies two functions:
`_aireml_try(p, phi)`, the likelihood state or `nothing`, and `_aireml_derivatives(p, st)`, the score, the
AI matrix and `T/2`. The first model type, `_AIREMLProblem`, covers one or two responses with one
structured effect, dense or sparse. A model with several random effects would add its own type and reuse
the loop.

1. The step matrix is `AI + T/2`, scaled to unit diagonal. Where it is not positive definite, its
   negative eigenvalues change sign, so the step still goes downhill.
2. Each move is capped at 2 on the log scale. A step must lower `f` by at least a tenth of its predicted
   gain, with an allowance for rounding. Otherwise it is halved.
3. A group SD of 1e-6 of the residual SD, or a residual correlation within 1e-6 of +-1, is an edge. A
   parameter is held there while its score points outward, and released otherwise. A residual SD has no
   edge: if it heads to 0, the search is reported as not converged.
4. The search ends when a further step would gain less than 1e-10. Near a residual correlation of +-1
   rounding in the score hides this, so it also ends when no step lowers `f` measurably.

Two responses use this loop from four starts and keep the highest end point. The responses are first
divided by their residual SDs, so units do not matter. The scale-free gradient rule of
`convergence_status` is then applied to the exact score. If it fails, the present L-BFGS fit runs from
its own starts and from this end point, and the higher restricted likelihood is kept. Standard errors
are described in section 10.

If the best end point has a group SD near 0 or a group correlation near +-1, a further check follows.
The score in `phi` vanishes at such an edge whether or not it is a maximum. So the solver looks at the
derivative of `f` in `Lambda` itself. If that matrix has a negative eigenvalue, some small change of
`Lambda` lowers `f`, and the search starts again from there.

The residual correlation stops at +-0.9999994. In data sets of 6 to 13 rows this can cost up to 3e-5 in
log-likelihood against the present engine.

The restricted likelihood can have several peaks, and four starts do not always find the highest. This
is most common for a relatedness matrix with one row per level: six of 220 simulated data sets, against
ten with the first two starts alone. In 1420 random designs of 4 to 14 levels the new engine was called
converged below the best known value in 12, and the present engine in 114. It was
below the present engine in 3 of them: twice by at most 3e-5, once by 0.006.

A wider comparison used `bench/aireml_random_designs.jl`: 5 to 60 levels, 5 to 300 rows, all four kinds of
effect. On 3006 two-response data sets (seeds 10001 to 16000) the reference was the best of both fits and
12 further random starts. "Short" means called converged but more than 1e-4 below it:

| Rows | Data sets | New engine short | L-BFGS short |
|:--|--:|--:|--:|
| under 20 | 583 | 6 | 56 |
| 20 to 49 | 654 | 0 | 12 |
| 50 to 99 | 804 | 0 | 21 |
| 100 or more | 965 | 0 | 19 |

The worst of the 6 was 0.23 short, on 9 rows. Of the 6, 4 had under 10 percent of the variance of some response due to
the group effect. L-BFGS was more than 0.01 short in 74. The new engine called every fit converged; L-BFGS
did not in 77. In 2994 one-response data sets from the same seeds the new engine was never lower by more
than 1e-6, and L-BFGS was lower in 5. Seeds 1001 to 7000 gave the same picture, plus two data sets where
both engines stop with an error.

HSquared.jl (MIT) is the source of the working-variate form in section 5 (`src/likelihood.jl`,
`_multi_reml_ai_information!`, commit 19ffdc37). Its one-effect fit already rejects steps that lower the
likelihood; its several-effect loop at that commit does not.

## 8. Relatedness models: decompose once

For `relmat`, `animal` and `spatial` with one response and `sigma ~ 1`, a simpler method replaces
sections 5 to 7. Let `N` hold the number of rows per observed level. The data split into two parts:

- deviations from the level means, with variance `s2`;
- level means times `N^(1/2)`, with variance `s2 I + t2 N^(1/2) K N^(1/2)`.

One eigendecomposition `N^(1/2) K N^(1/2) = U diag(lambda) U'` makes the second part diagonal for every
`(s2, t2)`. Each value, score or Hessian then costs `O(G p^2)`. `K` itself must be positive definite, as
now.

For a fixed ratio `h = log(t / s)`, compute the weighted residual sum of squares `y'Py` at `s = 1`.
The fitted residual variance is `y'Py / (n - p)`. Changing the common scale leaves the coefficients
and leverages unchanged. One QR factorization therefore gives both the profile value and its slope.
Summing squared residuals directly preserves small values that can disappear when subtracting the
sum of the scores from the residual degrees of freedom.

The search starts with 41 values of `h` spaced half a unit apart. If the likelihood is still rising
at either end, the solver extends the grid before looking for peaks. Two turns can fall in the
same interval. For example, in the first case in `test/fixtures/w76_reml_profile/`, the negative
log likelihood has positive slopes at 1 and 1.5 but a negative slope at 1.25. Its minimum at
1.45 gives a group SD of 2.21. The other local minimum gives 1.67.

For matching slope signs, a cubic through the two values and slopes can suggest an interior
turn. The solver evaluates the actual profile there, refines brackets where the slope changes
from negative to positive, and keeps the lowest negative log likelihood it finds. Very narrow
turns can still escape the scan. The search uses a standardized response. Convergence and
standard errors use the objective in `(beta, log s, log t)`.

If that point does not pass the convergence test, the present L-BFGS fit runs from its own start and
from this point, and the higher restricted likelihood is kept.

This engine, and the loop above for two responses, are the default for `method = :REML`.
`algorithm = :lbfgs` asks for the L-BFGS search instead. Section 13 has the engine for
predictors of `sigma`, slopes and several random effects.

## 9. Comparison with drmTMB, and timings

`test/fixtures/aireml_drmtmb/` stores REML fits from drmTMB 0.9.0 (R): `relmat`, `animal` and `spatial`
with one response, the same three and `phylo` with two, three data sets each. The new engine gives the
same restricted likelihood to 1.6e-5 or better. The largest gap is at a group correlation of 1, where the
new engine is higher. Means, SDs and correlations agree to 6e-6. With one response, standard errors agree
to 3e-9. With two, those of the means, log residual SDs and `atanh(rho12)` agree to a relative 1e-4 or
better on all 12 data sets.

Whole-fit times in seconds, standard errors included, on one core of the same machine. Each entry is the
median over 10 data sets of the fastest repeat, except 500 levels, which is a single fit. Julia engines
ran in random order; drmTMB ran afterwards on the same data. There were four rows per level.

| Model | Levels | Present engine | New engine | drmTMB |
|:--|--:|--:|--:|--:|
| `relmat`, one response | 50 | 0.057 | 0.0010 | 0.056 |
| `relmat`, one response | 100 | 0.39 | 0.0019 | 0.088 |
| `relmat`, one response | 200 | 2.5 | 0.0040 | 0.23 |
| `relmat`, one response, 10 coefficients | 50 | 0.45 | 0.0020 | 0.075 |
| `relmat`, one response | 500 | 56 | 0.022 | 1.2 |
| `phylo`, two responses | 32 | 0.21 | 0.021 | 0.13 |
| `phylo`, two responses | 128 | 0.50 | 0.060 | 0.34 |
| `phylo`, two responses | 512 | 2.7 | 0.16 | 0.92 |
| `relmat`, two responses | 50 | 0.91 | 0.11 | 0.22 |
| `relmat`, two responses | 100 | 3.0 | 0.27 | 0.35 |
| `relmat`, two responses | 200 | 14 | 1.4 | 1.4 |

With two responses and a dense relatedness matrix the new engine loses its lead over drmTMB as the number
of levels grows. The two-response rows were measured when the standard errors still came from finite
differences of the likelihood, which took most of the time; section 10 gives the later change.

A simpler method was also tried for two responses: L-BFGS with the exact score, from the same four
starts. Its search took 5 to 7 times as long as the AI-REML loop and reached the same likelihood
(`bench/aireml_q2_exact_lbfgs.jl`; gradient tolerance 1e-6).

## 10. Two responses: stored objective and standard errors

`fit.nll` of a two-response REML fit is the objective that was minimised:

```
R(beta, phi) = -(ML log-likelihood at beta, phi) + 1/2 log|X'V^-1 X| - 1/2 p log(2 pi)
```

with `p` the number of mean coefficients in both responses. Over `beta` it is smallest at the GLS
coefficients `b(phi)`, where it equals minus the restricted log-likelihood. `gradient`, `hessian`,
`check_drm`, `convergence_status` and profile intervals all read it. `objective_at` puts `beta` at
`b(phi)` for the variances it is given. Before, `fit.nll` was the ML objective, whose gradient at the REML
optimum is not zero.

`vcov` is the inverse of the Hessian of `R`. Since `R(beta, phi) = R(b(phi), phi) + 1/2 (beta - b)' S (beta - b)`
with `S = X'V^-1 X`, that Hessian at `beta = b(phi)` has the blocks

```
S          -S J
-J'S       H + J'S J,        J = db/dphi,   db/dphi_k = -(X'V^-1 X)^-1 X'V^-1 V_k P y
```

`J` uses the working variates `V_k P y` of section 5. `H` is the Hessian of the restricted likelihood in
`phi`. It is a five-point difference of the exact score with step 0.01. Its error is of order `h^4`, about 1e-8 on the
correlation scale. A narrower step was worse: with a residual SD of 1e-4 beside a group SD near 1, a
two-point difference with step 1e-5 left no usable standard error. At that ratio the errors are now
within 1 percent of a dense calculation, at 1e-3 within 1e-4.

At an edge, such as a group correlation of +-1, the standard error of the parameter that the data do not
identify is missing and the others are reported.

Whole-fit times in seconds before and after this change, on one core of a Mac, four rows per level, median
over 5 data sets of the fastest of 3 repeats:

| Model | Levels | Before | After |
|:--|--:|--:|--:|
| `relmat`, two responses | 50 | 0.082 | 0.034 |
| `relmat`, two responses | 100 | 0.31 | 0.13 |
| `relmat`, two responses | 200 | 1.3 | 0.65 |
| `phylo`, two responses | 128 | 0.056 | 0.028 |
| `phylo`, two responses | 512 | 0.20 | 0.094 |

## 11. The same objective for the other REML models

Every exact Gaussian REML fit now stores `R(beta, phi)` of section 10 in `fit.nll`: fixed effects,
ordinary, crossed and structured effects, `meta_V`, `sd()` formulas, and two responses with fixed effects
or `(1 | p | g)`. Some of them search with the mean profiled out. Their `fit.nll.objective` is
`R(b(phi), phi)`, whose gradient in the mean slots is zero, and calling `fit.nll` gives `R(beta, phi)`.

`objective_at` moves `beta` to `b(phi)`. As `R` is quadratic in `beta`, one Newton step from central
differences is exact apart from rounding, and it works for objectives that do not take dual numbers.

Two kinds of fit are different, because their likelihood is a Laplace approximation: q = 4, and a
phylogenetic effect on `sigma`. For them `gradient` reads the REML criterion, and calling `fit.nll`
still gives the ML value.

## 12. Coverage of profile intervals

`bench/reml_profile_coverage.jl` simulates data, fits ML and REML to the same data sets, and asks how often a
95% profile interval contains the true value. A search that fails counts as a miss. There are 2,000 data sets per
design with one response and 1,000 with two. The Monte Carlo standard error is 0.4 to 0.7 points with one response
and 0.7 to 0.9 with two. Every group has 5 rows, or 3 for `phylo`. The group SD is 0.5 (0.7 with two responses), the
residual SD 0.8. The script's header has the other values.

Coverage in percent, ML then REML:

| Design | Groups | Intercept | Slope of `x` (varies within groups) | Slope of `z` (group level) | Group SD | Residual SD | `rho12` |
|:--|--:|--:|--:|--:|--:|--:|--:|
| `(1 \| g)` | 6 | 89.3, 94.6 | 93.8, 94.8 | 89.1, 94.4 | 84.5, 97.0 | 93.0, 93.5 | |
| `(1 \| g)` | 20 | 93.8, 95.1 | 94.7, 95.1 | 93.8, 95.1 | 92.2, 94.5 | 95.2, 96.0 | |
| `relmat(1 \| g)` | 20 | 90.8, 93.8 | 94.0, 94.0 | 92.8, 94.3 | 88.0, 94.0 | 94.5, 94.7 | |
| `phylo(1 \| g)` | 32 | 90.8, 94.3 | 94.5, 95.0 | 94.0, 94.8 | 88.8, 94.5 | 94.0, 94.7 | |
| two responses, `(1 \| p \| g)` | 12 | 90.1, 93.7 | 94.0, 94.6 | 90.7, 93.1 | not run | 94.3, 94.7 | 94.1, 94.4 |
| two responses, `(1 \| p \| g)` | 30 | 92.1, 92.8 | 95.0, 95.1 | 92.6, 93.7 | not run | 93.6, 94.2 | 94.5, 94.7 |
| two responses, `relmat(1 \| g)` | 20 | 92.0, 95.0 | 92.9, 93.5 | 92.9, 94.5 | not run | 94.4, 95.0 | 94.1, 94.2 |

For two responses the table shows the first response. REML coverage was at least as high as ML coverage in every
cell. The gain is largest where few groups inform the parameter: the intercept, `z` and the group SD. For the
slope of `x`, the residual SD and `rho12` the two are close. REML intervals are still a little short with two responses
(92.8 to 95.1%), and long for the group SD with 6 groups (97.0%).

`bench/out/aireml/profile_coverage.csv` has these numbers with the failed searches. Not covered: `animal` and
`spatial` as their own designs, q = 4, random slopes, predictors of `sigma`, the group SDs and correlation of
two-response fits, bootstrap intervals, and other families.

## 13. Any set of random effects on the mean

`src/aireml_general.jl` supplies a second model type for the loop of section 7. One response:

```
y = X b + sum_k Z_k u_k + e,   u_k ~ N(0, C_k (x) L_k L_k'),   e_i ~ N(0, v_i + exp(2 x_i' g))
```

Term `k` has one grouping factor, 1 to 4 coefficients per level, and either independent levels (`C_k = I`)
or a known relatedness matrix. `v_i` are known sampling variances (zero without `meta_V`) and `g` are the
coefficients of the `sigma` formula. A term with one coefficient may have its own SD formula,
`exp(z_l' a)` for level `l`. The marginal is exactly Gaussian, so section 5 applies unchanged.

With `Z L` the design after absorbing every `L_k`, `D = diag(v_i + exp(2 x_i' g))` and
`Q = blockdiag(C_k^-1 (x) I)`, sections 2 and 3 hold with `R` replaced by `D`. Let `w_i = 1/d_i`, `l_i` the
`i`th diagonal entry of `W C^-1 W'` and `a = P y`. The derivatives in the natural parameters are

```
df/dd_i  = 1/2 [ w_i - l_i w_i^2 - a_i^2 ]
df/dL_k  = sum_i w_i Z_ki' [ (Z L)_i (H^-1 + F S^-1 F') - x_i' S^-1 F' ]_k - (Z_k' a) u_k'
```

and the chain rule gives the score in `g` (`dd_i = 2 exp(2 x_i' g) x_ij`), in the log diagonal of `L_k` and
in the SD coefficients. `T/2` is the same natural score times the second derivatives of `(L_k L_k', d)`. For a
term with an SD formula and related levels, the part of `T/2` between levels is left out. That changes the
steps and not the solution.

`H` is sparse if every term has independent levels, and dense otherwise. A model with many levels and a
relatedness matrix therefore costs `O(r^3)` per step, with `r` the total number of random-effect columns.

The search uses `y` divided by its residual SD, orthonormal columns of `X` and of the `sigma` design, and
random-effect columns centred (if the term has an intercept) and scaled, so units and the zero of a covariate
do not matter. It starts from three splits of the variance. At a singular `L_k L_k'` the score in `L_k` is zero
whether or not the point is a minimum. The engine then checks the eigenvalues of `df/d(L_k L_k')` and moves
off if one is negative. For a term with one coefficient it tries four fixed values of the SD instead.

The Hessian comes from central differences of the exact score, joined to the mean block as in section 10. It
is the same matrix that the L-BFGS fitters take from automatic differentiation. The differences run along the
columns of `C`, with `C C' = (AI + I)^-1`, so a step is a hundredth of a standard error. A fixed step in each
parameter gave standard errors up to 4 times too large when a slope covariate had a mean of 100 SDs. With the
steps along `C` they agree with automatic differentiation to 4e-4 for means up to 1,000 SDs.

`_reml_fit` returns the AI-REML result if it converged. Otherwise the L-BFGS search runs from its own start, and
again from the AI-REML end point if that point is better; the best is kept. `algorithm = :lbfgs` asks for the old
search. With several terms and more than 200 random-effect columns there is no L-BFGS search to fall back on, so
a fit that AI-REML does not finish stops with an error.

### Which models use it

Every Gaussian model with random effects on the mean and fixed effects on `sigma` that REML accepts, except
those listed here.

| Model | Engine | Reason |
|:--|:--|:--|
| one `relmat`, `animal` or `spatial` intercept, `sigma ~ 1` | one decomposition (section 8) | as fast, and simpler |
| `phylo(1 \| g)`, `sigma ~ 1` | the loop on the sparse tree (section 7) | scales to large trees |
| an ordinary correlated block with `sd()` formulas | none | REML is refused, as in drmTMB |
| no fixed effect on the mean | L-BFGS | REML is ML there |
| priors, or a `control` argument | L-BFGS | those options belong to that search |
| `sd()` formulas on trees of more than 500 species | sparse L-BFGS | the general engine is dense here |
| two responses with different predictors, predictors of `sigma` or `rho12`, missing values or weights | L-BFGS | not derived |
| two responses with a residual SD that is tiny beside the group SD | L-BFGS | the stored likelihood loses its digits there |
| random effects on `sigma`, q = 4 | L-BFGS on a Laplace approximation | the marginal is not Gaussian |

### Timings

`bench/aireml_all_gaussian.jl`: whole fits, one core, 5 rows per level, best of 5 (AI-REML) or of 1 to 3 (L-BFGS), in milliseconds. The two
searches reached the same restricted log-likelihood to 1e-9 wherever both could fit. The computer was also running
other work, so read these as sizes, not as precise ratios.

| Model | 32 levels: AI-REML | L-BFGS | 128 levels: AI-REML | L-BFGS |
|:--|--:|--:|--:|--:|
| `(1\|g)` | 1.9 | 1.1 | 6.0 | 3.9 |
| `(1+x\|g)` | 4.2 | 3.1 | 12.0 | 13.3 |
| `(1\|g)+(0+x\|g)` | 5.4 | 127.6 | 33 | refused |
| `(1\|g)+(1\|h)` | 5.6 | 119.0 | 93 | refused |
| `phylo(1\|g)` | 2.3 | 6.3 | 8.0 | 19.1 |
| `phylo(1+x\|g)` | 6.8 | 199.4 | 119.9 | 11106.8 |
| `phylo+(1\|h)` | 6.9 | 150.2 | 86.7 | 8212.5 |
| `relmat(1+x\|g)` | 6.9 | 55.2 | 119.9 | 8822.5 |
| `relmat+(1\|h)` | 10.2 | 538.7 | 122.9 | 29320.2 |
| `(1\|g), sigma~x` | 2.5 | 1.3 | 7.7 | 4.3 |
| `relmat, sigma~x` | 3.0 | 60.8 | 26.3 | 3060.6 |
| `meta_V+(1\|g)` | 1.9 | 6.8 | 7.4 | 453.5 |
| `2 resp (1\|p\|g)` | 7.1 | 108.1 | 24.1 | 1740.0 |

For `(1 \| g)` and `(1 + x \| g)` the old search was already fast, and AI-REML does not improve on it: with
30,000 rows and 3,000 levels, `(1 \| g)` took 0.25 s against 0.12 s, and `(1 + x \| g)` 0.51 s against 0.48 s.
"Refused" means that the L-BFGS route stops above 200 random-effect columns.
