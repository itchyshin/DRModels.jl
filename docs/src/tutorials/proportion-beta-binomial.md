# Proportions and success rates

!!! note "Status — Stable (beta + beta-binomial + zero-one-inflated beta)"
    Mirrors drmTMB's [Proportions and success rates](https://itchyshin.github.io/drmTMB/articles/proportion-beta-binomial.html).
    **In DRModels.jl today:** the **beta** family `Beta()` for continuous proportions
    in `(0,1)`, the **beta-binomial** family `BetaBinomial()` for counts of
    successes out of known trials (`cbind(successes, failures) ~ …`), and the
    **zero-one-inflated beta** `ZeroOneBeta()` for proportions on `[0,1]`.

Proportions, rates, and probabilities live on `(0,1)` — bounded at both ends, so
a Gaussian model can predict impossible values. The **beta** family models the
mean on the logit scale and a precision separately.

## A beta regression

The code below also loads the `Distributions` package to simulate data. If you have not added it to your Julia environment, run `using Pkg; Pkg.add("Distributions")` once first.

The mean uses a logit link; the `sigma` slot carries the dispersion, mapped to
the beta **precision** `φ = 1/σ²` (drmTMB's convention) — larger `φ` means tighter
spread around the mean:

```@example beta
using DRModels, Random
import Distributions          # `Beta` below is DRModels's family; qualify the distribution
Random.seed!(20260617)

n = 3000
x = randn(n)
φ = 15.0
μ = 1 ./ (1 .+ exp.(-(0.3 .+ 0.8 .* x)))         # logit-linear mean
y = Float64.([rand(Distributions.Beta(μi * φ, (1 - μi) * φ)) for μi in μ])
dat = (; y, x)

fit = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), Beta(); data = dat)
coef(fit, :mu)              # coefficients on the logit-mean
```

The slope is a **log odds ratio** on the mean proportion; recover the precision
from the `sigma` coefficient:

```@example beta
exp(-2 * coef(fit, :sigma)[1])     # precision φ = 1/σ² (≈ 15)
```

Fitted values come back as proportions on `(0,1)`:

```@example beta
extrema(fitted(fit))
```

!!! tip "Precision, not SD"
    The `sigma` slot is a dispersion handle: `φ = 1/σ²`. A large `φ` (small `σ`)
    means observations hug the mean; a small `φ` means they spread toward 0 and 1.

## Plain binomial data, in drmTMB and in DRModels.jl

When every trial in a row has the same success probability, use `Binomial()`. This is
ordinary logistic regression. Here are eight seed trays with the number of seeds that
germinated, the number sown, a standardised temperature and the soil.

In R:

```r
library(drmTMB)
trays <- data.frame(
  germinated = c(4, 7, 6, 9, 3, 8, 11, 12),
  seeds      = c(10, 12, 10, 12, 10, 12, 15, 14),
  temp       = c(-1, 0, 0.5, 1.2, -1, 0, 0.5, 1.2),
  soil       = rep(c("clay", "sand"), each = 4)
)
fit <- drmTMB(bf(cbind(germinated, seeds - germinated) ~ temp + soil), family = binomial(), data = trays)
summary(fit)$coefficients
logLik(fit)
new_trays <- data.frame(temp = c(0, 0), soil = c("clay", "sand"))
predict(fit, new_trays, type = "link")
predict(fit, new_trays, type = "response")
```

```text
                estimate std_error
mu:(Intercept) 0.2117734 0.3280860
mu:temp        0.9096613 0.2979876
mu:soilsand    0.2958366 0.4518762
'log Lik.' -11.61347 (df=3)
[1] 0.2117734 0.5076100
[1] 0.5527464 0.6242460
```

In Julia:

```@example beta
trays = (;
    germinated = [4, 7, 6, 9, 3, 8, 11, 12],
    seeds = [10, 12, 10, 12, 10, 12, 15, 14],
    temp = [-1, 0, 0.5, 1.2, -1, 0, 0.5, 1.2],
    soil = repeat(["clay", "sand"], inner = 4),
)
fit_trays = drm(bf(@formula(cbind(germinated, seeds - germinated) ~ temp + soil)), Binomial(); data = trays)
new_trays = (; temp = [0.0, 0.0], soil = ["clay", "sand"])
(; estimate = coef(fit_trays), std_error = stderror(fit_trays), loglik = loglik(fit_trays),
   link = predict(fit_trays, new_trays; type = :link),
   response = predict(fit_trays, new_trays; type = :response))
```

The response prediction is a probability, not a number of seeds. The two arguments of
`cbind` are successes and failures, not successes and trials. If each row is one trial,
give a `0/1` response instead: `@formula(alive ~ temp + soil)`. Neither package accepts a
proportion with the number of trials in `weights`, as R's `glm()` does.

## Successes out of trials: the beta-binomial family

When the data are **counts of successes out of a known number of trials** (not a
continuous proportion), keep the denominator: give a two-column response
`cbind(successes, failures)` — exactly as drmTMB — and use `BetaBinomial()`. It
adds extra-binomial overdispersion through the same `sigma` precision
(`φ = 1/σ²`):

```@example beta
Random.seed!(20260623)
N = 3000; ntr = fill(25, N)
φbb = 12.0
μbb = 1 ./ (1 .+ exp.(-(0.2 .+ 0.7 .* x)))
succ = [rand(Distributions.BetaBinomial(ntr[i], μbb[i] * φbb, (1 - μbb[i]) * φbb)) for i in 1:N]
datbb = (; s = Float64.(succ), fail = Float64.(ntr .- succ), x)

fitbb = drm(bf(@formula(cbind(s, fail) ~ x), @formula(sigma ~ 1)), BetaBinomial(); data = datbb)
exp(-2 * coef(fitbb, :sigma)[1])     # recovered precision φ (≈ 12)
```

`coef(fitbb, :mu)` is the success probability on the logit scale; ordinary
binomial is the no-overdispersion limit (`φ → ∞`).

## Proportions that hit 0 or 1: zero-one-inflated beta

A plain beta lives on the *open* `(0,1)` — it cannot represent an exact 0 or 1.
When the data pile up at the boundaries (none-detected, all-detected),
`ZeroOneBeta()` adds two logit parameters: `zoi` = P(the value is a boundary) and
`coi` = P(it is 1, given a boundary). The interior is the usual `Beta(μ, φ)`:

```@example beta
Random.seed!(20260624)
zoi = 0.25; coi = 0.4; φz = 12.0
μz = 1 ./ (1 .+ exp.(-(0.2 .+ 0.6 .* x)))
yz = map(μi -> rand() < zoi ? (rand() < coi ? 1.0 : 0.0) :
                rand(Distributions.Beta(μi * φz, (1 - μi) * φz)), μz)
datz = (; y = yz, x)

fitz = drm(bf(@formula(y ~ x), @formula(sigma ~ 1), @formula(zoi ~ 1), @formula(coi ~ 1)),
    ZeroOneBeta(); data = datz)
(zoi = 1 / (1 + exp(-coef(fitz, :zoi)[1])),     # recovered P(boundary) ≈ 0.25
 coi = 1 / (1 + exp(-coef(fitz, :coi)[1])))     # recovered P(1 | boundary) ≈ 0.40
```

`fitted(fitz)` returns the unconditional mean `(1 - zoi)·μ + zoi·coi`.

## See also

- [Choosing response families](../model-guides/distribution-families.md).
- [What can I fit today?](../model-guides/model-map.md) — the family/feature matrix.
