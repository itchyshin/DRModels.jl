# Quantile residuals (PIT)

!!! note "Owner decisions, 25 Oct and 17 Nov 2026 ([#1101](https://github.com/itchyshin/DRModels.jl/issues/1101))"
    **DRModels.jl keeps marginal probability-integral-transform (PIT) quantile
    residuals as the default.** For structured-mean and ordinary random-intercept
    fits, the reference distribution integrates random effects out (or uses the
    closed-form Gaussian marginal on the `phylo()` / `relmat()` / `animal()` sparse
    route). **drmTMB's `residuals(type = "quantile")` evaluates the conditional
    distribution at fitted-row parameters with random-effect modes plugged in** — it
    does not average effects out. The two engines therefore **differ by design**, not
    because the fits disagree (log-likelihood and fixed parameters match to numerical
    tolerance on the checked models). Do not compare quantile residuals row by row
    across packages unless you ask DRModels.jl for the plug-in convention (below).

Quantile residuals (`residuals(fit; type = :quantile)`) map each observation
through the fitted cumulative distribution `F_i`, then apply the normal quantile
function: `r_i = Φ⁻¹(u_i)`, with randomization for discrete families (Dunn &
Smyth; DHARMa / glmmTMB style). On a correctly specified model **without** random
effects, the `r_i` are approximately i.i.d. standard normal, which makes QQ-plots
and moment checks portable across families.

What “correct” means depends on which random effects enter the reference
distribution `F_i`. This page is the convention map; the [`residuals`](@ref)
docstring is the authoritative per-route list.

## Marginal (default) vs conditional (drmTMB code)

| Convention | Reference distribution | Typical residual form (Gaussian mean RE) | DRModels.jl | drmTMB `residuals(type = "quantile")` |
|---|---|---|---|---|
| **Marginal PIT** | Random effect integrated out of `F_i` | `(y − Xβ̂) / √(σ̂² + σ̂_b² C_ii)` on the exact Gaussian `phylo(1 \| g)` route | **Default** (`quantile_reference = :marginal`) | No |
| **Conditional plug-in** | `F_i` at fitted modes | `(y − Xβ̂ − û) / σ̂` | `quantile_reference = :plugin` | **Default** |
| Fixed-effect only | No modes, no integration | `(y − Xβ̂) / σ̂` | Not offered | Not offered |

Measured on the Gaussian `phylo(1 | species)` R↔Julia parity harness: the
**fits** agree (logLik to about 6e-8), but the **residual vectors** can differ
by order 1–4 depending on signal strength because the conventions differ.
Marginal residuals are nearer N(0, 1) row by row; conditional residuals are
shrunk (lower SD) because modes explain part of the variation.

!!! warning "Correlated residuals under integration"
    When `F_i` marginalises a shared random effect (phylogeny, pedigree, one
    `(1 | g)`), rows are **not** independent even under a true model. Read the
    whole set (QQ-plot, SD, simulation-based bands), not each row against N(0, 1).

## Opt-in drmTMB-style residuals in Julia

Pass `quantile_reference = :plugin` to match drmTMB's conditional quantile
residual on routes that keep per-row modes. The default `:marginal` is
unchanged.

```@example quantile_ref
using DRModels, Random, Statistics
Random.seed!(42)
n = 240; G = 30
g = repeat(1:G, inner = n ÷ G)
x = randn(n); b = 0.8 .* randn(G)
y = 0.2 .+ 0.5 .* x .+ b[g] .+ 0.5 .* randn(n)
fit = drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1)), Gaussian(); data = (; y, x, g))
r_marg = residuals(fit; type = :quantile)
r_plug = residuals(fit; type = :quantile, quantile_reference = :plugin)
(std_marg = std(r_marg), std_plug = std(r_plug), maxabsdiff = maximum(abs, r_marg .- r_plug))
```

On the measured Gaussian `(1 | g)` fixture, `:plugin` matches drmTMB to about
1e-11; `:marginal` differs by up to about 2.5 with SD nearer 1.

## Route summary (where the defaults matter)

- **No random effect:** fitted `F_i` at `μ̂_i`, `σ̂_i` — same idea as drmTMB; ≈ N(0, 1) when the model is right.
- **One mean random intercept** (`(1 | g)`, ultrametric `phylo(1 | g)` on sparse / exact routes): **marginal** — integrate `b ~ N(0, σ̂_b²)` with 32-node GHQ, or closed-form Gaussian marginal on the phylo route.
- **Random-effect SD regression** (`sd(g, …) ~ …` with a slope or correlated block): **conditional** on Laplace modes (drmTMB-aligned); SD below 1 on fixtures even when the model is true.
- **Crossed random effects, correlated slopes, a lone random slope `(0 + x | g)`:** judged with the random effects set to 0. The group-level variation stays in the residuals, so their SD is above 1 even when the model is true.
- **`temporal()` AR1 / OU:** conditional temporal residuals, not PIT.
- **`temporal()` homogeneous Toeplitz:** `type = :quantile` is already whitened, so compare it with drmTMB's `type = "pearson"`. DRModels.jl refuses `type = :pearson` for temporal fits.
- **Random effect on `sigma`:** marginal integration on log-σ for Gaussian; drmTMB conditions on log-σ modes.

Families: every response family except Tweedie. SkewNormal fits with `sd(g) ~ …` are refused. Zero-inflated and hurdle counts use the **whole mixture** CDF in the PIT.

## Accuracy limits

- 32-node GHQ for non-Gaussian mean intercepts loses accuracy when σ̂_b/σ̂ is large (see the warning in [Prediction & post-fit](prediction-and-postfit.md)).
- Continuous families are not clipped at about ±8.13: an extreme point shows its true distance, and the residual is capped (at about ±37.5) only when the tail probability underflows.
- Discrete, ordinal and atom-mixture families clamp `u` to `[eps, 1 − eps]`, so for them `|r| ≤ 8.13`.

## See also

- [Prediction, residuals & model comparison](prediction-and-postfit.md) — worked location–scale example and model comparison.
- [`residuals`](@ref) — full per-route specification in the docstring.
- [Rosetta (R ↔ Julia)](../rosetta.md) — verb mapping; deliberate parity differences.
- Twin-track context: drmTMB issue drmTMB#1568. drmTMB's help used to describe the fixed-effect-only form; it now says the residuals are conditional on the random-effect modes, as its code has always computed them.
