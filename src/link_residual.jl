# link_residual.jl — distribution-specific observation variance on the link/latent
# scale (σ²_d), used to standardise CROSS-FAMILY latent correlations onto a common
# scale. Sources: Nakagawa & Schielzeth (2010); gllvmTMB `link_residual_per_trait`
# (R/extract-sigma.R). Reporting only — never enters the fit objective.
#
# The cross-family bivariate model (see `mixed_family.jl`) puts a shared latent on
# both axes: η_k = X_k β_k + λ_k u, u ~ N(0,1). The latent-scale variance of axis k
# is λ_k² + v_k, where v_k = link_residual(family_k, …) is the family's own
# observation-level variance on its link scale, and the cross-axis covariance is
# λ1 λ2. Hence the rotation-invariant latent-scale correlation is
#     ρ = λ1 λ2 / sqrt((λ1² + v1) (λ2² + v2)).

# A variance or mean outside its range has no meaning and is refused. NaN and the
# limits 0 and Inf pass through: optimiser, profile and bootstrap trial points
# reach them.
function _link_residual_parameter(x, label; upper = Inf)
    x isa Real || throw(ArgumentError("$label must be a real scalar"))
    (x < 0 || x > upper) && throw(DomainError(x, "$label is outside its range"))
    return x
end

# Dispersion or precision of Beta, Gamma and NegBinomial2. The limits 0 and Inf
# give the limiting variance (Inf or 0).
function _link_residual_dispersion(x, label)
    x isa Real || throw(ArgumentError("$label must be a real scalar"))
    signbit(x) && !isnan(x) && throw(DomainError(x, "$label must be non-negative"))
    return float(x)
end

"""
    link_residual(fam, μ̂; dispersion) -> Float64

Distribution-specific observation variance `v` of `fam` on its link (latent) scale.

- `Gaussian`     → `dispersion` (residual variance σ²); identity link.
- `Poisson`      → `log(1 + 1/μ̂)`; log link (`μ̂` a representative fitted mean).
- `Binomial`     → `π²/3`; logit link (distribution-free).
- `Beta`         → `trigamma(μ̂ φ) + trigamma((1-μ̂) φ)`; logit link, `dispersion = φ`.
- `Gamma`        → `trigamma(1/φ)`; log link, `dispersion = φ` (the variance σ²).
- `NegBinomial2` → `trigamma(θ)`; log link, `dispersion = θ` (the size/dispersion).

A negative Gaussian variance, Poisson mean or dispersion, and a Beta mean outside
`[0, 1]`, are refused. The Poisson mean is floored at `1e-12` for reporting. `NaN`
propagates and the limits 0 and `Inf` give the limiting variance. Arguments unused
by a family's formula are ignored.

Feeds the cross-family latent correlation `ρ = λ1 λ2 / sqrt((λ1²+v1)(λ2²+v2))`.
"""
function link_residual(::Gaussian, μ̂ = 0.0; dispersion)
    _link_residual_parameter(dispersion, "Gaussian dispersion")
    return float(dispersion)
end
# NB: in this shared-latent model the Gaussian axis carries its residual variance
# σ² in `v` directly — there is no separate Ψ as in GLLVM/gllvmTMB (which report 0
# for Gaussian because the residual lives in Ψ). So `v = σ²` is correct for THIS
# parameterisation; verified by the Gaussian×Gaussian ≡ rho12 parity (using 0 here
# would force ρ = 1).
function link_residual(::Poisson, μ̂; dispersion = nothing)
    _link_residual_parameter(μ̂, "Poisson mean")
    return log1p(inv(max(μ̂, 1e-12)))
end

link_residual(::Binomial, μ̂ = 0.0; dispersion = nothing) = (π^2) / 3

function link_residual(::Beta, μ̂; dispersion)
    _link_residual_parameter(μ̂, "Beta mean"; upper = 1)
    φ = _link_residual_dispersion(dispersion, "Beta dispersion")
    return trigamma(μ̂ * φ) + trigamma((1 - μ̂) * φ)
end

function link_residual(::Gamma, μ̂ = 0.0; dispersion)
    φ = _link_residual_dispersion(dispersion, "Gamma dispersion")
    shape = inv(φ)
    # At a reciprocal overflow, trigamma(1/φ) = φ + O(φ²). The correction is
    # below floating-point resolution, but φ itself is representable.
    return isinf(shape) ? φ : trigamma(shape)
end

# NB2 (log link): the lognormal-approximation distribution-specific variance term
# contributed by the size/dispersion θ, matching gllvmTMB's `nbinom2` entry.
link_residual(::NegBinomial2, μ̂ = 0.0; dispersion) =
    trigamma(_link_residual_dispersion(dispersion, "NegBinomial2 dispersion"))
