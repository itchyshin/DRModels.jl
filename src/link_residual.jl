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

function _link_residual_parameter(x, label; allow_zero = false)
    x isa Real || throw(ArgumentError("$label must be a real scalar"))
    isfinite(x) && (allow_zero ? x >= 0 : x > 0) ||
        throw(DomainError(x, allow_zero ? "$label must be finite and non-negative" :
                                          "$label must be finite and strictly positive"))
    return x
end

# A positive shape can underflow to zero in a product, or be so small that
# trigamma exceeds the representable range. Neither is a usable finite variance.
function _link_residual_trigamma(x)
    isfinite(x) && x > 0 || throw(DomainError(x, "trigamma requires a finite positive shape"))
    v = trigamma(x)
    isfinite(v) && v > 0 || throw(DomainError(x, "link-scale variance is not representable"))
    return v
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

Gaussian variance and Poisson means must be finite and non-negative. The
Poisson mean is floored at `1e-12` for reporting. Beta requires `0 < μ̂ < 1`;
Beta, Gamma and NegBinomial2 require finite, strictly positive dispersion.
Arguments unused by a family's formula are ignored.

Feeds the cross-family latent correlation `ρ = λ1 λ2 / sqrt((λ1²+v1)(λ2²+v2))`.
"""
function link_residual(::Gaussian, μ̂ = 0.0; dispersion)
    _link_residual_parameter(dispersion, "Gaussian dispersion"; allow_zero = true)
    v = float(dispersion)
    isfinite(v) || throw(DomainError(dispersion, "Gaussian variance is not representable"))
    return v
end
# NB: in this shared-latent model the Gaussian axis carries its residual variance
# σ² in `v` directly — there is no separate Ψ as in GLLVM/gllvmTMB (which report 0
# for Gaussian because the residual lives in Ψ). So `v = σ²` is correct for THIS
# parameterisation; verified by the Gaussian×Gaussian ≡ rho12 parity (using 0 here
# would force ρ = 1).
function link_residual(::Poisson, μ̂; dispersion = nothing)
    _link_residual_parameter(μ̂, "Poisson mean"; allow_zero = true)
    return log1p(inv(max(μ̂, 1e-12)))
end

link_residual(::Binomial, μ̂ = 0.0; dispersion = nothing) = (π^2) / 3

function link_residual(::Beta, μ̂; dispersion)
    _link_residual_parameter(μ̂, "Beta mean")
    μ̂ < 1 || throw(DomainError(μ̂, "Beta mean must be strictly between zero and one"))
    _link_residual_parameter(dispersion, "Beta dispersion")
    a = μ̂ * dispersion
    b = (1 - μ̂) * dispersion
    v = _link_residual_trigamma(a) + _link_residual_trigamma(b)
    isfinite(v) || throw(DomainError((μ̂, dispersion), "Beta link-scale variance is not representable"))
    return v
end

function link_residual(::Gamma, μ̂ = 0.0; dispersion)
    _link_residual_parameter(dispersion, "Gamma dispersion")
    shape = inv(dispersion)
    if isinf(shape)
        # At a reciprocal overflow, trigamma(1/φ) = φ + O(φ²). The correction
        # is below floating-point resolution, but φ itself is representable.
        return float(dispersion)
    end
    return _link_residual_trigamma(shape)
end

# NB2 (log link): the lognormal-approximation distribution-specific variance term
# contributed by the size/dispersion θ, matching gllvmTMB's `nbinom2` entry.
function link_residual(::NegBinomial2, μ̂ = 0.0; dispersion)
    _link_residual_parameter(dispersion, "NegBinomial2 dispersion")
    return _link_residual_trigamma(float(dispersion))
end
