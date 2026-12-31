# Variance ratios (heritability / repeatability / icc) on the Gaussian
# location-scale phylo route: `y ~ x + phylo(1 | g)`, `sigma ~ phylo(1 | g)`.
#
# The route stores the 2 x 2 phylo covariance outside `:resd` (coupled block:
# `:recov` = [log L11, log L22, L21], Λ = L Lᵀ; separate block: `:resd_mu`,
# `:resd_sigma`), so the accessors used to refuse these fits ("no structured
# variance components found"). drmTMB's definition, with the scale field b_g on
# log σ of variance ω² = Λ22 at the tips:
#
#   h² = σ_a² / (σ_a² + E[σ²]),  E[σ²] = exp(2 b₀ + 2 ω²),  σ_a² = Λ11,
#
# with the delta-method SE through the FULL working θ (log L11, log L22, L21, b₀).
#
# Reference: drmTMB 0.9.0 (origin/main) on Totoro, the deterministic fixture
# below, ML: logLik = -186.455652500812; heritability = repeatability = icc:
# estimate 0.3586, se 0.1235, 95% Wald CI [0.1166, 0.6006] (printed to 4 dp).
#
# This fixture's ML optimum puts the mean-scale phylo correlation on drmTMB's bound
# (|cor| = 0.999999; Julia `convergence_status` :boundary, drmTMB reports
# "converged"; see NOTES-decision.md). `vcov(fit)` is NaN there and stays NaN. The
# delta SE uses the covariance with the correlation held at the bound
# (`scales[:phylo_vcov_cor_fixed]`), the block of drmTMB's sdreport covariance its
# delta method reads, so it reproduces drmTMB's SE.
using DRModels
using Test, LinearAlgebra, Logging
import ForwardDiff

const _CPH = DRModels
const _CPH_TREE = "(((t1:0.4,t2:0.4):0.3,(t3:0.4,t4:0.4):0.3):0.3," *
                  "((t5:0.4,t6:0.4):0.3,(t7:0.4,t8:0.4):0.3):0.3);"
# The same tree with every branch doubled (height 2): an exact reparameterisation.
const _CPH_TREE2 = replace(_CPH_TREE, r":[0-9.]+" => m -> ":" * repr(2 * parse(Float64, m[2:end])))
const _CPH_SLOW = get(ENV, "DRM_SLOW_TESTS", "0") == "1"
const _CPH_FORM = bf(@formula(y ~ x + phylo(1 | g)), @formula(sigma ~ phylo(1 | g)))
const _CPH_ML_FIT = Ref{Any}(nothing)

function _cph_data()
    i = 1:224
    gi = (i .- 1) .÷ 28 .+ 1
    j = (i .- 1) .% 28 .+ 1
    g = "t" .* string.(gi)
    x = sin.(0.73 .* j)
    a = [-0.7, -0.5, -0.2, 0.0, 0.3, 0.5, 0.6, 0.8]
    b = [-0.25, -0.15, -0.05, 0.05, 0.1, 0.15, 0.2, 0.25]
    y = 1.2 .+ 0.47 .* x .+ a[gi] .+
        exp.(-0.3 .+ b[gi]) .* (0.8 .* cos.(0.31 .* j) .+ 0.5 .* sin.(1.13 .* j))
    return (y = collect(Float64, y), x = collect(Float64, x), g = collect(String, g))
end

# The coupled ML fit on the unit-height tree, fitted once and shared by the testsets.
function _cph_ml_fit()
    _CPH_ML_FIT[] === nothing &&
        (_CPH_ML_FIT[] = drm(_CPH_FORM, Gaussian(); data = _cph_data(), tree = _CPH_TREE,
                             phylo_coupled = true))
    return _CPH_ML_FIT[]
end

# h² from the coupled block's working parameters, written out independently of
# src/heritability.jl. `c` is the tip variance of a unit-SD field (tree height).
function _cph_ratio_coupled(θ, iσ, r; c = 1.0)
    σa2 = c * exp(2 * θ[r[1]])                       # Λ11 = L11²
    ω2 = c * (θ[r[3]]^2 + exp(2 * θ[r[2]]))          # Λ22 = L21² + L22²
    return σa2 / (σa2 + exp(2 * θ[iσ] + 2 * ω2))
end

@testset "coupled phylo location-scale: h² = R = ICC matches drmTMB 0.9.0 (ML)" begin
    fit = _cph_ml_fit()
    @test fit.converged
    # Same model and optimum as the drmTMB reference fit.
    @test loglik(fit) ≈ -186.455652500812 atol = 1e-4
    @test _CPH._glsp_ratio_kind(fit) === :coupled

    # Layout: the mean log SD is the component, log L22 a scale log SD, L21 a raw
    # loading onto the scale axis; unit-height tree, so no tip rescaling.
    ib = Dict(fit.blocks)
    r = ib[:recov]; iσ = only(ib[:sigma])
    comps, resid, omega, omega_raw, logc = _CPH._variance_component_indices(fit)
    @test comps == [:g => r[1]]
    @test resid == iσ
    @test omega == [r[2]] && omega_raw == [r[3]]
    @test logc == 0.0

    θ = coef(fit)
    # The ML optimum is on drmTMB's correlation bound. The reported status and the
    # (absent) Wald covariance are unchanged by the variance-ratio work.
    @test _CPH._glsp_on_cor_bound(fit)
    @test abs(fit.scales[:lambda_cor][1]) ≈ _CPH._GLSP_COR_CAP atol = 1e-9
    @test convergence_status(fit) === :boundary
    @test all(isnan, vcov(fit))
    # The covariance with the correlation held at the bound: finite, symmetric,
    # positive semi-definite, and one short of full rank (log L22 and L21 move together
    # along the bound: d L21 = L21 · d log L22, so [0,…, -L21, 1] is in its null space).
    @test haskey(fit.scales, :phylo_vcov_cor_fixed)
    V = _CPH._glsp_bound_ratio_vcov(fit)
    @test V !== nothing
    V === nothing && (V = fill(NaN, length(θ), length(θ)))   # keep the remaining checks reporting
    @test all(isfinite, V) && V == V'
    if all(isfinite, V)
        @test minimum(eigvals(Symmetric(V))) >= -1e-10 * maximum(abs, V)
        nvec = zeros(length(θ)); nvec[r[2]] = -θ[r[3]]; nvec[r[3]] = 1.0
        @test norm(V * nvec) <= 1e-8 * norm(V)
        @test all(>(0), diag(V)[vcat(ib[:mu], iσ, r[1], r[2])])
    end
    # Bookkeeping: never a distributional parameter.
    @test _CPH._scales_bookkeeping_key(:phylo_vcov_cor_fixed)
    s1 = sigma(fit)
    @test !(s1 isa AbstractDict) || !haskey(s1, :phylo_vcov_cor_fixed)
    # Λ11 and Λ22 agree with the SDs the route reports.
    @test exp(θ[r[1]]) ≈ fit.scales[:lambda_sd_mu][1] rtol = 1e-10
    @test sqrt(θ[r[3]]^2 + exp(2 * θ[r[2]])) ≈ fit.scales[:lambda_sd_sigma][1] rtol = 1e-10

    gfun = t -> _cph_ratio_coupled(t, iσ, r)
    h_hand = gfun(θ)
    ∇ = ForwardDiff.gradient(gfun, θ)
    se_hand = sqrt(dot(∇, V * ∇))
    # The ratio depends on L21 (through ω²), so the coupled loading is in the delta method.
    @test abs(∇[r[3]]) > 0
    @test all(iszero, ∇[ib[:mu]])

    h = heritability(fit)
    R = repeatability(fit)
    Ic = icc(fit)
    @test h.method === :delta && h.status === :ok
    @test h.estimate ≈ h_hand atol = 1e-12
    @test h.se ≈ se_hand rtol = 1e-8
    @test h.ci.lower ≈ h.estimate - 1.959963984540054 * h.se atol = 1e-10
    @test h.ci.upper ≈ h.estimate + 1.959963984540054 * h.se atol = 1e-10
    # One component: the three accessors coincide.
    for o in (R, Ic)
        @test o.estimate == h.estimate
        @test o.se == h.se
        @test o.ci == h.ci
    end
    @test heritability(fit; component = :g).estimate == h.estimate
    @test_throws ErrorException heritability(fit; component = :nope)

    # drmTMB 0.9.0 reference (printed to 4 decimals).
    for o in (h, R, Ic)
        @test o.estimate ≈ 0.3586 atol = 5e-4
        @test o.se ≈ 0.1235 atol = 1e-3
        @test o.ci.lower ≈ 0.1166 atol = 1e-3
        @test o.ci.upper ≈ 0.6006 atol = 1e-3
        @test o.status === :ok
    end

    # 90% interval: same estimate and SE, narrower.
    h90 = heritability(fit; level = 0.90)
    @test h90.estimate == h.estimate && h90.se == h.se
    @test h.ci.lower < h90.ci.lower < h90.ci.upper < h.ci.upper

    # On the bound the profile re-fits cannot keep to it (drmTMB has no profile
    # interval for these ratios either): refused, before any optimisation.
    for acc in (heritability, repeatability, icc)
        err = try acc(fit; method = :profile); nothing catch e; e end
        @test err isa ArgumentError
        @test occursin("on its bound", sprint(showerror, err))
    end
end

@testset "coupled phylo location-scale: tree height is a reparameterisation" begin
    # Doubling every branch changes the raw-scale SDs by 1/√2 but not the model: the
    # ratio is taken at the tips (drmTMB's correlation-scale SD), so it is unchanged.
    d = _cph_data()
    f1 = _cph_ml_fit()
    # (the route warns that the height-2 tree is not of unit height; that is expected)
    f2 = with_logger(NullLogger()) do
        drm(_CPH_FORM, Gaussian(); data = d, tree = _CPH_TREE2, phylo_coupled = true)
    end
    @test f2.scales[:phylo_tree_height] ≈ [2.0] rtol = 1e-10
    @test !haskey(f1.scales, :phylo_tree_height)
    @test loglik(f2) ≈ loglik(f1) atol = 1e-6
    @test _CPH._glsp_on_cor_bound(f2) == _CPH._glsp_on_cor_bound(f1)
    h1 = heritability(f1); h2 = heritability(f2)
    @test h2.estimate ≈ h1.estimate atol = 1e-6
    @test h2.se ≈ h1.se rtol = 1e-4
    ib = Dict(f2.blocks)
    @test h2.estimate ≈ _cph_ratio_coupled(coef(f2), only(ib[:sigma]), ib[:recov]; c = 2.0) atol = 1e-12
    # The height is bookkeeping, not a distributional parameter.
    @test _CPH._scales_bookkeeping_key(:phylo_tree_height)
    s2 = sigma(f2)
    @test !(s2 isa AbstractDict) || !haskey(s2, :phylo_tree_height)
end

@testset "coupled phylo location-scale: REML (delta works, profile refuses)" begin
    d = _cph_data()
    fit = drm(_CPH_FORM, Gaussian(); data = d, tree = _CPH_TREE, phylo_coupled = true,
              method = :REML)
    @test fit.estim_method === :REML
    ib = Dict(fit.blocks)
    h = heritability(fit)
    @test h.estimate ≈ _cph_ratio_coupled(coef(fit), only(ib[:sigma]), ib[:recov]) atol = 1e-12
    @test 0 < h.estimate < 1
    @test repeatability(fit).estimate == h.estimate == icc(fit).estimate
    if isfinite(h.se)
        @test h.se > 0
        @test 0 <= h.ci.lower < h.estimate < h.ci.upper <= 1
    else
        @test h.status === :vcov_unavailable
    end
    for acc in (heritability, repeatability, icc)
        @test_throws ArgumentError acc(fit; method = :profile)
    end
end

@testset "separate phylo location-scale block: ω = exp(log sd_sigma)" begin
    d = _cph_data()
    fit = drm(_CPH_FORM, Gaussian(); data = d, tree = _CPH_TREE)   # default: separate
    @test _CPH._glsp_ratio_kind(fit) === :separate
    ib = Dict(fit.blocks)
    θ = coef(fit); iσ = only(ib[:sigma])
    im = only(ib[:resd_mu]); is = only(ib[:resd_sigma])
    comps, resid, omega, omega_raw, logc = _CPH._variance_component_indices(fit)
    @test comps == [:g => im] && resid == iσ && omega == [is] && isempty(omega_raw)
    gfun = t -> (σa2 = exp(2 * t[im]); σa2 / (σa2 + exp(2 * t[iσ] + 2 * exp(2 * t[is]))))
    h = heritability(fit)
    @test h.estimate ≈ gfun(θ) atol = 1e-12
    if all(isfinite, vcov(fit))
        ∇ = ForwardDiff.gradient(gfun, θ)
        @test h.se ≈ sqrt(dot(∇, vcov(fit) * ∇)) rtol = 1e-8
    end
    @test icc(fit).estimate == h.estimate == repeatability(fit).estimate
    # The separate block has no correlation, so no correlation bound: a true profile
    # interval re-maximises the ML likelihood at each fixed ratio (a handful of
    # Nelder-Mead re-fits of the Laplace objective).
    @test !_CPH._glsp_on_cor_bound(fit)
    if _CPH_SLOW
        hp = heritability(fit; method = :profile)
        @test hp.method === :profile
        @test hp.estimate ≈ h.estimate atol = 1e-12
        @test 0 <= hp.ci.lower < hp.estimate < hp.ci.upper <= 1
        @test hp.status in (:ok, :profile_edge)
        @test repeatability(fit; method = :profile).ci.lower ≈ hp.ci.lower atol = 1e-6
    end
end

# ---- exact algebra and refusals on hand-built fits (no optimisation) ----------
function _cph_fake(blocks, names, θ; scales_extra = Dict{Symbol,Vector{Float64}}(), V = nothing)
    n = 40
    yobs = [sin(0.37k) + 0.1k / n for k in 1:n]
    iσ = first(last(blocks[findfirst(p -> first(p) === :sigma, blocks)]))
    scales = Dict{Symbol,Vector{Float64}}(:sigma => fill(exp(θ[iσ]), n),
                                          :lambda_sd_mu => [0.5], :lambda_sd_sigma => [0.2],
                                          :lambda_cor => [0.1])
    merge!(scales, scales_extra)
    p = length(θ)
    V === nothing && (V = Matrix(0.01I, p, p) .+ 0.001)
    return _CPH.DrmFit(Gaussian(), blocks, names, θ, V, -10.0, n, true,
                       Dict(:mu => fill(1.0, n)), Dict(:mu => yobs), scales)
end

@testset "location-scale phylo ratio: tip scaling and refusals (hand-built fits)" begin
    blocks = Pair{Symbol,UnitRange{Int}}[:mu => 1:2, :sigma => 3:3, :recov => 4:6]
    names = Pair{Symbol,Vector{String}}[:mu => ["(Intercept)", "x"], :sigma => ["(Intercept)"],
                                        :recov => ["sp:L11", "sp:L22", "sp:L21"]]
    θ = [1.2, 0.47, -0.35, log(0.5), log(0.12), 0.05]
    f1 = _cph_fake(blocks, names, θ)
    f4 = _cph_fake(blocks, names, θ; scales_extra = Dict(:phylo_tree_height => [4.0]))
    @test heritability(f1).estimate ≈ _cph_ratio_coupled(θ, 3, 4:6) atol = 1e-14
    @test heritability(f4).estimate ≈ _cph_ratio_coupled(θ, 3, 4:6; c = 4.0) atol = 1e-14
    @test heritability(f1; component = :sp).estimate == heritability(f1).estimate
    # Delta SE through all four working parameters, with the full covariance.
    for (f, c) in ((f1, 1.0), (f4, 4.0))
        gf = t -> _cph_ratio_coupled(t, 3, 4:6; c = c)
        ∇ = ForwardDiff.gradient(gf, θ)
        @test heritability(f).se ≈ sqrt(dot(∇, f.vcov * ∇)) rtol = 1e-10
    end

    # The route records the height when it maps a fit back to the raw tree (#952).
    fr = _CPH._glsp_unscale_fit(f1, 4.0, nothing)
    @test fr.scales[:phylo_tree_height] == [4.0]
    @test !haskey(f1.scales, :phylo_tree_height)        # the input fit is not mutated
    # Fitted on the unit tree and mapped back: the tip-scale ratio is unchanged.
    @test heritability(fr).estimate ≈ heritability(f1).estimate atol = 1e-12

    # A `sigma` formula with fixed covariates: E[σ²] is not a single scalar.
    bh = Pair{Symbol,UnitRange{Int}}[:mu => 1:2, :sigma => 3:4, :recov => 5:7]
    nh = Pair{Symbol,Vector{String}}[:mu => ["(Intercept)", "x"], :sigma => ["(Intercept)", "z"],
                                     :recov => ["sp:L11", "sp:L22", "sp:L21"]]
    θh = [1.2, 0.47, -0.35, 0.1, log(0.5), log(0.12), 0.05]
    fh = _cph_fake(bh, nh, θh)
    for acc in (heritability, repeatability, icc)
        err = try acc(fh); nothing catch e; e end
        @test err isa ErrorException
        @test occursin("intercept only", sprint(showerror, err))
    end

    # `phylo(1 | g)` on sigma only (asymmetric block): no mean component.
    ba = Pair{Symbol,UnitRange{Int}}[:mu => 1:2, :sigma => 3:3, :resd_sigma => 4:4]
    na = Pair{Symbol,Vector{String}}[:mu => ["(Intercept)", "x"], :sigma => ["(Intercept)"],
                                     :resd_sigma => ["sp:sd_sigma"]]
    fa = _cph_fake(ba, na, [1.2, 0.47, -0.35, log(0.2)])
    @test _CPH._glsp_ratio_kind(fa) === :asymmetric
    for acc in (heritability, repeatability, icc)
        err = try acc(fa); nothing catch e; e end
        @test err isa ErrorException
        @test occursin("only on the scale", sprint(showerror, err))
    end

    # A `:recov` triple without the route's `:lambda_cor` record (e.g. a random
    # slope `(1 + x | g)`, which shares the L11/L22/L21 names) is not this layout.
    fo = _cph_fake(blocks, names, θ)
    delete!(fo.scales, :lambda_cor)
    @test _CPH._glsp_ratio_kind(fo) === nothing
    @test _CPH._glsp_ratio_layout(fo) === nothing
end

@testset "coupled phylo on the correlation bound: bound-fixed covariance (exact algebra)" begin
    # `_glsp_coupled_edge_vcov` on a quadratic bound objective: its Hessian is A, so the
    # result is J A⁻¹ Jᵀ exactly, with x = [β₁, β₂, log sd_μ, log sd_σ] and the public
    # order [β₁, β₂, log L11, log L22, L21], L22 = sd_σ√(1 - c²), L21 = c·sd_σ.
    p = 2
    A = [4.0 0.5 0.2 0.1; 0.5 3.0 0.3 0.2; 0.2 0.3 2.0 0.4; 0.1 0.2 0.4 1.5]
    m = [0.3, -0.2, log(0.6), log(0.25)]
    fq = x -> 0.5 * dot(x .- m, A * (x .- m)) + 7.0
    for sgn in (1.0, -1.0)
        c = sgn * _CPH._GLSP_COR_CAP
        J = zeros(5, 4)
        J[1, 1] = J[2, 2] = J[3, 3] = 1.0
        J[4, 4] = 1.0
        J[5, 4] = c * exp(m[4])
        Vq = _CPH._glsp_coupled_edge_vcov(fq, m, sgn, p)
        @test Vq !== nothing
        @test Vq ≈ J * inv(A) * J' rtol = 1e-5
        @test Vq == Vq'
    end
    # Not positive definite, wrong length, or not finite: no covariance.
    @test _CPH._glsp_coupled_edge_vcov(x -> -fq(x), m, 1.0, p) === nothing
    @test _CPH._glsp_coupled_edge_vcov(fq, m[1:3], 1.0, p) === nothing
    @test _CPH._glsp_coupled_edge_vcov(x -> Inf, m, 1.0, p) === nothing

    # A hand-built coupled fit on the bound: NaN `vcov`, the bound-fixed covariance in
    # `scales`. The delta SE runs through it.
    blocks = Pair{Symbol,UnitRange{Int}}[:mu => 1:2, :sigma => 3:3, :recov => 4:6]
    names = Pair{Symbol,Vector{String}}[:mu => ["(Intercept)", "x"], :sigma => ["(Intercept)"],
                                        :recov => ["sp:L11", "sp:L22", "sp:L21"]]
    cap = _CPH._GLSP_COR_CAP
    sdσ = 0.3
    θ = [1.2, 0.47, -0.35, log(0.5), log(sdσ) + 0.5 * log1p(-cap^2), cap * sdσ]
    # A rank-5 covariance of the public coordinates, built from a 5 x 5 one in
    # [β₁, β₂, b₀, log sd_μ, log sd_σ] as the route builds it.
    Vx = [0.02 0.002 0.001 0.0 0.001; 0.002 0.03 0.0 0.001 0.0; 0.001 0.0 0.01 0.002 0.003;
          0.0 0.001 0.002 0.08 0.01; 0.001 0.0 0.003 0.01 0.05]
    Jb = zeros(6, 5)
    Jb[1, 1] = Jb[2, 2] = Jb[3, 3] = Jb[4, 4] = 1.0
    Jb[5, 5] = 1.0; Jb[6, 5] = cap * sdσ
    Vb = Jb * Vx * Jb'
    Vnan = fill(NaN, 6, 6)
    onb = Dict(:lambda_cor => [cap], :phylo_vcov_cor_fixed => vec(Vb))
    fb = _cph_fake(blocks, names, θ; scales_extra = onb, V = Vnan)
    @test _CPH._glsp_on_cor_bound(fb)
    @test _CPH._glsp_bound_ratio_vcov(fb) == Vb
    gb = t -> _cph_ratio_coupled(t, 3, 4:6)
    ∇b = ForwardDiff.gradient(gb, θ)
    hb = heritability(fb)
    @test hb.estimate ≈ gb(θ) atol = 1e-14
    @test hb.se ≈ sqrt(dot(∇b, Vb * ∇b)) rtol = 1e-10
    @test hb.ci.lower ≈ max(0.0, hb.estimate - 1.959963984540054 * hb.se) atol = 1e-12
    # The same SE from the 5 coordinates the bound leaves free (chain rule through Jb):
    # the ratio is a function of (log sd_μ, log sd_σ, b₀) only, as in drmTMB.
    hx = x -> (σa2 = exp(2 * x[4]); σa2 / (σa2 + exp(2 * x[3] + 2 * exp(2 * x[5]))))
    xb = [θ[1], θ[2], θ[3], θ[4], log(sdσ)]
    @test hx(xb) ≈ hb.estimate rtol = 1e-12
    ∇x = ForwardDiff.gradient(hx, xb)
    @test hb.se ≈ sqrt(dot(∇x, Vx * ∇x)) rtol = 1e-8
    @test icc(fb).se == hb.se == repeatability(fb).se
    for acc in (heritability, repeatability, icc)
        err = try acc(fb; method = :profile); nothing catch e; e end
        @test err isa ArgumentError
        @test occursin("on its bound", sprint(showerror, err))
    end

    # Mapped back to a tree of height 4: the stored covariance takes the same Jacobian
    # as `vcov` (L21 scaled by 1/2), and the tip-scale ratio and its SE do not move.
    fr = _CPH._glsp_unscale_fit(fb, 4.0, nothing)
    Jr = ones(6); Jr[6] = 0.5
    @test reshape(fr.scales[:phylo_vcov_cor_fixed], 6, 6) ≈ Vb .* (Jr * Jr') rtol = 1e-14
    @test all(isnan, fr.vcov)
    @test heritability(fr).estimate ≈ hb.estimate atol = 1e-12
    @test heritability(fr).se ≈ hb.se rtol = 1e-10

    # Without the stored covariance a NaN `vcov` still gives no SE (unchanged contract).
    fn = _cph_fake(blocks, names, θ; scales_extra = Dict(:lambda_cor => [cap]), V = Vnan)
    hn = heritability(fn)
    @test !isfinite(hn.se) && isnan(hn.ci.lower) && isnan(hn.ci.upper)
    @test hn.status in (:vcov_unavailable, :not_converged)
    # A finite Wald covariance wins over the stored one.
    ff = _cph_fake(blocks, names, θ; scales_extra = onb)
    @test _CPH._glsp_bound_ratio_vcov(ff) === nothing
    @test heritability(ff).se ≈ sqrt(dot(∇b, ff.vcov * ∇b)) rtol = 1e-10
    # A stored covariance of the wrong size is ignored.
    fw = _cph_fake(blocks, names, θ; V = Vnan,
                   scales_extra = Dict(:lambda_cor => [cap], :phylo_vcov_cor_fixed => vec(Vx)))
    @test _CPH._glsp_bound_ratio_vcov(fw) === nothing
    @test !isfinite(heritability(fw).se)
    # An interior coupled fit is not on the bound and keeps `method = :profile`
    # (it gets past the refusal and needs the stored objective, which a hand-built
    # fit does not carry).
    @test !_CPH._glsp_on_cor_bound(_cph_fake(blocks, names, θ))
    @test _CPH._refuse_glsp_profile(_cph_fake(blocks, names, θ), :profile, "heritability") === nothing
end
