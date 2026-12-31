# Gaussian correlated block with coefficient SD formulas (`_fit_gaussian_ordinary_q34_sd`):
# the per-group quadratic form r'V⁻¹r is computed as a sum of squares (stacked QR), never by
# the Woodbury subtraction r'S⁻¹r − v'M⁻¹v. That subtraction cancelled catastrophically on
# `fixtures/entry_robust/gaussian_q2_x1e6_data.csv` (x scaled 1e6): at log sigma ≈ −110 the
# objective returned ≈ −1e106 (a "negative log-likelihood" no likelihood can have), and the
# optimiser ran away to it on some Julia builds and converged on others.
using DRModels, Test, LinearAlgebra, DelimitedFiles, Logging, StableRNGs

const _FXQ = joinpath(@__DIR__, "fixtures", "entry_robust")

# Dense reference: ½ Σ_g [logdet V_g + r_g'V_g⁻¹r_g] + ½ n log 2π, V_g = U_g L L'U_g' + σ²I,
# L = diag(sd_g) Lc with Lc the unit-diagonal (1 + x | g) correlation factor (theta = θ[8]).
function _q34_dense_nll(θ, y, x, z0, z1, g; TT = BigFloat)
    θ = TT.(θ); tot = zero(TT)
    Lu = [one(TT) zero(TT); θ[8] one(TT)]
    Lc = Diagonal(1 ./ sqrt.(diag(Lu * Lu'))) * Lu
    for gg in unique(g)
        idx = findall(==(gg), g); n = length(idx)
        sd1 = exp(θ[4] + θ[5] * TT(z0[idx[1]])); sd2 = exp(θ[6] + θ[7] * TT(z1[idx[1]]))
        Lg = Diagonal([sd1, sd2]) * Lc
        U = [ones(TT, n) TT.(x[idx])]
        C = cholesky(Symmetric(U * Lg * Lg' * U' + exp(2 * θ[3]) * I))
        r = TT.(y[idx]) .- θ[1] .- θ[2] .* TT.(x[idx])
        tot += (logdet(C) + dot(r, C \ r)) / 2 + n * log(2 * TT(π)) / 2
    end
    return Float64(tot)
end

@testset "q2 sd() block objective: quadratic form is a sum of squares (x scaled 1e6)" begin
    raw, hdr = readdlm(joinpath(_FXQ, "gaussian_q2_x1e6_data.csv"), ','; header = true)
    col(n) = raw[:, findfirst(==(n), String.(vec(hdr)))]
    d = (; y = Float64.(col("y")), x = Float64.(col("x")), z0 = Float64.(col("z0")),
         z1 = Float64.(col("z1")), g = string.(col("g")))
    f = Logging.with_logger(Logging.NullLogger()) do
        drm(bf(@formula(y ~ x + (1 + x | g)), @formula(sigma ~ 1),
               @formula(sd(g, coef(intercept)) ~ z0), @formula(sd(g, coef(x)) ~ z1)),
            Gaussian(); data = d)
    end
    setprecision(BigFloat, 2048) do
        # the point a Julia 1.13.4 run stopped at (slope 2.4e6, log sigma −110): the old objective
        # returned about −1.3e106 here; the exact value is about +4.8e96
        θrun = [3.4226338208844846, 2.4076571066029207e6, -109.83229016376707, -7.601629695372066,
                22.72307279631606, -27.988104586470687, 1.3655356955534907, 6.067157991751577]
        ref = _q34_dense_nll(θrun, d.y, d.x, d.z0, d.z1, d.g)
        v = f.nll(θrun)
        @test ref > 1e90
        @test v > 0
        @test isapprox(v, ref; rtol = 1e-2)
        # sigma driven further down along the same ray: still large and positive, never negative
        for ls in (-60.0, -150.0, -300.0)
            θs = copy(θrun); θs[3] = ls
            @test f.nll(θs) > 0
        end
        # at the fitted point the objective agrees with the dense marginal to rounding
        @test isapprox(f.nll(f.theta), _q34_dense_nll(f.theta, d.y, d.x, d.z0, d.z1, d.g); rtol = 1e-10)
    end
    @test isfinite(f.loglik)
    @test abs(f.loglik) < 1e15                         # no stored runaway value
    @test f.loglik < 0                                 # 192 rows: a density this tight is impossible
end

@testset "q3 sd() block objective matches a dense marginal across scales" begin
    rng = StableRNG(1209)
    G, m = 8, 6
    g = repeat(["g$k" for k in 1:G], inner = m)
    x = randn(rng, G * m); z = randn(rng, G * m)
    w = repeat(randn(rng, G), inner = m)
    y = 0.5 .+ 0.3 .* x .- 0.2 .* z .+ repeat(randn(rng, G), inner = m) .+ 0.4 .* randn(rng, G * m)
    d = (; y, x, z, w, g)
    f = Logging.with_logger(Logging.NullLogger()) do
        drm(bf(@formula(y ~ x + z + (1 + x + z | g)), @formula(sigma ~ 1),
               @formula(sd(g, coef(x)) ~ w)), Gaussian(); data = d)
    end
    @test isfinite(f.loglik)
    # θ layout: mu (3), sigma (1), sd intercept (1), sd x (2), sd z (1), theta (3)
    @test length(f.theta) == 11
    function dense(θ)
        tot = 0.0
        Lu = [1.0 0 0; θ[9] 1.0 0; θ[10] θ[11] 1.0]
        Lc = Diagonal(1 ./ sqrt.(diag(Lu * Lu'))) * Lu
        for gg in unique(g)
            idx = findall(==(gg), g); n = length(idx)
            sds = [exp(θ[5]), exp(θ[6] + θ[7] * w[idx[1]]), exp(θ[8])]
            Lg = Diagonal(sds) * Lc
            U = [ones(n) x[idx] z[idx]]
            C = cholesky(Symmetric(U * Lg * Lg' * U' + exp(2 * θ[4]) * I))
            r = y[idx] .- θ[1] .- θ[2] .* x[idx] .- θ[3] .* z[idx]
            tot += (logdet(C) + dot(r, C \ r)) / 2 + n * log(2π) / 2
        end
        return tot
    end
    @test isapprox(f.nll(f.theta), dense(f.theta); rtol = 1e-10)
    for ls in (-3.0, 0.0, 2.0)
        θs = copy(f.theta); θs[4] = ls
        @test isapprox(f.nll(θs), dense(θs); rtol = 1e-8)
    end
end
