# PR #1457 review (issue #1366): the Gaussian `(1 | p | g)` mu+sigma ML Laplace value and its outer
# gradient at FIXED correlations near both boundaries, against a 256-bit reference. In the original
# coordinates the correlated prior 0.5 (va'va - 2 rho va'vb + vb'vb) / (1 - rho^2) subtracts nearly
# equal sums and multiplies the rounding error by 1 / (1 - rho^2) (~1e16 at rho = prevfloat(1.0)), so
# the Float64 objective was finite but wrong (penalty 64 vs 40 on a toy case; Laplace error 21.6).
# The reference below is independent of the package: per-group 2 x 2 damped Newton in BigFloat on
# the ORIGINAL (unwhitened) joint density, with 1 - rho^2 = sech(eta)^2, and a BigFloat central
# difference for the gradient. Data: the #1366 reproducer (80 groups of 4).
using DRModels, Test, DelimitedFiles, Logging, LinearAlgebra

# Laplace nll(θ) and the per-group modes (va, vb), θ = [β_μ (3); β_σ (2); log s_mu; log s_sigma; eta].
function _ref_musigma_corr_laplace(θ, y, Xμ, Xσ, gidx, G)
    T = BigFloat
    θb = T.(θ)
    pμ, pσ = size(Xμ, 2), size(Xσ, 2)
    mu0 = Xμ * θb[1:pμ]; eta0 = Xσ * θb[(pμ+1):(pμ+pσ)]
    c = exp(θb[pμ+pσ+1]); d = exp(θb[pμ+pσ+2]); η = θb[end]
    ρ = tanh(η)
    omr2 = 4 / (exp(η) + exp(-η))^2                     # 1 - rho^2 = sech(eta)^2, no cancellation
    P = [1 -ρ; -ρ 1] ./ omr2
    l2π = log(2 * T(π))
    rows = [findall(==(k), gidx) for k in 1:G]
    total = G * log(omr2) / 2
    va = zeros(T, G); vb = zeros(T, G)
    for k in 1:G
        function fgh(v)
            F = dot(v, P * v) / 2; g = P * v; H = copy(P)
            for i in rows[k]
                r = y[i] - mu0[i] - c * v[1]; e = eta0[i] + d * v[2]
                ie = exp(-2e); q = r * r * ie
                F += e + q / 2 + l2π / 2
                fa, fe, faa, fae, fee = -r * ie, 1 - q, ie, 2r * ie, 2q
                g += [c * fa, d * fe]
                H += [c^2*faa c*d*fae; c*d*fae d^2*fee]
            end
            return F, g, H
        end
        v = zeros(T, 2)
        F, g, H = fgh(v)
        for it in 1:500
            pd = isposdef(Symmetric(H))
            emin = (H[1, 1] + H[2, 2]) / 2 - sqrt(((H[1, 1] - H[2, 2]) / 2)^2 + H[1, 2]^2)
            λ = pd ? zero(T) : 2 * abs(emin) + 1               # shift a non-PD 2 x 2 Hessian
            step = (H + λ * I) \ g
            pd && dot(g, step) < T(1e-120) && break            # scale-free Newton decrement
            it == 500 && error("reference inner Newton did not converge (group $k)")
            t = one(T)
            while t > T(1e-30)
                Fn, gn, Hn = fgh(v .- t .* step)
                if Fn <= F
                    v = v .- t .* step; F, g, H = Fn, gn, Hn
                    break
                end
                t /= 2
            end
        end
        isposdef(Symmetric(H)) || error("reference mode is not PD (group $k)")
        total += F + logdet(H) / 2
        va[k] = v[1]; vb[k] = v[2]
    end
    return total, va, vb
end

function _ref_musigma_corr_grad(θ, args...)
    h = big"1e-25"
    θb = BigFloat.(θ)
    map(eachindex(θb)) do j
        e = zeros(BigFloat, length(θb)); e[j] = h
        (_ref_musigma_corr_laplace(θb .+ e, args...)[1] - _ref_musigma_corr_laplace(θb .- e, args...)[1]) / (2h)
    end
end

@testset "Gaussian (1|p|g) mu+sigma Laplace vs 256-bit reference near rho = +-1 (#1457)" begin
    setprecision(BigFloat, 256) do
        raw, _ = readdlm(joinpath(@__DIR__, "fixtures", "gaussian_musigma_corr_ml_near1", "data.csv"),
                         ','; header = true)
        y = Float64.(raw[:, 1]); x1 = Float64.(raw[:, 2]); x2 = Float64.(raw[:, 3]); g = String.(raw[:, 4])
        d = (; y, x1, x2, g)
        gidx, G = DRModels._group_index(g)                   # first-appearance order, as the fit
        Xμ = hcat(ones(length(y)), x1, x2); Xσ = hcat(ones(length(y)), x1)
        f = bf(@formula(y ~ x1 + x2 + (1 | p | g)), @formula(sigma ~ 1 + x1 + (1 | p | g)))
        fit = with_logger(NullLogger()) do
            drm(f, Gaussian(); data = d)
        end
        θbase = [0.5725, 0.4546, -0.3349, -0.2487, 0.385, -0.5249, -1.5076]
        ηedge = atanh(prevfloat(1.0))                      # 18.71...: tanh(eta) = prevfloat(1.0)
        for η in (1.0, 8.0, -8.0, ηedge, -ηedge)
            θ = vcat(θbase, η)
            ref, _, _ = _ref_musigma_corr_laplace(θ, y, Xμ, Xσ, gidx, G)
            val = fit.nll(θ)
            @test val < 1e17                               # not the failed-objective sentinel
            @test isapprox(val, Float64(ref); atol = 1e-6)
            gr = fit.nllgrad(zeros(length(θ)), θ)
            gref = Float64.(_ref_musigma_corr_grad(θ, y, Xμ, Xσ, gidx, G))
            @test all(isfinite, gr)
            @test isapprox(gr, gref; rtol = 1e-5, atol = 1e-5)
        end
        # reported conditional modes are on the original scale: c * va and d * vb at the estimate
        _, va, vb = _ref_musigma_corr_laplace(fit.theta, y, Xμ, Xσ, gidx, G)
        c = exp(fit.theta[6]); s = exp(fit.theta[7])
        @test isapprox(fit.ranef[:g], Float64.(c .* va); atol = 1e-6)
        @test isapprox(fit.ranef[:g_logsigma], Float64.(s .* vb); atol = 1e-6)
    end
end
