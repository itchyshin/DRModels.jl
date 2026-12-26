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

# Issue #1366, REML: the restricted Laplace value of the same model, one Laplace approximation over
# w = (va, vb, beta_mu, beta_sigma), against a 256-bit reference. The reference is independent of the
# package: a dense damped Newton in BigFloat on the ORIGINAL (unwhitened) joint density with
# 1 - rho^2 = sech(eta)^2, then F + 1/2 logdet H + (G/2) log(1 - rho^2) - (p/2) log 2pi.
# α = [log s_mu; log s_sigma; eta].
function _ref_musigma_corr_reml(α, y, Xμ, Xσ, gidx, G)
    T = BigFloat
    n = length(y); pμ, pσ = size(Xμ, 2), size(Xσ, 2); p = pμ + pσ; q = 2G + p
    c = exp(T(α[1])); d = exp(T(α[2])); η = T(α[3])
    ρ = tanh(η)
    omr2 = 4 / (exp(η) + exp(-η))^2
    l2π = log(2 * T(π))
    iμ = [vcat(gidx[i], (2G+1):(2G+pμ)) for i in 1:n]; zμ = [vcat(c, T.(Xμ[i, :])) for i in 1:n]
    ie = [vcat(G + gidx[i], (2G+pμ+1):q) for i in 1:n]; ze = [vcat(d, T.(Xσ[i, :])) for i in 1:n]
    function fgh(w; deriv = true)                          # Fv, gv, Hv: not the caller's F, g, H
        va = @view w[1:G]; vb = @view w[(G+1):2G]
        Fv = (dot(va, va) - 2ρ * dot(va, vb) + dot(vb, vb)) / (2 * omr2)
        gv = zeros(T, q); Hv = zeros(T, q, q)
        for k in 1:G
            gv[k] = (va[k] - ρ * vb[k]) / omr2; gv[G+k] = (vb[k] - ρ * va[k]) / omr2
            Hv[k, k] = 1 / omr2; Hv[G+k, G+k] = 1 / omr2
            Hv[k, G+k] = -ρ / omr2; Hv[G+k, k] = -ρ / omr2
        end
        for i in 1:n
            r = y[i] - dot(zμ[i], w[iμ[i]]); e = dot(ze[i], w[ie[i]])
            iv = exp(-2e); qq = r * r * iv
            Fv += e + qq / 2 + l2π / 2
            deriv || continue
            fa, fe, faa, fae, fee = -r * iv, 1 - qq, iv, 2r * iv, 2qq
            gv[iμ[i]] .+= fa .* zμ[i]; gv[ie[i]] .+= fe .* ze[i]
            Hv[iμ[i], iμ[i]] .+= faa .* (zμ[i] * zμ[i]')
            Hv[ie[i], ie[i]] .+= fee .* (ze[i] * ze[i]')
            Hv[iμ[i], ie[i]] .+= fae .* (zμ[i] * ze[i]')
            Hv[ie[i], iμ[i]] .+= fae .* (ze[i] * zμ[i]')
        end
        return Fv, gv, Hv
    end
    w = zeros(T, q)
    β0 = Xμ \ y
    w[(2G+1):(2G+pμ)] .= β0
    w[2G+pμ+1] = log(sqrt(sum(abs2, y - Xμ * β0) / n))
    F, g, H = fgh(w)
    for it in 1:1000
        C = cholesky(Symmetric(H); check = false)
        λ = T(1e-6)
        while !issuccess(C)                                # shift a non-PD Hessian
            C = cholesky(Symmetric(H + λ * I); check = false); λ *= 10
        end
        step = C \ g
        λ == T(1e-6) && dot(g, step) < T(1e-60) && break   # Newton decrement at a PD Hessian
        it == 1000 && error("REML reference Newton did not converge")
        t = one(T)
        while t > T(1e-30)
            Fn = fgh(w .- t .* step; deriv = false)[1]
            if Fn <= F
                w = w .- t .* step
                break
            end
            t /= 2
        end
        F, g, H = fgh(w)
    end
    return F + logdet(cholesky(Symmetric(H))) / 2 + G * log(omr2) / 2 - p * l2π / 2
end

@testset "Gaussian (1|p|g) mu+sigma REML Laplace vs 256-bit reference near rho = +-1 (#1366)" begin
    setprecision(BigFloat, 256) do
        raw, _ = readdlm(joinpath(@__DIR__, "fixtures", "gaussian_musigma_corr_ml_near1", "data.csv"),
                         ','; header = true)
        y = Float64.(raw[:, 1]); x1 = Float64.(raw[:, 2]); x2 = Float64.(raw[:, 3]); g = String.(raw[:, 4])
        gidx, G = DRModels._group_index(g)
        Xμ = hcat(ones(length(y)), x1, x2); Xσ = hcat(ones(length(y)), x1)
        p = 5; q = 2G + p
        w0 = zeros(q); w0[(2G+1):(2G+3)] .= Xμ \ y
        # the package's restricted Laplace value at a fixed α (its own joint density and mode solve)
        function pkg(α)
            joint = (w, deriv) -> DRModels._gmsc_joint_reml(y, Xμ, Xσ, gidx, G, exp(α[1]), exp(α[2]), α[3], w;
                                                            deriv = deriv)
            w, ok = DRModels._gsl_mode(joint, w0)
            ok || return NaN
            F, _, H = joint(w, true)
            return F + 0.5 * logdet(cholesky(Symmetric(H))) - 0.5 * p * log(2π)
        end
        for η in (1.0, 8.0, -8.0, 14.0, -14.0, atanh(prevfloat(1.0)))
            α = [-0.5696, -1.3839, η]
            @test isapprox(pkg(α), Float64(_ref_musigma_corr_reml(α, y, Xμ, Xσ, gidx, G)); atol = 1e-6)
        end
        # the reported REML log-likelihood is the reference value at the reported estimate
        f = bf(@formula(y ~ x1 + x2 + (1 | p | g)), @formula(sigma ~ 1 + x1 + (1 | p | g)))
        fit = with_logger(NullLogger()) do
            drm(f, Gaussian(); data = (; y, x1, x2, g), method = :REML)
        end
        ref = _ref_musigma_corr_reml(fit.theta[(p+1):(p+3)], y, Xμ, Xσ, gidx, G)
        @test isapprox(reml_loglik(fit), -Float64(ref); atol = 1e-6)
    end
end
