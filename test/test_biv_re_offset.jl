# Bivariate Gaussian with an ordinary `(1 | p | g)` pair: a large common shift of the responses
# must not change the fit. The log-likelihood is a sum of weighted quadratic forms; computed from
# uncentred moments (y'S^-1 y - 2 b'c + b'Hb) it loses every digit once the responses sit far from
# zero. The reference is a dense multivariate-normal evaluation written here, independent of the
# route's Woodbury code.
using DRModels
using Test, LinearAlgebra, Random

const _BRO_F = bf(mu1 = @formula(y1 ~ x1 + (1 | p | g)), mu2 = @formula(y2 ~ x2 + (1 | p | g)),
                  sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1), rho12 = @formula(rho12 ~ 1))

function _bro_data()
    rng = MersenneTwister(11)
    G, m = 8, 10; n = G * m
    gi = repeat(1:G, inner = m)
    x1 = randn(rng, n); x2 = randn(rng, n)
    U = randn(rng, 2, G) .* [0.8, 0.6]
    e1 = 0.7 .* randn(rng, n)
    e2 = 0.5 .* (0.4 .* e1 ./ 0.7 .+ sqrt(1 - 0.16) .* randn(rng, n))
    y1 = 1.0 .+ 0.5 .* x1 .+ U[1, gi] .+ e1
    y2 = -0.5 .+ 0.3 .* x2 .+ U[2, gi] .+ e2
    return (; g = ["g$k" for k in gi], x1, x2, y1, y2), gi
end

# Dense ML log-likelihood at the fit's own parameters (fit.means = X b, fit.scales, Sigma_g).
function _bro_dense_ll(fit, y1, y2, gi, w = ones(length(y1)))
    mu1, mu2 = fit.means[:mu1], fit.means[:mu2]
    s1, s2, ρ = fit.scales[:sigma1], fit.scales[:sigma2], fit.scales[:rho12]
    Λ = Matrix(fit.ranef.Sigma_g); tot = 0.0
    for k in unique(gi)
        r = findall(==(k), gi); nk = length(r)
        V = kron(ones(nk, nk), Λ); res = zeros(2nk)
        for (a, i) in enumerate(r)
            V[2a-1:2a, 2a-1:2a] += [s1[i]^2 ρ[i]*s1[i]*s2[i]; ρ[i]*s1[i]*s2[i] s2[i]^2]
            res[2a-1] = y1[i] - mu1[i]; res[2a] = y2[i] - mu2[i]
        end
        C = cholesky(Symmetric(V))
        tot += -0.5 * (2nk * log(2π) + logdet(C) + dot(res, C \ res))
    end
    return tot
end

@testset "bivariate (1|p|g): a large common response shift does not change the fit" begin
    d0, gi = _bro_data()
    for method in (:ML, :REML)
        f0 = drm(_BRO_F, Gaussian(); data = d0, method = method)
        for sh in (1e5, 1e7, 1e8)
            d = (; g = d0.g, x1 = d0.x1, x2 = d0.x2, y1 = d0.y1 .+ sh, y2 = d0.y2 .- sh)
            f = drm(_BRO_F, Gaussian(); data = d, method = method)
            @test f.converged
            @test f.loglik ≈ f0.loglik atol = 1e-3
            @test f.nll(f.theta) ≈ (method === :ML ? -f.loglik : -f.ml_loglik) atol = 1e-3   # stored objective takes original-scale coefficients
            # the reported ML log-likelihood is the dense multivariate-normal value at the fitted parameters
            @test f.ml_loglik ≈ _bro_dense_ll(f, d.y1, d.y2, gi) atol = 1e-3
            # only the two intercepts (theta[1], theta[3]) move with the shift; everything else is unchanged
            shift = zeros(length(f0.theta)); shift[1] = sh; shift[3] = -sh
            @test f.theta .- shift ≈ f0.theta atol = 2e-2
        end
    end
end
