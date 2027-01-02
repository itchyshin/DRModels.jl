# Parity, boundary, SE, and control tests for `src/sigma_ranef_blocks_laplace.jl`:
# Gaussian `mu (1|g) + sigma (1|h)` (interior and zero-SD boundary), sibling Gaussian
# sigma-RE shapes, and non-Gaussian `sigma ~ ... + (1|h)` routes (LogNormal, Gamma,
# NegBinomial2, BetaBinomial), verified against an independent Laplace marginal
# log-likelihood and central-FD observed information evaluator.
using DRModels, Test, LinearAlgebra, Statistics, ForwardDiff, SpecialFunctions, DelimitedFiles
import Distributions

function _indep_obs_nll(::Gaussian, y, lin, eta)
    s = exp(eta)
    return 0.5 * log(2π) + eta + 0.5 * ((y - lin) / s)^2
end
function _indep_obs_nll(::LogNormal, y, lin, eta)
    s = exp(eta)
    ly = log(y)
    return 0.5 * log(2π) + eta + ly + 0.5 * ((ly - lin) / s)^2
end
function _indep_obs_nll(::Gamma, y, lin, eta)
    mu = exp(lin)
    k = exp(-2 * eta)
    return -(k * log(k) - loggamma(k) + (k - 1) * log(y) - k * lin - k * y / mu)
end
function _indep_obs_nll(::NegBinomial2, y, lin, eta)
    mu = exp(lin)
    r = exp(-2 * eta)
    return -(loggamma(y + r) - loggamma(r) - loggamma(y + 1) +
             r * (log(r) - log(r + mu)) + y * (lin - log(r + mu)))
end
function _indep_obs_nll(::BetaBinomial, yt::Tuple, lin, eta)
    k, n = yt
    p = 1 / (1 + exp(-lin))
    phi = exp(-2 * eta)
    al = phi * p; be = phi * (1 - p)
    return -(loggamma(n + 1) - loggamma(k + 1) - loggamma(n - k + 1) +
             loggamma(k + al) + loggamma(n - k + be) - loggamma(n + phi) -
             loggamma(al) - loggamma(be) + loggamma(phi))
end

function _indep_laplace_nll(fam, y, Xμ, Xσ, blocks_spec, θ::AbstractVector{Float64})
    pμ = size(Xμ, 2); pσ = size(Xσ, 2)
    m = sum(b.G for b in blocks_spec)
    offs = Int[]
    let c = 0
        for b in blocks_spec
            push!(offs, c); c += b.G
        end
    end
    function joint_F(v)
        T = eltype(v)
        mu0 = Xμ * θ[1:pμ]; eta0 = Xσ * θ[(pμ+1):(pμ+pσ)]
        val = zero(T)
        for i in eachindex(y)
            lin = zero(T) + mu0[i]
            eta = zero(T) + eta0[i]
            for (k, b) in enumerate(blocks_spec)
                u = exp(θ[b.isd]) * v[offs[k] + b.gidx[i]]
                b.target == 1 ? (lin += u) : (eta += u)
            end
            val += _indep_obs_nll(fam, y[i], lin, eta)
        end
        return val + 0.5 * sum(abs2, v)
    end
    v = zeros(m)
    for _ in 1:60
        g = ForwardDiff.gradient(joint_F, v)
        maximum(abs, g) < 1e-13 && break
        H = ForwardDiff.hessian(joint_F, v)
        C = cholesky(Symmetric(H); check = false)
        step = issuccess(C) ? (C \ g) : ((H + (1e-3 + maximum(abs, diag(H))) * I) \ g)
        if issuccess(C) && maximum(abs, g) < 1e-4
            v = v .- step
        else
            F0 = joint_F(v)
            t = 1.0
            while t > 1e-12
                vn = v .- t .* step
                if joint_F(vn) <= F0 - 1e-4 * t * dot(g, step)
                    v = vn; break
                end
                t *= 0.5
            end
        end
    end
    H = ForwardDiff.hessian(joint_F, v)
    return joint_F(v) + 0.5 * logdet(cholesky(Symmetric(H)))
end

function _indep_fd_se(f, θ; h = 1e-4)
    p = length(θ)
    H = zeros(p, p)
    f0 = f(θ)
    for i in 1:p
        hi = h * max(1.0, abs(θ[i]))
        tp = copy(θ); tp[i] += hi
        tm = copy(θ); tm[i] -= hi
        H[i, i] = (f(tp) - 2 * f0 + f(tm)) / (hi^2)
        for j in (i + 1):p
            hj = h * max(1.0, abs(θ[j]))
            tpp = copy(θ); tpp[i] += hi; tpp[j] += hj
            tpm = copy(θ); tpm[i] += hi; tpm[j] -= hj
            tmp = copy(θ); tmp[i] -= hi; tmp[j] += hj
            tmm = copy(θ); tmm[i] -= hi; tmm[j] -= hj
            H[i, j] = (f(tpp) - f(tpm) - f(tmp) + f(tmm)) / (4 * hi * hj)
            H[j, i] = H[i, j]
        end
    end
    return sqrt.(diag(inv(Matrix(Symmetric(H)))))
end

# A sigma random effect is tested against the fit without it. Both must carry the same marginal tag,
# or `lrtest` refuses the pair.
@testset "lrtest of a sigma random effect against (1 | g)" begin
    m, hdr = readdlm(joinpath(@__DIR__, "fixtures", "musigma_ranef_blocks_2144.csv"), ',', Any;
                     header = true)
    column(name) = m[:, findfirst(==(name), vec(String.(hdr)))]
    dat = (y = Float64.(column("y_int")), x = Float64.(column("x")), g = String.(column("g")),
           h = String.(column("h")))
    fit0 = drm(bf(@formula(y ~ x + (1 | g))), Gaussian(); data = dat)
    fit1 = drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1 + (1 | h))), Gaussian(); data = dat)
    @test fit1.marginal === fit0.marginal
    t = lrtest(fit0, fit1)
    @test t.dof == 1
    @test t.statistic ≈ 2 * (loglik(fit1) - loglik(fit0))
    @test t.statistic > 10
end

@testset "sigma_ranef_blocks_laplace: interior, boundary, and DRMControl(se = false)" begin
    # The data are committed, not drawn here: `MersenneTwister` gives other data on Julia 1.10, and
    # the zero-SD cases are then not on the boundary. Drawn on Julia 1.13 with seed 20261227.
    m, hdr = readdlm(joinpath(@__DIR__, "fixtures", "musigma_ranef_blocks_2144.csv"), ',', Any;
                     header = true)
    column(name) = m[:, findfirst(==(name), vec(String.(hdr)))]
    num(name) = Float64.(column(name))
    int(name) = Int.(column(name))
    str(name) = String.(column(name))
    y_int, y_zero_h, y_zero_g = num("y_int"), num("y_zero_h"), num("y_zero_g")
    y_two, y_ln, y_gam = num("y_two"), num("y_ln"), num("y_gam")
    y_nb, s_bb, fl_bb = int("y_nb"), int("s_bb"), int("fl_bb")
    x, f_str, g_str, h_str = num("x"), str("f"), str("g"), str("h")
    n = length(x); G = 20; H = 12
    g_int = [parse(Int, v[2:end]) for v in g_str]; h_int = [parse(Int, v[2:end]) for v in h_str]
    fb = Float64.(f_str .== "b")

    dat = (y_int = y_int, y_zero_h = y_zero_h, y_zero_g = y_zero_g, y_two = y_two,
           y_ln = y_ln, y_gam = y_gam, y_nb = y_nb, s_bb = s_bb, fl_bb = fl_bb,
           x = x, f = f_str, g = g_str, h = h_str)
    Xμ_xf = hcat(ones(n), x, fb)
    Xμ_x  = hcat(ones(n), x)
    Xσ_1  = ones(n, 1)

    @testset "Gaussian interior mu(1|g) + sigma(1|h) vs independent Laplace & FD SE" begin
        form = bf(@formula(y_int ~ x + f + (1 | g)), @formula(sigma ~ 1 + (1 | h)))
        fit = drm(form, Gaussian(); data = dat, marginal = :Laplace)
        @test is_converged(fit)
        co = coef(fit); se = stderror(fit)
        @test all(isfinite, se)
        g = zeros(length(co)); fit.nllgrad(g, co)
        @test maximum(abs, g) < 1e-7
        specs = [(target = 1, gidx = g_int, G = G, isd = 5),
                 (target = 2, gidx = h_int, G = H, isd = 6)]
        f_ind(th) = _indep_laplace_nll(Gaussian(), y_int, Xμ_xf, Xσ_1, specs, th)
        @test abs(-loglik(fit) - f_ind(co)) < 1e-10
        se_ind = _indep_fd_se(f_ind, co)
        @test maximum(abs.(se .- se_ind) ./ se_ind) < 1e-4
        rs = re_sd(fit)
        @test rs[:g] > 0.1 && rs[:h_logsigma] > 0.1
    end

    @testset "Gaussian boundary: zero sd(sigma:h) withholds boundary SE, matches exact (1|g)" begin
        form_ms = bf(@formula(y_zero_h ~ x + f + (1 | g)), @formula(sigma ~ 1 + (1 | h)))
        form_ex = bf(@formula(y_zero_h ~ x + f + (1 | g)))
        fit_ex = drm(form_ex, Gaussian(); data = dat)
        fit_ms = @test_logs (:warn, r"Gaussian sigma random effect|numerically singular") match_mode = :any begin
            drm(form_ms, Gaussian(); data = dat, marginal = :Laplace)
        end
        @test !is_converged(fit_ms)
        @test re_sd(fit_ms)[:h_logsigma] < 1e-4
        se_ms = stderror(fit_ms)
        @test isnan(se_ms[6])
        @test all(isfinite, se_ms[1:5])
        @test abs(loglik(fit_ms) - loglik(fit_ex)) < 1e-9
        @test maximum(abs.(coef(fit_ms)[1:5] .- coef(fit_ex))) < 1e-5
        @test maximum(abs.(se_ms[1:5] .- stderror(fit_ex)) ./ stderror(fit_ex)) < 1e-4
    end

    @testset "Gaussian boundary: zero sd(mu:g) withholds mu-SD SE, keeps sigma-SD SE" begin
        form = bf(@formula(y_zero_g ~ x + f + (1 | g)), @formula(sigma ~ 1 + (1 | h)))
        fit = drm(form, Gaussian(); data = dat, marginal = :Laplace)
        @test !is_converged(fit)
        se = stderror(fit)
        @test isnan(se[5])
        @test all(isfinite, se[[1, 2, 3, 4, 6]])
        @test re_sd(fit)[:g] < 1e-4
        @test re_sd(fit)[:h_logsigma] > 0.1
    end

    @testset "Non-Gaussian sigma(1|h) routes match independent Laplace & FD SE" begin
        cases = [
            ("LogNormal", bf(@formula(y_ln ~ x), @formula(sigma ~ 1 + (1 | h))), LogNormal(), y_ln),
            ("Gamma",     bf(@formula(y_gam ~ x), @formula(sigma ~ 1 + (1 | h))), Gamma(), y_gam),
            ("NB2",       bf(@formula(y_nb ~ x), @formula(sigma ~ 1 + (1 | h))), NegBinomial2(), Float64.(y_nb)),
            ("BetaBinomial", bf(@formula(cbind(s_bb, fl_bb) ~ x), @formula(sigma ~ 1 + (1 | h))),
             BetaBinomial(), [(Float64(s_bb[i]), Float64(s_bb[i] + fl_bb[i])) for i in 1:n]),
        ]
        specs = [(target = 2, gidx = h_int, G = H, isd = 4)]
        for (nm, form, fam, yv) in cases
            @testset "$nm" begin
                fit = drm(form, fam; data = dat)
                @test is_converged(fit)
                co = coef(fit); se = stderror(fit)
                @test all(isfinite, se)
                f_ind(th) = _indep_laplace_nll(fam, yv, Xμ_x, Xσ_1, specs, th)
                @test abs(-loglik(fit) - f_ind(co)) < 1e-10
                se_ind = _indep_fd_se(f_ind, co)
                @test maximum(abs.(se .- se_ind) ./ se_ind) < 1e-4
                fit_up = update(fit, form; data = dat)
                @test abs(loglik(fit_up) - loglik(fit)) < 1e-6
            end
        end
    end

    @testset "DRMControl(se = false) skips Hessian cleanly on all sigma-blocks routes" begin
        for (form, fam) in [
            (bf(@formula(y_int ~ x + f + (1 | g)), @formula(sigma ~ 1 + (1 | h))), Gaussian()),
            (bf(@formula(y_two ~ x), @formula(sigma ~ 1 + (1 | g) + (1 | h))), Gaussian()),
            (bf(@formula(y_ln ~ x), @formula(sigma ~ 1 + (1 | h))), LogNormal()),
            (bf(@formula(y_gam ~ x), @formula(sigma ~ 1 + (1 | h))), Gamma()),
        ]
            fit_nose = drm(form, fam; data = dat, control = DRMControl(se = false))
            @test all(isnan, vcov(fit_nose))
            @test control_info(fit_nose).se === :skipped
        end
        # On a zero-SD boundary fit, DRMControl(se = false) skips the Hessian without singular-Hessian warnings.
        form_b = bf(@formula(y_zero_h ~ x + f + (1 | g)), @formula(sigma ~ 1 + (1 | h)))
        fit_b_nose = @test_logs drm(form_b, Gaussian(); data = dat, marginal = :Laplace,
                                    control = DRMControl(se = false))
        @test all(isnan, vcov(fit_b_nose))
        @test control_info(fit_b_nose).se === :skipped
    end
end
