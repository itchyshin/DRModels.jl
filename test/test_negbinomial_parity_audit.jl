using Test
using DRModels
import Distributions
using LinearAlgebra
using QuadGK
using Random
using SpecialFunctions
using StableRNGs
using Statistics
using StatsAPI
using StatsModels

@testset "NegBinomial2 & TruncatedNegBinomial2 parity audit (D8)" begin
    rng = StableRNG(12350)
    G = 12
    n_per = 10
    n = G * n_per
    g = repeat(1:G, inner = n_per)
    x = randn(rng, n)
    z_grp = repeat([0.0, 1.0], outer = G ÷ 2)
    z = z_grp[g]
    b = [randn(rng) * (z_grp[gi] == 0 ? 0.35 : 0.70) for gi in 1:G]
    mu_true = exp.(0.9 .+ 0.4 .* x .+ b[g])

    y_nb = [rand(rng, Distributions.NegativeBinomial(2.5, 2.5 / (2.5 + m))) for m in mu_true]
    y_pois = [rand(rng, Distributions.Poisson(m)) for m in mu_true]
    y_pos = [begin
        v = 0
        while v == 0
            v = rand(rng, Distributions.NegativeBinomial(2.5, 2.5 / (2.5 + m)))
        end
        v
    end for m in mu_true]
    y_pos_miss = Vector{Union{Missing,Int}}(y_pos)
    y_pos_miss[1] = missing
    y_zi = [rand(rng) < 0.25 ? 0 : y_nb[i] for i in 1:n]
    y_hu = [rand(rng) < 0.25 ? 0 : y_pos[i] for i in 1:n]

    df_nb = (y = y_nb, x = x, g = g, z = z)
    df_pois = (y = y_pois, x = x, g = g, z = z)
    df_pos = (y = y_pos, x = x, g = g, z = z)
    df_pos_miss = (y = y_pos_miss, x = x, g = g, z = z)
    df_zi = (y = y_zi, x = x, g = g, z = z)
    df_hu = (y = y_hu, x = x, g = g, z = z)

    M = randn(rng, G, G)
    A = M * M' / G + 0.5 * I
    A = (A + A') / 2
    ids = collect(1:G)

    @testset "Explicit se=false with a separate control" begin
        ctl = DRMControl(seed = 731)
        for (fam, model, data) in (
            (NegBinomial2(), bf(@formula(y ~ x + (1 | g))), df_nb),
            (NegBinomial2(), bf(@formula(y ~ x + (1 + x | g))), df_nb),
            (TruncatedNegBinomial2(), bf(@formula(y ~ x)), df_pos),
        )
            fit = drm(model, fam; data, se = false, control = ctl)
            report = control_info(fit)
            @test report.se === :skipped
            @test !report.control.se
            @test report.control.seed == ctl.seed
            @test fit.uncertainty === :skipped
            @test all(isnan, fit.vcov)
        end
        @test ctl.se
    end

    @testset "se = false & DRMControl(se = false) skip Hessian on NB2 (1|g) and (1+x|g)" begin
        for f in (
            bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1)),
            bf(@formula(y ~ x + (1 + x | g)), @formula(sigma ~ 1)),
        )
            fit_kw = drm(f, NegBinomial2(); data = df_nb, se = false)
            @test fit_kw.uncertainty === :skipped
            @test control_info(fit_kw).se === :skipped
            @test all(isnan, fit_kw.vcov)

            fit_ctl = drm(f, NegBinomial2(); data = df_nb, control = DRMControl(se = false))
            @test fit_ctl.uncertainty === :skipped
            @test control_info(fit_ctl).se === :skipped
            @test all(isnan, fit_ctl.vcov)
            @test fit_kw.theta ≈ fit_ctl.theta atol = 1e-12

            # Poisson-limit data: se = false must NOT compute Hessian or emit singular-Hessian warning
            logs, fit_pois = Test.collect_test_logs() do
                drm(f, NegBinomial2(); data = df_pois, se = false)
            end
            @test fit_pois.uncertainty === :skipped
            @test control_info(fit_pois).se === :skipped
            @test all(isnan, fit_pois.vcov)
            hess_warns = filter(logs) do l
                msg = lowercase(string(l.message))
                occursin("hessian", msg) || occursin("singular", msg) || occursin("positive definite", msg)
            end
            @test isempty(hess_warns)
        end
    end

    @testset "TruncatedNegBinomial2 records uncertainty = :skipped on se = false" begin
        f_tnb = bf(@formula(y ~ x), @formula(sigma ~ 1))
        fit_kw = drm(f_tnb, TruncatedNegBinomial2(); data = df_pos, se = false)
        @test fit_kw.uncertainty === :skipped
        @test control_info(fit_kw).se === :skipped
        @test all(isnan, fit_kw.vcov)

        fit_ctl = drm(f_tnb, TruncatedNegBinomial2(); data = df_pos, control = DRMControl(se = false))
        @test fit_ctl.uncertainty === :skipped
        @test control_info(fit_ctl).se === :skipped
        @test all(isnan, fit_ctl.vcov)

        fit_miss = drm(f_tnb, TruncatedNegBinomial2(); data = df_pos_miss, se = false)
        @test fit_miss.uncertainty === :skipped
        @test control_info(fit_miss).se === :skipped
        @test all(isnan, fit_miss.vcov)

        f_tnb_sd = bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1), @formula(sd(g) ~ z))
        fit_sd = drm(f_tnb_sd, TruncatedNegBinomial2(); data = df_pos, se = false)
        @test fit_sd.uncertainty === :skipped
        @test control_info(fit_sd).se === :skipped
        @test all(isnan, fit_sd.vcov)
    end

    @testset "Reported sigma matches scored clamped sigma on NB2/TNB2 SD routes" begin
        # Animal SD route: _nb2_laplace_setup clamps log_sigma to [-4.0, 4.0]
        fit_animal_pois = drm(
            bf(@formula(y ~ x + animal(1 | g)), @formula(sigma ~ 1), @formula(sd(g, animal) ~ z)),
            NegBinomial2(); data = df_pois, A = A, ids = ids, se = false,
        )
        log_sig_a = coef(fit_animal_pois, :sigma)[1]
        @test log_sig_a < -4.0
        @test all(fit_animal_pois.scales[:sigma] .≈ exp(clamp(log_sig_a, -4.0, 4.0)))

        # IID SD route: nll uses _softclamp(log_sigma, -20.0, 20.0, 3.0)
        fit_sd_pois = drm(
            bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1), @formula(sd(g) ~ z)),
            NegBinomial2(); data = df_pois, se = false,
        )
        log_sig_sd = coef(fit_sd_pois, :sigma)[1]
        @test all(fit_sd_pois.scales[:sigma] .≈ exp(DRModels._softclamp(log_sig_sd, -20.0, 20.0, 3.0)))

        # Hurdle SD route: nll uses clamp(log_sigma, -20.0, 20.0)
        y_hu_pois = [rand(rng) < 0.25 ? 0 : max(y_pois[i], 1) for i in 1:n]
        df_hu_pois = (y = y_hu_pois, x = x, g = g, z = z)
        fit_hu_sd = drm(
            bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1), @formula(hu ~ 1), @formula(sd(g) ~ z)),
            NegBinomial2(); data = df_hu_pois, se = false,
        )
        log_sig_hu = coef(fit_hu_sd, :sigma)[1]
        @test all(fit_hu_sd.scales[:sigma] .≈ exp(clamp(log_sig_hu, -20.0, 20.0)))

        # TNB2 SD route: nll uses _softclamp(log_sigma, -20.0, 20.0, 3.0)
        y_pos_pois = max.(y_pois, 1)
        df_pos_pois = (y = y_pos_pois, x = x, g = g, z = z)
        fit_tnb_sd = drm(
            bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1), @formula(sd(g) ~ z)),
            TruncatedNegBinomial2(); data = df_pos_pois, se = false,
        )
        log_sig_tnb = coef(fit_tnb_sd, :sigma)[1]
        @test all(fit_tnb_sd.scales[:sigma] .≈ exp(DRModels._softclamp(log_sig_tnb, -20.0, 20.0, 3.0)))

        # Animal intercept+slope SD route: _nb2_laplace_setup clamps log_sigma to [-4.0, 4.0]
        fit_ais_pois = drm(
            bf(@formula(y ~ x + animal(1 + x | g)), @formula(sigma ~ 1),
               @formula(sd(g, animal, coef(intercept)) ~ 1),
               @formula(sd(g, animal, coef(x)) ~ 1)),
            NegBinomial2(); data = df_pois, A = A, ids = ids, se = false,
        )
        log_sig_ais = coef(fit_ais_pois, :sigma)[1]
        @test all(fit_ais_pois.scales[:sigma] .≈ exp(clamp(log_sig_ais, -4.0, 4.0)))
    end

    @testset "Independent NLL & central-FD SE verification across key NB2 routes" begin
        rng_acc = StableRNG(42)
        Ga = 14
        n_pera = 12
        na = Ga * n_pera
        ga = repeat(1:Ga, inner = n_pera)
        xa = randn(rng_acc, na)
        z_grpa = repeat([0.0, 1.0], outer = Ga ÷ 2)
        za = z_grpa[ga]
        ba = [randn(rng_acc) * (z_grpa[gi] == 0 ? 0.35 : 0.75) for gi in 1:Ga]
        mu_a = exp.(1.0 .+ 0.4 .* xa .+ ba[ga])
        ya_nb = [rand(rng_acc, Distributions.NegativeBinomial(2.5, 2.5 / (2.5 + m))) for m in mu_a]
        ya_pos = [begin
            v = 0
            while v == 0
                v = rand(rng_acc, Distributions.NegativeBinomial(2.5, 2.5 / (2.5 + m)))
            end
            v
        end for m in mu_a]
        ya_zi = [rand(rng_acc) < 0.25 ? 0 : ya_nb[i] for i in 1:na]
        ya_hu = [rand(rng_acc) < 0.25 ? 0 : ya_pos[i] for i in 1:na]
        dfa_nb = (y = ya_nb, x = xa, g = ga, z = za)
        dfa_pos = (y = ya_pos, x = xa, g = ga, z = za)
        dfa_zi = (y = ya_zi, x = xa, g = ga, z = za)
        dfa_hu = (y = ya_hu, x = xa, g = ga, z = za)

        indep_nb2_lpmf(r, mu, k) =
            loggamma(k + r) - loggamma(r) - loggamma(k + 1) +
            r * log(r / (r + mu)) + k * log(mu / (r + mu))

        function central_fd_hessian(f, θ; h = 1e-4)
            p = length(θ)
            H = zeros(p, p)
            f0 = f(θ)
            for i in 1:p
                hi = h * max(1.0, abs(θ[i]))
                ei = zeros(p); ei[i] = hi
                H[i, i] = (f(θ .+ ei) - 2 * f0 + f(θ .- ei)) / hi^2
                for j in (i+1):p
                    hj = h * max(1.0, abs(θ[j]))
                    ej = zeros(p); ej[j] = hj
                    val = (f(θ .+ ei .+ ej) - f(θ .+ ei .- ej) - f(θ .- ei .+ ej) + f(θ .- ei .- ej)) / (4 * hi * hj)
                    H[i, j] = val
                    H[j, i] = val
                end
            end
            return Symmetric(H)
        end

        # 1. NB2 fixed (sigma ~ x)
        fit_fe = drm(bf(@formula(y ~ x), @formula(sigma ~ x)), NegBinomial2(); data = dfa_nb)
        nll_fe = θ -> -sum(indep_nb2_lpmf(exp(-2 * (θ[3] + θ[4] * xa[i])), exp(θ[1] + θ[2] * xa[i]), ya_nb[i]) for i in 1:na)
        @test isapprox(loglik(fit_fe), -nll_fe(fit_fe.theta); atol = 1e-10)
        se_fd_fe = sqrt.(diag(inv(Matrix(central_fd_hessian(nll_fe, fit_fe.theta)))))
        @test maximum(abs.(stderror(fit_fe) .- se_fd_fe) ./ se_fd_fe) < 1e-3

        # 2. ZI-NB2
        fit_zi = drm(bf(@formula(y ~ x), @formula(sigma ~ 1), @formula(zi ~ x)), NegBinomial2(); data = dfa_zi)
        nll_zi = θ -> -sum(begin
            mu = exp(θ[1] + θ[2] * xa[i]); r = exp(-2 * θ[3])
            pi_i = 1 / (1 + exp(-(θ[4] + θ[5] * xa[i])))
            ya_zi[i] == 0 ? log(pi_i + (1 - pi_i) * exp(indep_nb2_lpmf(r, mu, 0))) :
                            log(1 - pi_i) + indep_nb2_lpmf(r, mu, ya_zi[i])
        end for i in 1:na)
        @test isapprox(loglik(fit_zi), -nll_zi(fit_zi.theta); atol = 1e-10)
        se_fd_zi = sqrt.(diag(inv(Matrix(central_fd_hessian(nll_zi, fit_zi.theta)))))
        @test maximum(abs.(stderror(fit_zi) .- se_fd_zi) ./ se_fd_zi) < 1e-3

        # 3. Hurdle-NB2
        fit_hu = drm(bf(@formula(y ~ x), @formula(sigma ~ 1), @formula(hu ~ x)), NegBinomial2(); data = dfa_hu)
        nll_hu = θ -> -sum(begin
            mu = exp(θ[1] + θ[2] * xa[i]); r = exp(-2 * θ[3])
            pi_i = 1 / (1 + exp(-(θ[4] + θ[5] * xa[i])))
            ya_hu[i] == 0 ? log(pi_i) :
                            log(1 - pi_i) + indep_nb2_lpmf(r, mu, ya_hu[i]) - log1p(-exp(indep_nb2_lpmf(r, mu, 0)))
        end for i in 1:na)
        @test isapprox(loglik(fit_hu), -nll_hu(fit_hu.theta); atol = 1e-10)
        se_fd_hu = sqrt.(diag(inv(Matrix(central_fd_hessian(nll_hu, fit_hu.theta)))))
        @test maximum(abs.(stderror(fit_hu) .- se_fd_hu) ./ se_fd_hu) < 1e-3

        # 4. TNB2 fixed
        fit_tnb = drm(bf(@formula(y ~ x), @formula(sigma ~ 1)), TruncatedNegBinomial2(); data = dfa_pos)
        nll_tnb = θ -> -sum(begin
            mu = exp(θ[1] + θ[2] * xa[i]); r = exp(-2 * θ[3])
            indep_nb2_lpmf(r, mu, ya_pos[i]) - log1p(-exp(indep_nb2_lpmf(r, mu, 0)))
        end for i in 1:na)
        @test isapprox(loglik(fit_tnb), -nll_tnb(fit_tnb.theta); atol = 1e-10)
        se_fd_tnb = sqrt.(diag(inv(Matrix(central_fd_hessian(nll_tnb, fit_tnb.theta)))))
        @test maximum(abs.(stderror(fit_tnb) .- se_fd_tnb) ./ se_fd_tnb) < 1e-3

        # 5. NB2 (1 | g) — independent QuadGK marginal integral + central-FD SE
        fit_re = drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1)), NegBinomial2(); data = dfa_nb)
        nll_re_qgk = θ -> begin
            β0, β1, lsig, lsb = θ
            r = exp(-2 * lsig); sb = exp(lsb)
            s = 0.0
            for gi in 1:Ga
                rows = findall(==(gi), ga)
                f_log(bi) = sum(indep_nb2_lpmf(r, exp(β0 + β1 * xa[i] + bi), ya_nb[i]) for i in rows) -
                            0.5 * (bi / sb)^2 - log(sb * sqrt(2π))
                mval = maximum(f_log, range(-6sb, 6sb; length = 201))
                val, _ = quadgk(bi -> exp(f_log(bi) - mval), -10sb, 10sb; rtol = 1e-10)
                s -= (mval + log(val))
            end
            s
        end
        @test isapprox(loglik(fit_re), -nll_re_qgk(fit_re.theta); atol = 5e-4)
        se_fd_re = sqrt.(diag(inv(Matrix(central_fd_hessian(fit_re.nll, fit_re.theta)))))
        @test maximum(abs.(stderror(fit_re) .- se_fd_re) ./ se_fd_re) < 1e-3

        # 6. NB2 sd(g) ~ z — independent QuadGK marginal integral + central-FD SE
        fit_sd = drm(bf(@formula(y ~ x + (1 | g)), @formula(sigma ~ 1), @formula(sd(g) ~ z)), NegBinomial2(); data = dfa_nb)
        nll_sd_qgk = θ -> begin
            β0, β1, lsig, a0, a1 = θ
            r = exp(-2 * lsig)
            s = 0.0
            for gi in 1:Ga
                rows = findall(==(gi), ga)
                sb = exp(a0 + a1 * z_grpa[gi])
                f_log(bi) = sum(indep_nb2_lpmf(r, exp(β0 + β1 * xa[i] + bi), ya_nb[i]) for i in rows) -
                            0.5 * (bi / sb)^2 - log(sb * sqrt(2π))
                mval = maximum(f_log, range(-6sb, 6sb; length = 201))
                val, _ = quadgk(bi -> exp(f_log(bi) - mval), -10sb, 10sb; rtol = 1e-10)
                s -= (mval + log(val))
            end
            s
        end
        @test isapprox(loglik(fit_sd), -nll_sd_qgk(fit_sd.theta); atol = 5e-4)
        se_fd_sd = sqrt.(diag(inv(Matrix(central_fd_hessian(fit_sd.nll, fit_sd.theta)))))
        @test maximum(abs.(stderror(fit_sd) .- se_fd_sd) ./ se_fd_sd) < 1e-3
    end
end
