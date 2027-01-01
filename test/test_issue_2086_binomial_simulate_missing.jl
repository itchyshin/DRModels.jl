# Refs #2086: native Binomial (and BetaBinomial) `simulate(fit)` must not fail
# with `InexactError: Int64(NaN)` when missing training responses leave `NaN` in
# `fit.scales[:trials]`, and must keep observed zero-trial rows while dropping
# missing-response rows under the default drop policy.

using DRModels, Test, Random

function _grouped_binomial_frame_2086(; n::Int = 90, seed::Int = 2086)
    rng = MersenneTwister(seed)
    x = [sin(0.2 * i) + 0.3 * cos(0.7 * i) for i in 1:n]
    trials = [5 + mod(3 * i, 11) for i in 1:n]
    s = Vector{Union{Missing,Int}}(undef, n)
    fl = Vector{Union{Missing,Int}}(undef, n)
    for i in 1:n
        p = 1 / (1 + exp(-(0.15 + 0.6 * x[i])))
        k = count(_ -> rand(rng) < p, 1:trials[i])
        s[i] = k
        fl[i] = trials[i] - k
    end
    return (; s, fl, trials, x)
end

@testset "Refs #2086: native Binomial simulation with missing responses and zero-trial rows" begin
    @testset "90-row fixed grouped Binomial with two missing success counts" begin
        base = _grouped_binomial_frame_2086(; n = 90, seed = 2086)
        s = copy(base.s)
        fl = copy(base.fl)
        miss_rows = [5, 40]
        s[miss_rows] .= missing
        keep = trues(90)
        keep[miss_rows] .= false
        dat = (; s, fl, x = base.x)
        dat_cc = (; s = Int[s[i] for i in 1:90 if keep[i]],
                    fl = Int[fl[i] for i in 1:90 if keep[i]],
                    x = base.x[keep])

        fit = @test_logs (:warn, r"missing/NaN response") match_mode = :any drm(
            bf(@formula(cbind(s, fl) ~ x)), Binomial(); data = dat)
        fit_cc = drm(bf(@formula(cbind(s, fl) ~ x)), Binomial(); data = dat_cc)

        @test nobs(fit) == 88
        @test length(fit.obs[:mu]) == 90
        @test length(fit.scales[:trials]) == 90
        @test all(isnan, fit.scales[:trials][miss_rows])
        @test all(isfinite, fit.scales[:trials][keep])

        y1 = simulate(fit; rng = MersenneTwister(11))
        @test length(y1) == nobs(fit) == 88
        @test all(isfinite, y1)
        @test y1 == simulate(fit_cc; rng = MersenneTwister(11))

        ym = simulate(fit; nsim = 5, rng = MersenneTwister(12))
        @test size(ym) == (88, 5)
        @test all(isfinite, ym)
        @test ym == simulate(fit_cc; nsim = 5, rng = MersenneTwister(12))
    end

    @testset "missing responses and observed zero-trial rows in the same frame" begin
        base = _grouped_binomial_frame_2086(; n = 90, seed = 2087)
        s = copy(base.s)
        fl = copy(base.fl)
        miss_rows = [5, 40]
        zero_rows = [10, 75]
        # Row 5: missing success with positive failure; row 40: missing success with zero failure
        # (must still be treated as missing, not as an observed zero-trial row).
        s[5] = missing
        s[40] = missing
        fl[40] = 0
        # Rows 10 and 75: observed zero-trial rows (s = 0, fl = 0 => obs prop = NaN, trials = 0).
        s[zero_rows] .= 0
        fl[zero_rows] .= 0

        keep = trues(90)
        keep[miss_rows] .= false
        kept_idx = findall(keep)
        zero_pos_in_kept = [findfirst(==(r), kept_idx) for r in zero_rows]
        @test zero_pos_in_kept == [9, 73]

        dat = (; s, fl, x = base.x)
        dat_cc = (; s = Int[s[i] for i in kept_idx],
                    fl = Int[fl[i] for i in kept_idx],
                    x = base.x[kept_idx])
        trials_kept = dat_cc.s .+ dat_cc.fl

        fit = @test_logs (:warn, r"missing/NaN response") match_mode = :any drm(
            bf(@formula(cbind(s, fl) ~ x)), Binomial(); data = dat)
        fit_cc = drm(bf(@formula(cbind(s, fl) ~ x)), Binomial(); data = dat_cc)

        @test nobs(fit) == 88
        # Both missing-response rows and zero-trial rows have NaN observed proportion,
        # while only missing-response rows have NaN trials.
        @test all(isnan, fit.obs[:mu][vcat(miss_rows, zero_rows)])
        @test all(isnan, fit.scales[:trials][miss_rows])
        @test all(==(0.0), fit.scales[:trials][zero_rows])

        # Single draw: contains observed zero-trial draws (0.0), excludes missing positions.
        y1 = simulate(fit; rng = MersenneTwister(21))
        @test length(y1) == nobs(fit) == 88
        @test all(isfinite, y1)
        @test all(==(0.0), y1[zero_pos_in_kept])
        @test all(i -> 0.0 <= y1[i] <= trials_kept[i], eachindex(y1))
        @test y1 == simulate(fit_cc; rng = MersenneTwister(21))

        all1 = DRModels._simulate_all_rows(fit; rng = MersenneTwister(21))
        @test length(all1) == 90
        @test all(isnan, all1[miss_rows])
        @test all(==(0.0), all1[zero_rows])
        @test all1[keep] == y1

        # Multiple draws: contains observed zero-trial draws, excludes missing positions.
        ym = simulate(fit; nsim = 6, rng = MersenneTwister(22))
        @test size(ym) == (88, 6)
        @test all(isfinite, ym)
        @test all(==(0.0), ym[zero_pos_in_kept, :])
        @test all(i -> all(0.0 .<= view(ym, i, :) .<= trials_kept[i]), axes(ym, 1))
        @test ym == simulate(fit_cc; nsim = 6, rng = MersenneTwister(22))

        allm = DRModels._simulate_all_rows(fit; nsim = 6, rng = MersenneTwister(22))
        @test size(allm) == (90, 6)
        @test all(isnan, allm[miss_rows, :])
        @test all(==(0.0), allm[zero_rows, :])
        @test allm[keep, :] == ym

        # Parametric bootstrap on the masked grouped Binomial fit uses `_simulate_conditional`.
        boot = bootstrap_result(
            fit;
            data = dat,
            B = 3,
            rng = MersenneTwister(23),
            failures = :error,
            check_converged = true,
        )
        @test boot.used == 3
        @test isempty(boot.failures)
    end

    @testset "missing failures, NaN responses, cbind expressions, links, and newdata" begin
        base = _grouped_binomial_frame_2086(; n = 60, seed = 2088)
        s = Vector{Union{Missing,Float64}}(Float64.(base.s))
        fl = Vector{Union{Missing,Float64}}(Float64.(base.fl))
        s[4] = NaN              # NaN success
        fl[19] = missing        # missing failure
        s[12] = 0.0; fl[12] = 0.0   # observed zero-trial row

        keep = trues(60)
        keep[[4, 19]] .= false
        kept_idx = findall(keep)
        zpos = findfirst(==(12), kept_idx)
        @test zpos == 11

        fit_probit = @test_logs (:warn, r"missing/NaN response") match_mode = :any drm(
            bf(@formula(cbind(s, fl) ~ x)), Binomial(link = :probit);
            data = (; s, fl, x = base.x))
        @test nobs(fit_probit) == 58
        y_p = simulate(fit_probit; nsim = 4, rng = MersenneTwister(31))
        @test size(y_p) == (58, 4)
        @test all(isfinite, y_p)
        @test all(==(0.0), y_p[zpos, :])

        # Expression failure column `cbind(s, trials - s)` with missing s and zero-trial row.
        trials = copy(base.trials)
        s_expr = copy(base.s)
        s_expr[6] = missing
        trials[15] = 0
        s_expr[15] = 0
        fit_expr = @test_logs (:warn, r"missing/NaN response") match_mode = :any drm(
            bf(@formula(cbind(s, trials - s) ~ x)), Binomial();
            data = (; s = s_expr, trials, x = base.x))
        @test nobs(fit_expr) == 59
        y_expr = simulate(fit_expr; nsim = 3, rng = MersenneTwister(32))
        @test size(y_expr) == (59, 3)
        @test all(isfinite, y_expr)
        @test all(==(0.0), y_expr[14, :])

        # Constant trials across observed rows + missing training rows: newdata recycling & validation.
        s_const = Vector{Union{Missing,Int}}(clamp.(Int.(base.s), 0, 10))
        fl_const = Vector{Union{Missing,Int}}(10 .- Int.(s_const))
        s_const[[3, 25]] .= missing
        fit_const = @test_logs (:warn, r"missing/NaN response") match_mode = :any drm(
            bf(@formula(cbind(s, fl) ~ x)), Binomial();
            data = (; s = s_const, fl = fl_const, x = base.x))
        nd_sim = simulate(fit_const; newdata = (; x = [-0.5, 0.0, 0.5]), nsim = 3, rng = MersenneTwister(33))
        @test size(nd_sim) == (3, 3)
        @test all(v -> isfinite(v) && 0.0 <= v <= 10.0, nd_sim)
        @test_throws ArgumentError simulate(fit_const; newdata = (; x = [0.0, 1.0], trials = [10.0, NaN]))
    end

    @testset "grouped Binomial random intercept and BetaBinomial sibling path" begin
        base = _grouped_binomial_frame_2086(; n = 60, seed = 2089)
        g = ["g$(mod1(i, 10))" for i in 1:60]
        s = copy(base.s)
        fl = copy(base.fl)
        miss_rows = [7, 42]
        zero_row = 20
        s[miss_rows] .= missing
        s[zero_row] = 0
        fl[zero_row] = 0
        keep = trues(60)
        keep[miss_rows] .= false
        zpos = findfirst(==(zero_row), findall(keep))
        @test zpos == 19
        dat = (; s, fl, x = base.x, g)

        fit_re = @test_logs (:warn, r"missing/NaN response") match_mode = :any drm(
            bf(@formula(cbind(s, fl) ~ x + (1 | g))), Binomial(); data = dat)
        @test nobs(fit_re) == 58
        y_zero = simulate(fit_re; re = :zero, nsim = 3, rng = MersenneTwister(41))
        @test size(y_zero) == (58, 3)
        @test all(isfinite, y_zero)
        @test all(==(0.0), y_zero[zpos, :])
        y_marg = simulate(fit_re; data = dat, nsim = 3, rng = MersenneTwister(42))
        @test size(y_marg) == (58, 3)
        @test all(isfinite, y_marg)
        @test all(==(0.0), y_marg[zpos, :])

        # BetaBinomial shares the same trials-rounding path in `_simulate_once`.
        fit_bb = @test_logs (:warn, r"missing/NaN response") match_mode = :any drm(
            bf(@formula(cbind(s, fl) ~ x), @formula(sigma ~ 1)), BetaBinomial();
            data = (; s, fl, x = base.x))
        @test nobs(fit_bb) == 58
        y_bb1 = simulate(fit_bb; rng = MersenneTwister(43))
        @test length(y_bb1) == 58
        @test all(isfinite, y_bb1)
        @test y_bb1[zpos] == 0.0
        y_bbm = simulate(fit_bb; nsim = 4, rng = MersenneTwister(44))
        @test size(y_bbm) == (58, 4)
        @test all(isfinite, y_bbm)
        @test all(==(0.0), y_bbm[zpos, :])
    end
end
