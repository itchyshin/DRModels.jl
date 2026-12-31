module TestHeritabilityUnitfree1430

using Test, Random, DRModels
using StatsModels: @formula

const O = DRModels.Optim
const profile_value = DRModels._ratio_profile_value

@testset "#1430 heritability profile unit-free stationarity" begin
    @testset "Fresh objective and nuisance-coordinate stationarity" begin
        quadratic = x -> sum(abs2, x)
        res = O.optimize(quadratic, zeros(2), O.NelderMead(),
                         O.Options(iterations = 500, g_tol = 1e-10))
        @test !DRModels._optim_capped(res)
        z = copy(O.minimizer(res))

        # A Float64-only callable exercises the non-dual-safe NLL contract.
        fresh = (x::Vector{Float64}) -> 7.25 + sum(abs2, x .- z)
        @test profile_value(fresh, res) == 7.25
        @test O.minimizer(res) == z

        # For f = ((a * dx + offset)^2 + dy^2) / 2, the Newton
        # displacement in SE units is abs(offset), independently of a.
        # The raw gradient, in contrast, is a * offset.
        for a in (1e-3, 1.0, 1e3)
            near = x -> ((a * (x[1] - z[1]) + 5e-4)^2 +
                         (x[2] - z[2])^2) / 2
            far = x -> ((a * (x[1] - z[1]) + 2e-3)^2 +
                        (x[2] - z[2])^2) / 2
            @test profile_value(near, res) ≈ near(z) rtol = 1e-12
            # Not stationary at the Nelder-Mead point: polished to the minimum.
            @test profile_value(far, res) < far(z) / 2
        end

        # A stationary saddle with positive diagonal curvature requires the
        # mixed Hessian entries to be detected. A finished solve still keeps
        # its value.
        saddle = x -> (x[1] - z[1])^2 + (x[2] - z[2])^2 +
                      4 * (x[1] - z[1]) * (x[2] - z[2])
        @test DRModels._ratio_stationarity(saddle, z, saddle(z)) === :nonstationary
        @test profile_value(saddle, res) == 0.0

        # A genuinely flat nuisance direction is allowed by the shared
        # singular-Hessian fallback, but a nonstationary one is not. A polish
        # that does not end stationary is not used.
        flat = x -> (x[1] - z[1])^2
        runaway = x -> (x[1] - z[1])^2 + 0.1 * (x[2] - z[2])
        @test profile_value(flat, res) == 0.0
        @test DRModels._ratio_stationarity(runaway, z, runaway(z)) === :nonstationary
        @test profile_value(runaway, res) == 0.0
    end

    @testset "Optimizer stops are not stationarity certificates" begin
        f = x -> sum(abs2, x)
        # Deliberately loose simplex tolerance: Optim accepts a point far
        # from the actual quadratic minimum.
        loose = O.optimize(f, [3.0, -2.0], O.NelderMead(),
                           O.Options(iterations = 100, g_tol = 1e6))
        @test O.converged(loose)
        @test !DRModels._optim_capped(loose)
        @test f(O.minimizer(loose)) > 1e-3
        @test profile_value(f, loose) < 1e-10

        capped = O.optimize(f, [3.0, -2.0], O.NelderMead(),
                            O.Options(iterations = 1, g_tol = 0.0))
        @test DRModels._optim_capped(capped)
        @test !O.converged(capped)
        # Even a fresh, perfectly flat objective cannot rescue a capped fit.
        @test isnan(profile_value(x -> 0.0, capped))
    end

    @testset "two-component profile limits stay finite" begin
        for (seed, c) in ((2, :species), (4, :species), (5, :species), (15, :species),
                          (18, :id), (18, :species), (24, :species))
            r = Xoshiro(seed); n1 = 8; n2 = 6; a = repeat(1:n1, inner = 6); n = length(a)
            b = [mod1(i, n2) for i in 1:n]
            x = randn(r, n); s2 = seed % 3 == 0 ? 0.0 : 0.4
            u = 0.7 .* randn(r, n1); v = s2 .* randn(r, n2)
            y = 1 .+ 0.3 .* x .+ u[a] .+ v[b] .+ randn(r, n)
            d = (; y, x, species = string.(a), id = string.(b))
            K = [Float64(i == j) for i in 1:n2, j in 1:n2]
            K1 = [Float64(i == j) for i in 1:n1, j in 1:n1]
            fit = DRModels.drm(DRModels.bf(@formula(y ~ x + relmat(1 | species) + animal(1 | id)),
                                           @formula(sigma ~ 1)),
                               DRModels.Gaussian(); data = d, K = K1, A = K)
            prof = DRModels.heritability(fit; component = c, method = :profile)
            @test isfinite(prof.ci.lower) && isfinite(prof.ci.upper)
        end
    end

    @testset "A flat coordinate does not bring back parameter units" begin
        # x[2] is flat (a variance component at its floor). In SE units x[1] is
        # 1e-5 from its minimum at every scale s, although the raw slope is 1e-5 s.
        for s in (1e-3, 1.0, 1e5)
            near = x -> (s * x[1] + 1e-5)^2 / 2
            far = x -> (s * x[1] + 2e-3)^2 / 2
            z = [0.0, 0.0]
            @test DRModels._ratio_stationarity(near, z, near(z)) === :stationary
            @test DRModels._ratio_stationarity(far, z, far(z)) === :nonstationary
        end
    end

    # A shifted (x + 2000) or rescaled (1e4 x) covariate with the other variance
    # component at zero. These limits have a profile deviance of 3.84 against a
    # dense likelihood.
    @testset "badly scaled covariates keep their profile limits" begin
        for (seed, c, lo, hi) in ((11, :id, 0.2384, 0.799), (45, :species, 0.1682, 0.8237),
                                  (166, :id, 0.0203, 0.824))
            r = Xoshiro(seed)
            n1 = (6, 8, 20)[seed % 3 + 1]; m = (3, 6)[seed % 2 + 1]; n2 = (4, 6)[seed % 2 + 1]
            a = repeat(1:n1, inner = m); n = length(a); b = [mod1(i, n2) for i in 1:n]
            s2 = (0.0, 0.05, 0.4, 1.5)[seed % 4 + 1]; s1 = (0.7, 0.1, 2.0, 0.0, 0.7)[seed % 5 + 1]
            x = randn(r, n)
            xs = seed % 11 == 0 ? x .+ 2000 : x .* 1e4
            u = s1 .* randn(r, n1); v = s2 .* randn(r, n2)
            y = 1 .+ 0.3 .* x .+ u[a] .+ v[b] .+ randn(r, n)
            d = (; y, x = xs, species = string.(a), id = string.(b))
            K = [Float64(i == j) for i in 1:n1, j in 1:n1]
            A = [Float64(i == j) for i in 1:n2, j in 1:n2]
            fit = DRModels.drm(DRModels.bf(@formula(y ~ x + relmat(1 | species) + animal(1 | id)),
                                           @formula(sigma ~ 1)),
                               DRModels.Gaussian(); data = d, K = K, A = A)
            ci = DRModels.heritability(fit; component = c, method = :profile).ci
            @test ci.lower ≈ lo atol = 2e-3
            @test ci.upper ≈ hi atol = 2e-3
        end
    end

    @testset "Invalid values, derivative probes, and interrupts" begin
        res = O.optimize(x -> sum(abs2, x), zeros(2), O.NelderMead(),
                         O.Options(iterations = 500, g_tol = 1e-10))
        z = copy(O.minimizer(res))
        for bad in (NaN, Inf, -Inf, 1e16, 1e18)
            @test isnan(profile_value(x -> bad, res))
            # An invalid axial probe gives no verdict, so the finite centre stays.
            axial = x -> x == z ? 0.0 : bad
            @test DRModels._ratio_stationarity(x -> x == z ? 0.0 : NaN, z, 0.0) === :invalid
            @test profile_value(axial, res) == 0.0
            # Barrier values in mixed probes must not cancel into a
            # seemingly valid zero cross derivative.
            mixed = x -> (x[1] != z[1] && x[2] != z[2]) ? bad : sum(abs2, x .- z)
            @test profile_value(mixed, res) == 0.0
        end
        @test isnan(profile_value(x -> error("failed NLL"), res))
        failed_probe = x -> x == z ? 0.0 : error("failed probe")
        @test profile_value(failed_probe, res) == 0.0
        @test_throws InterruptException profile_value(x -> throw(InterruptException()), res)
        interrupted_probe = x -> x == z ? 0.0 : throw(InterruptException())
        @test_throws InterruptException profile_value(interrupted_probe, res)
        @test O.minimizer(res) == z

        invalid_res = deepcopy(res)
        O.minimizer(invalid_res)[1] = Inf
        @test isnan(profile_value(x -> 0.0, invalid_res))
    end

    @testset "Profile crossings and intentional endpoints" begin
        side = DRModels._profile_side
        failed = DRModels._profile_eval_failed
        @test !failed(Inf)
        @test !failed(0.0)
        @test failed(NaN)
        @test failed(-Inf)
        @test failed(1e16)

        f = v -> (v - 0.5)^2
        @test side(f, 0.5, 0.04, -1) ≈ 0.3 atol = 1e-6
        @test side(f, 0.5, 0.04, +1) ≈ 0.7 atol = 1e-6
        @test side(v -> 0.0, 0.5, 1.0, -1) == 0.0
        edge = v -> v >= 1.0 ? Inf : 0.0
        upper = side(edge, 0.5, 1.0, +1)
        @test 1.0 - 1e-6 <= upper <= 1.0

        # Failed evaluations are not crossings. A real crossing before a
        # failed region can still be recovered by bisection.
        recoverable = v -> v >= 0.8 ? NaN : (v - 0.5)^2
        @test side(recoverable, 0.5, 0.04, +1) ≈ 0.7 atol = 1e-6
        for bad in (NaN, -Inf, 1e16)
            unresolved = v -> v >= 0.6 ? bad : 0.0
            bound = @test_logs (:warn, r"heritability profile CI arm unresolved") side(unresolved, 0.5, 1.0, +1)
            @test isnan(bound)
        end
    end

    @testset "Public Gaussian variance-ratio contracts" begin
        rng = Xoshiro(1430)
        ng = 30
        nr = 6
        g = repeat(string.(1:ng); inner = nr)
        b = randn(rng, ng)
        y = 1.5 .+ repeat(b; inner = nr) .+ 0.65 .* randn(rng, ng * nr)
        data = (; y, g)
        fit = DRModels.drm(DRModels.bf(@formula(y ~ 1 + (1 | g)),
                                      @formula(sigma ~ 1)),
                           DRModels.Gaussian(); data = data)

        d = DRModels.heritability(fit)
        p = DRModels.heritability(fit; component = :g, method = :profile, level = 0.90)
        @test p isa NamedTuple
        @test keys(p) == (:estimate, :corrected, :bias, :se, :ci, :level, :method, :status)
        @test keys(p.ci) == (:lower, :upper)
        @test p.method === :profile
        @test p.level == 0.90
        @test p.status === :ok
        @test p.estimate ≈ d.estimate
        @test p.corrected == p.estimate
        @test p.bias == 0.0
        @test isnan(p.se)
        @test 0.0 < p.ci.lower < p.estimate < p.ci.upper < 1.0
        @test d.method === :delta
        @test 0.0 <= d.ci.lower <= d.estimate <= d.ci.upper <= 1.0
        @test DRModels.icc(fit).estimate ≈ d.estimate
        @test DRModels.repeatability(fit).estimate ≈ d.estimate

        rp = DRModels.repeatability(fit; method = :profile, level = 0.90)
        @test rp.method === :profile
        @test rp.estimate ≈ p.estimate
        @test rp.ci.lower ≈ p.ci.lower atol = 1e-6
        @test rp.ci.upper ≈ p.ci.upper atol = 1e-6
        @test rp.status === p.status
        @test_throws ArgumentError DRModels.heritability(fit; method = :invalid)
        @test_throws ErrorException DRModels.heritability(fit; component = :missing_group)
    end
end

end