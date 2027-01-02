module TestSeparationLinkResidW11A

using Test
using Random
using LinearAlgebra
import DRModels

const D = DRModels
const lr = D.link_residual

@testset "w11a separation and link residual contracts" begin
    rng = Random.Xoshiro(0x7311109)

    @testset "signed constraints and design validation" begin
        X = [1.0 -2.0; 1.0 -1.0; 1.0 1.0; 1.0 2.0]
        s = [0.0, 0.0, 1.0, 1.0]
        ntr = ones(4)
        d = D._detect_separation(X, s, ntr)
        @test d.separated && d.conclusive
        @test d.flagged == [1, 2]
        @test d.flagged isa Vector{Int}
        @test D._detect_separation(X, s, ntr; maxiter = Int32(100)) == d
        @test D._detect_separation(X, 4 .* s, ntr) == d
        @test D._detect_separation(X, UInt8.(4 .* s), UInt8.(ntr)) == d
        @test D._detect_separation(X, 0.5 .* s, 0.5 .* ntr) == d
        @test D._detect_separation(X .* [1e-200 1e200], s, ntr) == d
        @test D._detect_separation(X .* [1e200 1e-200], s, ntr) == d
        @test D._detect_separation(Int.(X), Int.(s), ones(Int, 4)) == d
        @test D._detect_separation(view(X, :, :), view(s, :), view(ntr, :)) == d
        @test D._detect_separation(Float32.(X), s, ntr) == d
        tiny = BigFloat("1e-500")
        tinyX = hcat(ones(BigFloat, 4), tiny .* X[:, 2])
        @test_throws ArgumentError D._detect_separation(tinyX, s, ntr)
        hugeX = hcat(ones(BigFloat, 4), BigFloat("1e500") .* X[:, 2])
        @test_throws ArgumentError D._detect_separation(hugeX, s, ntr)
        @test !D._detect_separation(X, ones(4), fill(2, 4)).separated
        @test !D._detect_separation(X, zeros(4), zeros(4)).separated
        @test D._detect_separation(vcat(X, [1.0 100.0]), [s; 0.0], [ntr; 0.0]) == d
        @test D._detect_separation(vcat(X, zeros(1, 2)), [s; 1.0], [ntr; 2.0]) == d
        aliased = D._detect_separation(hcat(X, 2 .* X[:, 2], zeros(4)), s, ntr)
        @test aliased.separated && aliased.conclusive
        @test aliased.flagged == [1, 2, 3]
        tied = D._detect_separation([1.0 0.0; 1.0 1.0], [1, 1], [2, 1])
        @test tied == (separated = true, flagged = [2], conclusive = true)
        for Z in (zeros(0, 2), zeros(3, 0), zeros(3, 2), zeros(0, 0))
            n = size(Z, 1)
            result = D._detect_separation(Z, zeros(n), ones(n))
            @test result == (separated = false, flagged = Int[], conclusive = true)
            A, keep, alias, coef = D._sep_constraints(Z, zeros(n), ones(n))
            @test size(A) == (0, 0) && isempty(keep) && isempty(alias)
            @test size(coef) == (0, 0)
        end
        for bad in (NaN, Inf, -Inf)
            badX = copy(X); badX[1, 1] = bad
            @test_throws ArgumentError D._detect_separation(badX, s, ntr)
            @test_throws ArgumentError D._sep_constraints(badX, zeros(4), zeros(4))
            @test_throws ArgumentError D._detect_separation(X, [bad; s[2:end]], ntr)
            @test_throws ArgumentError D._detect_separation(X, s, [bad; ntr[2:end]])
        end
        @test_throws ArgumentError D._sep_constraints(X, [-1; s[2:end]], ntr)
        @test_throws ArgumentError D._sep_constraints(X, s, [-1; ntr[2:end]])
        @test_throws ArgumentError D._sep_constraints(X, [missing, 0, 1, 1], ntr)
        @test_throws ArgumentError D._sep_constraints(X, reshape(s, :, 1), ntr)
        @test_throws ArgumentError D._sep_constraints(X, s, 1)
        @test_throws DimensionMismatch D._detect_separation(X, s[1:3], ntr)
        @test_throws DimensionMismatch D._detect_separation(X, s, [ntr; 1.0])
        @test_throws DimensionMismatch D._detect_separation(zeros(0, 2), [0.0], Float64[])
        for bad in (-1, 1.5, 2.0, Inf, NaN, true, "10", big(typemax(Int)) + 1)
            @test_throws ArgumentError D._detect_separation(X, s, ntr; maxiter = bad)
            @test_throws ArgumentError D._detect_separation(zeros(0, 0), Float64[], Float64[]; maxiter = bad)
        end
        # Zero is a real budget, not a request for the default. A direction
        # already satisfying KKT still needs no inner iterations.
        @test D._detect_separation(ones(2, 1), ones(2), ones(2); maxiter = 0).separated
        exhausted = D._detect_separation(ones(3, 1), [0, 0, 1], ones(3); maxiter = 0)
        @test exhausted == (separated = false, flagged = Int[], conclusive = false)
    end

    @testset "extreme finite row scaling" begin
        hi = floatmax(Float64)
        lo = nextfloat(0.0)
        for x in ([lo, lo, hi], [hi, hi, lo], [hi, hi, hi, hi], [lo, lo, lo, lo])
            A, keep, alias, coef = D._sep_constraints(reshape(x, :, 1), ones(length(x)), ones(length(x)))
            @test keep == [1]
            @test isempty(alias) && isempty(coef)
            @test all(isfinite, A)
            @test A ≈ ones(length(x), 1)
        end
        extreme = [lo lo; lo -lo; hi hi]
        A, keep, _, _ = D._sep_constraints(extreme, ones(3), ones(3))
        @test keep == [1, 2]
        @test all(isfinite, A)
        @test all(i -> isapprox(norm(A[i, :]), 1.0), axes(A, 1))
        @test D._detect_separation(extreme, ones(3), ones(3)).separated
    end

    @testset "least squares, NNLS and numerical failure" begin
        E = randn(rng, 6, 2)
        z = randn(rng, 2)
        @test D._sep_lstsq(E, E * z) ≈ z
        f = E * z
        @test D._sep_lstsq(view(E, :, :), view(f, :)) ≈ z
        @test D._sep_lstsq([1 0; 0 1], Int32[2, 3]) ≈ [2.0, 3.0]
        @test D._sep_lstsq(zeros(Float32, 0, 3), Float32[NaN]) == zeros(3)
        @test_throws ArgumentError D._sep_lstsq(fill(BigFloat("1e-500"), 1, 1), [1])
        dependent = hcat(E, 2 .* E[:, 2])
        sol = D._sep_lstsq(dependent, E * z)
        @test dependent * sol ≈ E * z
        @test count(iszero, sol[2:3]) == 1
        @test D._sep_lstsq(zeros(0, 3), ones(3)) == zeros(3)
        @test D._sep_lstsq(zeros(3, 0), ones(3)) == Float64[]
        @test D._sep_lstsq(zeros(3, 2), ones(3)) == zeros(2)
        @test_throws DimensionMismatch D._sep_lstsq(E, ones(5))
        @test_throws DimensionMismatch D._sep_lstsq(zeros(3, 0), ones(2))
        @test_throws DimensionMismatch D._sep_nnls(E, ones(6), 10)
        @test_throws DimensionMismatch D._sep_nnls(zeros(0, 2), ones(1), 0)
        @test_throws ArgumentError D._sep_nnls(E, ones(2), -1)
        @test_throws ArgumentError D._sep_nnls(E, ones(2), true)
        for bad in (Inf, -Inf, NaN)
            badE = copy(E); badE[1, 1] = bad
            @test_throws ArgumentError D._sep_lstsq(badE, ones(6))
            @test_throws ArgumentError D._sep_lstsq(E, fill(bad, 6))
            @test_throws ArgumentError D._sep_nnls(badE, ones(2), 10)
            @test_throws ArgumentError D._sep_nnls(E, [bad, 0.0], 10)
        end
        emptyrows = D._sep_nnls(zeros(0, 2), [1.0, -2.0], 0)
        @test emptyrows == (r = [1.0, -2.0], converged = true, iter = 0)
        @test D._sep_nnls(zeros(3, 0), Float64[], 0) == (r = Float64[], converged = true, iter = 0)
        @test D._sep_nnls(zeros(3, 2), ones(2), 0).converged
        A = [1.0 0.0; -1.0 0.0; 0.0 1.0; 0.0 -1.0]
        c = [2.0, -3.0]
        nn = D._sep_nnls(A, c, 100)
        @test nn.converged && nn.iter > 0
        @test norm(nn.r) <= D._SEP_RESID_TOL * norm(c)
        @test all(A * nn.r .>= -1e-8)
        @test c == [2.0, -3.0]
        @test D._sep_nnls(view(A, :, :), view(c, :), Int32(100)) == nn
        @test D._sep_nnls(Float32.(A), Int.(c), 100) == nn
        @test_throws ArgumentError D._sep_nnls(fill(BigFloat("1e-500"), 1, 1), [1], 10)
        stopped = D._sep_nnls(A, c, 0)
        @test !stopped.converged && stopped.iter == 1
        @test stopped.r == c
        # Duplicate and opposite rows exercise degenerate passive sets.
        dup = vcat(A, A, zeros(1, 2))
        @test D._sep_nnls(dup, c, 100).converged
        @test D._sep_nnls(dup, zeros(2), 0).iter == 0
        hi = floatmax(Float64)
        overflow_norm = D._sep_nnls(ones(1, 2), [hi, hi], 10)
        @test !overflow_norm.converged && all(isfinite, overflow_norm.r)
        overflow_dot = D._sep_nnls(fill(hi, 1, 1), [2.0], 10)
        @test !overflow_dot.converged && all(isfinite, overflow_dot.r)
        @test_throws OverflowError D._sep_lstsq(fill(1e-200, 1, 1), [1e200])
    end

    @testset "near rule, missing diagnostics and strict cutoffs" begin
        near = D._near_separation
        @test near([0.0], [40.0], [1000.0], [1.0]) == [1]
        @test near([1.0], [-40.0], [1000.0], [1.0]) == [1]
        @test near([0.5], [40.0], [1000.0], [1.0]) == Int[]
        @test near(Float64[], [40.0], [1000.0], [1.0]) == Int[]
        @test near([0.0], Float64[], Float64[], Float64[]) == Int[]
        @test near([D._SEP_NEAR_P], [40.0], [1000.0], [1.0]) == Int[]
        @test near([0.0], [D._SEP_NEAR_SPAN], [1000.0], [1.0]) == Int[]
        @test near([0.0], [50.0], [1000.0], [1.0]) == Int[]
        @test near([0.0], [40.0, -40.0], [1000.0, 1000.0], [0.0, 1.0]) == [2]
        @test near([0.0], [40.0], [0.0], [1.0]) == Int[]
        @test near([0.0], [40.0], [-1000.0], [1.0]) == Int[]
        @test near([0.0], [40.0], [1000.0], [-1.0]) == Int[]
        for bad in (NaN, Inf, -Inf, missing)
            @test isempty(near([bad], [40.0], [1000.0], [1.0]))
            @test isempty(near([0.0], [bad], [1000.0], [1.0]))
            @test isempty(near([0.0], [40.0], [bad], [1.0]))
            @test isempty(near([0.0], [40.0], [1000.0], [bad]))
        end
        @test isempty(near([-0.1, 1.1], [40.0], [1000.0], [1.0]))
        @test near([NaN, 0.0], [40.0], [1000.0], [1.0]) == [1]
        @test_throws DimensionMismatch near([0.5], [40.0], Float64[], [1.0])
        @test_throws DimensionMismatch near([0.5], [40.0], [1000.0], [1.0, 1.0])
    end

    @testset "binomial covariance and geometry" begin
        X = [1.0 0.0; 1.0 1.0]
        s = [1.0, 1.0]; ntr = [2.0, 1.0]
        θ = [0.0, 40.0]; μ = [0.5, 1.0]
        V = [2.0 0.25; 0.25 3.0]
        original = copy(V)
        names = ["intercept", "slope"]
        result = @test_logs (:warn, r"complete separation") D._separation_check(X, s, ntr, θ, V, μ, names)
        masked, separated = result
        @test separated
        @test masked !== V && V == original
        @test masked[1, 1] == 2.0 && masked[2, 2] == Inf
        @test isnan(masked[1, 2]) && isnan(masked[2, 1])
        guard = @test_logs (:warn, r"complete separation") D._separation_guard(X, s, ntr, θ, V, μ, names)
        @test isequal(guard, masked)
        for structured in (Diagonal([2.0, 3.0]), Symmetric(V), [2 0; 0 3], Float32.(V), view(V, :, :))
            before = Matrix(structured)
            out, flag = @test_logs (:warn, r"complete separation") D._separation_check(X, s, ntr, θ, structured, μ, names)
            @test flag && out[1, 1] == 2 && out[2, 2] == Inf
            @test isnan(out[1, 2]) && isnan(out[2, 1])
            @test structured == before
            if eltype(structured) == Float32
                @test eltype(out) == Float32
            end
            same, flag = D._separation_check(X, s, [2.0, 2.0], θ, structured, μ, names)
            @test same === structured && !flag
        end
        failed = fill(NaN, 2, 2)
        masked_failed, flag = @test_logs (:warn, r"complete separation") D._separation_check(X, s, ntr, θ, failed, μ, names)
        @test flag && masked_failed[2, 2] == Inf && isnan(masked_failed[1, 1])
        @test all(isnan, failed)
        # Even a non-PSD covariance is a reporting diagnostic, not an input
        # to the exact cone. No separation means no masking or mutation.
        indefinite = [1.0 2.0; 2.0 1.0]
        same, flag = D._separation_check(X, s, [2.0, 2.0], θ, indefinite, μ, names)
        @test same === indefinite && !flag
        same, flag = D._separation_check(zeros(0, 2), Float64[], Float64[], θ, V, Float64[], names)
        @test same === V && !flag
        @test_throws DimensionMismatch D._separation_check(X, s, ntr, [0.0], V, μ, names)
        @test_throws DimensionMismatch D._separation_check(X, s, ntr, θ, V, [0.5], names)
        @test_throws DimensionMismatch D._separation_check(X, s, ntr, θ, V, μ, ["a"])
        @test_throws DimensionMismatch D._separation_check(X, s, ntr, θ, zeros(2, 3), μ, names)
        @test_throws DimensionMismatch D._separation_check(X, s, ntr, θ, zeros(1, 1), μ, names)
        @test_throws ArgumentError D._separation_check(X, s, ntr, θ, ones(2), μ, names)
        @test_throws ArgumentError D._separation_check(X, s, ntr, θ, V, μ, names; maxiter = -1)
        # For a single positive predictor the signed, normalised rows are
        # -1, -1, +1. The first NNLS step is required to rule out separation.
        Xn = reshape([1.0, 2.0, 3.0], :, 1)
        sn = [0.0, 0.0, 1.0]; nn = ones(3)
        Vn = fill(1e6, 1, 1); μn = [0.0, 0.5, 1.0]
        args = (Xn, sn, nn, [40.0], Vn, μn, ["x"])
        unchanged, flag = D._separation_check(args...)
        @test unchanged === Vn && !flag
        nearV, flag = @test_logs (:warn, r"near-separation") D._separation_check(args...; maxiter = 0)
        @test !flag && nearV[1, 1] == Inf && Vn[1, 1] == 1e6
        inconclusive, flag = @test_logs (:warn, r"inconclusive") D._separation_check(args...; maxiter = 0, near_logit = false)
        @test inconclusive === Vn && !flag
        badV = fill(NaN, 1, 1)
        inconclusive, flag = @test_logs (:warn, r"inconclusive") D._separation_check(Xn, sn, nn, [40.0], badV, μn, ["x"]; maxiter = 0)
        @test inconclusive === badV && !flag
    end

    @testset "count existence and covariance mappings" begin
        X = [1.0 0.0; 1.0 1.0]
        names = ["intercept", "slope"]
        V = Matrix{Float64}(I, 3, 3)
        stable, flag = D._count_mle_existence_guard(X, [1.0, 2.0], V, names)
        @test stable === V && !flag
        masked, flag = @test_logs (:warn, r"does not exist") D._count_mle_existence_guard(X, [1.0, 0.0], V, names; idx = [3, 1])
        @test flag && masked[1, 1] == Inf
        @test masked[2:3, 2:3] == V[2:3, 2:3]
        @test all(isnan, masked[1, 2:3]) && all(isnan, masked[2:3, 1])
        @test V == Matrix{Float64}(I, 3, 3)
        masked2, flag = @test_logs (:warn, r"does not exist") D._count_mle_existence_guard(X, [1, 0], V, names; idx = (3, 1))
        @test flag && isequal(masked2, masked)
        for structured in (Diagonal(ones(3)), Symmetric(V), Matrix{Int}(I, 3, 3))
            out, flag = @test_logs (:warn, r"does not exist") D._count_mle_existence_guard(X, [1, 0], structured, names; idx = (3, 1))
            @test flag && isequal(out, masked)
            @test structured == V
            same, flag = D._count_mle_existence_guard(X, [1, 2], structured, names)
            @test same === structured && !flag
        end
        allzero, flag = @test_logs (:warn, r"does not exist") D._count_mle_existence_guard(ones(3, 1), zeros(3), V, ["intercept"])
        @test flag && allzero[1, 1] == Inf && allzero[2, 2] == 1.0
        emptyV, flag = D._count_mle_existence_guard(zeros(0, 2), Float64[], V, names)
        @test emptyV === V && !flag
        noX, flag = D._count_mle_existence_guard(zeros(2, 0), zeros(2), zeros(0, 0), String[])
        @test isempty(noX) && !flag
        for bad in (NaN, Inf, -Inf, -1.0, missing)
            @test_throws ArgumentError D._count_mle_existence_guard(X, [bad, 1.0], V, names)
        end
        @test_throws DimensionMismatch D._count_mle_existence_guard(X, [1], V, names)
        @test_throws DimensionMismatch D._count_mle_existence_guard(X, ones(2), V, ["a"])
        @test_throws DimensionMismatch D._count_mle_existence_guard(X, ones(2), zeros(2, 3), names)
        @test_throws DimensionMismatch D._count_mle_existence_guard(X, ones(2), V, names; idx = [1])
        for idx in ([0, 1], [-1, 1], [1, 4], [1, 1], [1.0, 2.0], [true, false], (1, missing), 1)
            @test_throws ArgumentError D._count_mle_existence_guard(X, ones(2), V, names; idx = idx)
        end
    end

    @testset "link residual formulas and unused arguments" begin
        g = D.Gaussian(); p = D.Poisson(); b = D.Binomial()
        beta = D.Beta(); gamma = D.Gamma(); nb = D.NegBinomial2()
        @test lr(g; dispersion = 2) === 2.0
        @test lr(g, NaN; dispersion = 2.0) === 2.0
        @test lr(g; dispersion = 0.0) == 0.0
        @test lr(g; dispersion = 2.0f0) === 2.0f0
        @test lr(p, 2.0) ≈ log(1.5)
        @test lr(p, 2.0; dispersion = NaN) == lr(p, 2.0)
        @test lr(p, 0.0) == lr(p, 1e-20) == lr(p, 1e-12) == log1p(1e12)
        @test lr(p, floatmax(Float64)) > 0
        @test lr(b) == π^2 / 3
        @test lr(b, NaN; dispersion = -Inf) == lr(b)
        @test lr(beta, 0.5; dispersion = 2.0) ≈ π^2 / 3
        @test lr(beta, 0.25; dispersion = 4.0) ≈ π^2 / 3 - 1.25
        @test lr(beta, 0.25; dispersion = 4.0) ≈ lr(beta, 0.75; dispersion = 4.0)
        @test lr(gamma; dispersion = 1.0) ≈ π^2 / 6
        @test lr(gamma, NaN; dispersion = 0.5) ≈ π^2 / 6 - 1
        @test lr(nb; dispersion = 1) ≈ π^2 / 6
        @test lr(nb, -Inf; dispersion = 2.0) ≈ π^2 / 6 - 1
        @test lr(gamma; dispersion = nextfloat(0.0)) == nextfloat(0.0)
        for φ in (0.1, 0.5, 1.0, 4.0, 100.0)
            @test lr(gamma; dispersion = φ) ≈ lr(nb; dispersion = inv(φ))
            @test isfinite(lr(beta, 0.2; dispersion = φ))
        end
        @test lr(p, 1.0) > lr(p, 2.0) > 0
        @test lr(nb; dispersion = 1.0) > lr(nb; dispersion = 2.0) > 0
        @test lr(gamma; dispersion = 1.0) < lr(gamma; dispersion = 2.0)
    end

    @testset "link residual domain and representation errors" begin
        g = D.Gaussian(); p = D.Poisson(); beta = D.Beta()
        gamma = D.Gamma(); nb = D.NegBinomial2()
        for bad in (-1.0, -Inf)
            @test_throws DomainError lr(g; dispersion = bad)
            @test_throws DomainError lr(p, bad)
            @test_throws DomainError lr(beta, bad; dispersion = 1.0)
        end
        for bad in (-1.0, -Inf, -0.0)
            @test_throws DomainError lr(beta, 0.5; dispersion = bad)
            @test_throws DomainError lr(gamma; dispersion = bad)
            @test_throws DomainError lr(nb; dispersion = bad)
        end
        # Trial points of an optimiser, profile or bootstrap pass through.
        @test isnan(lr(g; dispersion = NaN))
        @test isnan(lr(p, NaN))
        @test isnan(lr(beta, 0.5; dispersion = NaN))
        @test isnan(lr(gamma; dispersion = NaN))
        @test isnan(lr(nb; dispersion = NaN))
        @test lr(g; dispersion = Inf) == Inf
        @test lr(p, Inf) == 0.0
        @test lr(beta, 0.0; dispersion = 2.0) == Inf
        @test lr(beta, 1.0; dispersion = 2.0) == Inf
        # Boundary dispersions keep their limiting values.
        @test lr(gamma; dispersion = 0.0) == 0.0
        @test lr(nb; dispersion = Inf) == 0.0
        @test lr(beta, 0.5; dispersion = Inf) == 0.0
        @test lr(nb; dispersion = 0.0) == Inf
        @test lr(beta, 0.5; dispersion = 0.0) == Inf
        @test lr(gamma; dispersion = Inf) == Inf
        for μ in (-0.1, 1.1)
            @test_throws DomainError lr(beta, μ; dispersion = 2.0)
        end
        for bad in (nothing, missing, [1.0], "1", 1.0 + 1.0im)
            @test_throws ArgumentError lr(g; dispersion = bad)
            @test_throws ArgumentError lr(p, bad)
            @test_throws ArgumentError lr(beta, bad; dispersion = 1.0)
            @test_throws ArgumentError lr(beta, 0.5; dispersion = bad)
            @test_throws ArgumentError lr(gamma; dispersion = bad)
            @test_throws ArgumentError lr(nb; dispersion = bad)
        end
        # A variance too large for Float64 is reported as Inf, not refused.
        @test lr(nb; dispersion = 1e-200) == Inf
        @test lr(gamma; dispersion = 1e200) == Inf
        @test_throws UndefKeywordError lr(g)
        @test_throws UndefKeywordError lr(beta, 0.5)
        @test_throws UndefKeywordError lr(gamma)
        @test_throws UndefKeywordError lr(nb)
        @test_throws MethodError lr(p)
        @test_throws MethodError lr(beta; dispersion = 1.0)
    end
end

end # module TestSeparationLinkResidW11A
