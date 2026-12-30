module TestLocscaleKernelsInferSimulateGuardsW12A

using Test, DRModels, Random
using SparseArrays: sparse
using LinearAlgebra: Diagonal

const D = DRModels

@testset "Location-scale kernel, inference and simulation guards" begin
    @testset "Beta-binomial count packing preserves exact counts" begin
        @test D._ls_bb_sn((0, 0)) == (0, 0)
        @test D._ls_bb_sn((0, 8)) == (0, 8)
        @test D._ls_bb_sn((8, 8)) == (8, 8)
        @test D._ls_bb_sn((3.0, 8.0)) === (3, 8)
        @test D._ls_bb_sn((2, 5.0)) === (2, 5)
        @test D._ls_bb_sn([2.0, 7.0]) === (2, 7)
        @test D._ls_bb_sn(view([99, 2, 7, 99], 2:3)) === (2, 7)
        @test D._ls_bb_sn(2 => 7) === (2, 7)
        @test D._ls_bb_sn(reshape([2, 7], 1, 2)) === (2, 7)
        @test D._ls_bb_sn(sparse(reshape([0, 7], 2, 1))) === (0, 7)
        @test D._ls_bb_sn((successes=1, trials=4)) === (1, 4)
        @test D._ls_bb_sn((Int8(2), Int16(9))) === (2, 9)
        @test D._ls_bb_sn((0, typemax(Int))) === (0, typemax(Int))
        @test_throws ArgumentError D._ls_bb_sn(())
        @test_throws ArgumentError D._ls_bb_sn((1,))
        @test_throws ArgumentError D._ls_bb_sn((1, 2, 3))
        @test_throws ArgumentError D._ls_bb_sn(Float64[])
        @test_throws ArgumentError D._ls_bb_sn([1, 2, 3])
        @test_throws ArgumentError D._ls_bb_sn(3)
        @test_throws ArgumentError D._ls_bb_sn(nothing)
        @test_throws ArgumentError D._ls_bb_sn(missing)
        @test_throws ArgumentError D._ls_bb_sn(zeros(2, 2))
        @test_throws DomainError D._ls_bb_sn((nothing, 4))
        @test_throws DomainError D._ls_bb_sn((1, missing))
        @test_throws DomainError D._ls_bb_sn((-1, 4))
        @test_throws DomainError D._ls_bb_sn((0, -1))
        @test_throws DomainError D._ls_bb_sn((5, 4))
        @test_throws DomainError D._ls_bb_sn((0.1, 4))
        @test_throws DomainError D._ls_bb_sn((2, 4.5))
        @test_throws DomainError D._ls_bb_sn((2.5, 4.5))
        @test_throws DomainError D._ls_bb_sn((NaN, 4))
        @test_throws DomainError D._ls_bb_sn((1, NaN))
        @test_throws DomainError D._ls_bb_sn((Inf, Inf))
        @test_throws DomainError D._ls_bb_sn((1, Inf))
        @test_throws DomainError D._ls_bb_sn((-Inf, 4))
        @test_throws DomainError D._ls_bb_sn((missing, 4))
        @test_throws DomainError D._ls_bb_sn((0, UInt(typemax(Int)) + UInt(1)))
        @test_throws DomainError D._ls_bb_sn((0, 1e30))

        bb = Val(:betabinomial)
        @test_throws DomainError D._ls_nll(bb, (1.2, 5), 0.0, 0.0)
        @test_throws DomainError D._ls_nll(bb, (6, 5), 0.0, 0.0)
        @test_throws ArgumentError D._ls_nll(bb, (1,), 0.0, 0.0)
        for kernel in (D._ls_grad, D._ls_hess)
            @test_throws DomainError kernel(bb, (1.2, 5), 0.0, 0.0)
            @test_throws DomainError kernel(bb, (6, 5), 0.0, 0.0)
            @test_throws ArgumentError kernel(bb, (1,), 0.0, 0.0)
            @test kernel(bb, (2, 5), 0.3, -0.2) == kernel(bb, (2.0, 5.0), 0.3, -0.2)
            @test all(isfinite, kernel(bb, (0, 5), 0.3, -0.2))
            @test all(isfinite, kernel(bb, (5, 5), 0.3, -0.2))
        end
        @test D._ls_nll(bb, (2, 5), 0.3, -0.2) == D._ls_nll(bb, (2.0, 5.0), 0.3, -0.2)
        @test isfinite(D._ls_nll(bb, (0, 5), 0.3, -0.2))
        @test isfinite(D._ls_nll(bb, (5, 5), 0.3, -0.2))
    end

    @testset "Positive response support is shared by all derivative orders" begin
        for kind in (Val(:gamma), Val(:lognormal))
            for y in (0, -1, 0.0, -0.0, -1.0, NaN, Inf, -Inf, missing, nothing)
                @test_throws DomainError D._ls_nll(kind, y, 0.2, -0.1)
                @test_throws DomainError D._ls_grad(kind, y, 0.2, -0.1)
                @test_throws DomainError D._ls_hess(kind, y, 0.2, -0.1)
            end
            for y in (1, 2, 1f0, 1e-12, 1.0, 2.5)
                @test isfinite(D._ls_nll(kind, y, 0.2, -0.1))
                @test all(isfinite, D._ls_grad(kind, y, 0.2, -0.1))
                @test all(isfinite, D._ls_hess(kind, y, 0.2, -0.1))
            end
        end
        # Gamma(shape=1, mean=1) is exponential with rate one.
        @test D._ls_nll(Val(:gamma), 2.5, 0.0, 0.0) ≈ 2.5
        @test D._ls_grad(Val(:gamma), 2.5, 0.0, 0.0)[1] ≈ -1.5
        @test D._ls_hess(Val(:gamma), 2.5, 0.0, 0.0)[1] ≈ 2.5
        # At the log-normal median, the residual vanishes but the Jacobian remains.
        @test D._ls_nll(Val(:lognormal), 2.0, log(2.0), 0.0) ≈ log(2.0) + 0.5 * log(2π)
        @test D._ls_grad(Val(:lognormal), 2.0, log(2.0), 0.0) == (0.0, 1.0)
        @test D._ls_hess(Val(:lognormal), 2.0, log(2.0), 0.0) == (1.0, 0.0, 0.0)
        # Zero counts remain valid for a distinct, count-valued leaf.
        @test D._ls_nll(Val(:poisson), 0.0, 0.0, NaN) ≈ 1.0
        @test D._ls_grad(Val(:poisson), 0.0, 0.0, Inf) == (1.0, 0.0)
    end

    @testset "Wald finite differences and variance boundaries" begin
        @test D._ls_check_fd_step(1e-5) === nothing
        @test D._ls_check_fd_step(1f-4) === nothing
        @test D._ls_check_fd_step(1) === nothing
        @test_throws ArgumentError D._ls_check_fd_step(0.0)
        @test_throws ArgumentError D._ls_check_fd_step(-0.0)
        @test_throws ArgumentError D._ls_check_fd_step(-1e-5)
        @test_throws ArgumentError D._ls_check_fd_step(NaN)
        @test_throws ArgumentError D._ls_check_fd_step(Inf)
        @test_throws ArgumentError D._ls_check_fd_step(-Inf)
        @test_throws ArgumentError D._ls_check_fd_step(nothing)
        @test_throws ArgumentError D._ls_check_fd_step(missing)
        # Empty parameters avoid evaluating the marginal gradient: the entry
        # point must still reject invalid steps before its finite-difference loop.
        X0 = zeros(1, 0)
        for h in (0, -1, Inf, NaN, nothing, missing)
            @test_throws ArgumentError D._ls_obs_information(
                Val(:gamma), [1.0], X0, X0, [1], 1, sparse(ones(1, 1)), Float64[]; h=h)
        end
        @test D._ls_se(nothing) === nothing
        @test isempty(D._ls_se(zeros(0, 0)))
        @test D._ls_se([4.0 0.5; 0.5 9.0]) == [2.0, 3.0]
        @test D._ls_se(Diagonal([0.25, 0.0625])) == [0.5, 0.25]
        @test D._ls_se(Diagonal([4, 9])) == [2.0, 3.0]
        @test D._ls_se(sparse([4.0 0.0; 0.0 9.0])) == [2.0, 3.0]
        se = D._ls_se(Diagonal([Inf, -Inf, NaN, -1.0, 0.0, -0.0, 4.0]))
        @test isnan(se[1])
        @test isnan(se[2])
        @test isnan(se[3])
        @test isnan(se[4])
        @test isnan(se[5])
        @test isnan(se[6])
        @test se[7] == 2.0
        @test D._ls_se(Diagonal([floatmin(Float64)]))[1] == sqrt(floatmin(Float64))
        @test D._ls_se(Diagonal([floatmax(Float64)]))[1] == sqrt(floatmax(Float64))
        @test D._ls_components([4.0 -3.0; -3.0 9.0]) == (sd_mu=2.0, sd_psi=3.0, cor_mu_psi=-0.5)
    end

    @testset "Bootstrap validates predictors before saturation" begin
        check = D._ls_bootstrap_check_predictors
        @test check([0.0], [0.0]) === nothing
        @test check([-1e3, 1e3], [1e3, -1e3]) === nothing
        @test check([floatmax(Float64)], [-floatmax(Float64)]) === nothing
        @test check(Float64[], Float64[]) === nothing
        @test check([1, 2], Float32[3, 4]) === nothing
        @test check(view([Inf, 1.0, 2.0], 2:3), [0.0, 1.0]) === nothing
        @test check(zeros(2, 0) * Float64[], zeros(2)) === nothing
        @test check(sparse(zeros(2, 0)) * Float64[], zeros(2)) === nothing
        @test_throws ArgumentError check([missing], [0.0])
        @test_throws ArgumentError check([0.0], [missing])
        @test_throws ArgumentError check([nothing], [0.0])
        @test_throws ArgumentError check([0.0], [nothing])
        @test_throws ArgumentError check([1.0 + 1.0im], [0.0])
        @test_throws ArgumentError check([1.0], Float64[])
        @test_throws ArgumentError check(Float64[], [1.0])
        @test_throws ArgumentError check([1.0, 2.0], [1.0])
        @test_throws ArgumentError check([NaN], [0.0])
        @test_throws ArgumentError check([Inf], [0.0])
        @test_throws ArgumentError check([-Inf], [0.0])
        @test_throws ArgumentError check([0.0], [NaN])
        @test_throws ArgumentError check([0.0], [Inf])
        @test_throws ArgumentError check([0.0], [-Inf])
        @test_throws ArgumentError check([0.0, Inf], [0.0, 1.0])
        @test_throws ArgumentError check([0.0, 1.0], [0.0, -Inf])
        @test isfinite(exp(clamp(Inf, -D.LS_PSI_CLAMP, D.LS_PSI_CLAMP)))
        @test isfinite(exp(clamp(-Inf, -D.LS_PSI_CLAMP, D.LS_PSI_CLAMP)))
    end

    @testset "Seeded bootstrap effects retain permutation and covariance loading" begin
        seed = 120412
        U = sparse([2.0 0.5; 0.0 4.0])
        L = [1.5 0.0; -0.25 0.75]
        perm = [2, 1]
        state = D._LSMarginalBootstrapState(Val(:gamma), ones(2, 1), ones(2, 1),
            [1, 2], U, perm, L, [0.1], [-0.2])
        rng = Random.Xoshiro(seed)
        effects = D._ls_bootstrap_effect(state, rng)
        E = randn(Random.Xoshiro(seed), 2, 2)
        # Independent back substitution, followed by the inverse row permutation.
        B = zeros(2, 2)
        B[1, :] .= E[2, :] ./ 4.0
        B[2, :] .= (E[1, :] .- 0.5 .* B[1, :]) ./ 2.0
        @test size(effects) == (2, 2)
        @test all(isfinite, effects)
        @test effects[:, 1] ≈ 1.5 .* B[:, 1]
        @test effects[:, 2] ≈ -0.25 .* B[:, 1] .+ 0.75 .* B[:, 2]
        @test effects == D._ls_bootstrap_effect(state, Random.Xoshiro(seed))
        @test effects != D._ls_bootstrap_effect(state, rng)
        @test state.perm == [2, 1]
        @test Matrix(state.U) == [2.0 0.5; 0.0 4.0]
        @test state.L == [1.5 0.0; -0.25 0.75]
        @test D._ls_bootstrap_check_predictors(effects[:, 1], effects[:, 2]) === nothing
    end
end

end # module TestLocscaleKernelsInferSimulateGuardsW12A
