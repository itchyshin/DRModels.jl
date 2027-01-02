using Test, DRModels, LinearAlgebra, Random

@testset "Experimental Gaussian calibrated confidence sets" begin
    n = 24
    X = hcat(ones(n), range(-.8,.8; length=n))
    K = [.82^abs(i-j) for i in 1:n, j in 1:n]
    rng = Xoshiro(431)
    V = 1.8K + .3I
    y = X * [1.,.6] + cholesky(Symmetric(V)).L * randn(rng,n)
    test_grid = [0.,.5,1.]
    nsim = 9
    panels = [y .+ .2randn(rng,n,nsim) for _ in test_grid]

    # Dense objective solves the original response problem and adds the
    # restricted determinant independently of the spectral contrast fit.
    function direct_nll(a,b,reml)
        C = cholesky(Symmetric(a*K + b*I))
        M = X' * (C \ X)
        beta = M \ (X' * (C \ y))
        resid = y - X * beta
        dof = reml ? n-size(X,2) : n
        (dof*log(2pi) + logdet(C) + dot(resid,C\resid) +
         (reml ? logdet(M) : 0.0)) / 2
    end
    for reml in (false,true)
        prep = DRModels._drm_cal_prepared(y,X,K,reml)
        ctx = DRModels._drm_cal_context(prep,y)
        free = DRModels._drm_cal_free(ctx)
        @test free.status == :ok
        @test free.nll ≈ direct_nll(free.a,free.b,reml) atol=1e-10
        for h in test_grid
            fixed = DRModels._drm_cal_fixed(ctx,:repeatability,h)
            @test fixed.status == :ok
            @test fixed.a/(fixed.a+fixed.b) ≈ h atol=1e-14
            @test fixed.nll ≈ direct_nll(fixed.a,fixed.b,reml) atol=1e-10
        end
        for v in [0.,.7,2.]
            fixed = DRModels._drm_cal_fixed(ctx,:variance,v)
            @test fixed.status == :ok
            @test fixed.a == v
            @test fixed.nll ≈ direct_nll(fixed.a,fixed.b,reml) atol=1e-10
        end
    end

    s = calibrated_confset(y,X,K; target=:icc, grid=test_grid, nsim, draws=panels, level=.9)
    @test s.experimental
    @test s.fit_status == :ok
    @test all(t -> t.fit_status == :ok && t.failed == 0,s.tests)
    @test s.tests[1].lower == s.tests[1].upper
    @test s.tests[2].status in (:retain,:reject)
    variance = calibrated_confset(y,X,K; grid=[0.,1.,3.], nsim=2, seed=41)
    @test variance.upper_tail_unresolved
    @test variance.status == :unresolved_upper_tail
    @test all(t -> t.fit_status == :ok && t.failed == 0,variance.tests)

    missing = copy(panels)
    missing[2] = fill(NaN,n,nsim)
    failed = calibrated_confset(y,X,K; target=:repeatability, grid=test_grid, nsim,
                                draws=missing, level=.9)
    @test failed.status == :partial_set
    @test failed.tests[2].status == :unresolved
    @test failed.tests[2].failed == nsim

    group = repeat(1:6; inner=4)
    singular_K = Float64.(group .== group')
    boundary = calibrated_confset(y,X,singular_K; target=:repeatability,
                                  grid=test_grid, nsim, draws=panels)
    @test boundary.status == :partial_set
    @test boundary.tests[end].fit_status == :singular_covariance
    @test boundary.tests[end].skipped == nsim
    @test boundary.tests[end].status == :invalid
    @test all(isnan,[boundary.tests[end].lr,boundary.tests[end].lower,boundary.tests[end].upper])
    unbounded = calibrated_confset(Float64.(group).^2,X,singular_K;
                                   target=:icc, grid=test_grid, nsim, draws=panels)
    @test unbounded.status == :unbounded_fit
    zero = calibrated_confset(X * [2.,1.],X,K; grid=test_grid, nsim, draws=panels)
    @test zero.status == :undefined_total
    @test all(t -> t.skipped == nsim,zero.tests)

    # The optimizer refines a boundary bracket when the interior minimum
    # is closer to zero than the first positive grid point.
    near_boundary = DRModels._drm_cal_scalar_objective(t -> (t - .013)^2)
    @test near_boundary.qualified
    @test near_boundary.value ≈ .013 atol=1e-10

    # A kernel may be positive definite on the REML contrasts even when the
    # full observation covariance is singular. The closure is unresolved.
    Xsmall = ones(5,1)
    U = qr(Xsmall).Q * Matrix{Float64}(I,5,5)
    Ksmall = U * Diagonal([0.,.1,.3,.9,3.]) * U'
    limit = calibrated_confset(U[:,end],Xsmall,Ksmall;
                               target=:repeatability, grid=test_grid, nsim=1)
    @test limit.status == :singular_covariance
    @test all(t -> t.skipped == 1,limit.tests)

    @test_throws ArgumentError calibrated_confset(y,X,Matrix{Float64}(I,n,n); grid=test_grid)
    @test_throws ArgumentError calibrated_confset(y,X,ones(n,n) + I; grid=test_grid)
    @test_throws ArgumentError calibrated_confset(y,X,K; target=:icc, grid=[0.,.5], nsim, draws=panels)
    @test_throws ArgumentError calibrated_confset(y,X,K; target=:correlation, grid=test_grid)
    @test_throws ArgumentError calibrated_confset(y,X,K; grid=test_grid, nsim, draws=[panels[1]])
end

@testset "Calibrated correlation on four pairs with a known REML solution" begin
    # On the space orthogonal to the intercept, K has three eigenvalues
    # of 2 for pair means and four of 0 for pair differences.
    a = repeat([-1., -1., 1., 1.], inner=2)
    b = repeat([-1., 1., -1., 1.], inner=2)
    e = repeat([-.5, .5], 4)
    Y = hcat(a + e, .5 .* a + b + a .* e)
    X = ones(8, 1)
    K = kron(Matrix{Float64}(I, 4, 4), ones(2, 2))
    # Half the difference of the two empirical contrast covariances.
    P = [13. 8.; 8. 17.] / 12
    rho = P[1, 2] / sqrt(P[1, 1] * P[2, 2])
    grid = [-1., rho, 1.]
    draws = [hcat(vec(Y), vec(Y)) for _ in grid]
    result = calibrated_correlation_set(Y, X, K; grid, nsim=2, draws)
    @test result.experimental
    @test result.fit_status == :ok
    @test result.estimate ≈ rho atol=1e-6
    @test abs(result.tests[2].lr) < 1e-7
    @test result.tests[2].status == :retain
    @test result.tests[2].failed == 0

    # Zero structured variance in the first trait leaves no correlation.
    zero_fit = calibrated_correlation_set(hcat(e, b + a .* e), X, K; grid, nsim=2)
    @test zero_fit.fit_status == :undefined_target
    @test isnan(zero_fit.estimate)
    @test all(t -> t.skipped == 2, zero_fit.tests)
end
