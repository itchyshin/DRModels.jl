using DRModels, Test, LinearAlgebra, SparseArrays
import ForwardDiff

# drmTMB 0.9.0, 58d51ecda9ef5fab266a06c7428e5373f7ddaa1b (Totoro, pkgload::load_all).
# drmTMB(bf(y ~ x + meta_V(V = V) + relmat(1 | id, Q = Q), sigma ~ x),
#        data = d, REML = FALSE), and variants below. R used dimnames = list(ids, ids).
@testset "Refs #2138 relmat covariance and precision" begin
    i = 1:60
    ids = string.("g", 1:10)
    g = repeat([4, 8, 3, 6, 10, 5, 2, 9, 1, 7], 6)
    x = cos.(1.7 .* i)
    y = @. 0.4 - 0.6*x + sin(2.4*g) + (0.5 + 0.12*x)*(cos(0.63*i) + sin(1.34*i))
    h = repeat(1:6, inner = 10)
    d = (; y = Union{Float64,Missing}[y...],
         x = Union{Float64,Missing}[x...], id = ids[g], h)
    d.y[1] = missing
    d.y[g .== 5] .= missing
    d.x[13] = missing
    K = [(1+a/20)*(1+b/20)*0.45^abs(a-b) for a in 1:10, b in 1:10]
    Q = sparse(inv(Symmetric(K)))
    V = [0.04*0.55^abs(a-b) for a in i, b in i] + Diagonal(i ./ 2000)
    f = bf(@formula(y ~ x + relmat(1 | id)), @formula(sigma ~ x))
    f0 = bf(@formula(y ~ x + relmat(1 | id)), @formula(sigma ~ 1))

    function check(fit, ll, beta, sd, first3)
        @test fit.converged
        @test fit.nobs == 52
        @test loglik(fit) ≈ ll atol=1e-7
        @test vcat(coef(fit, :mu), coef(fit, :sigma)) ≈ beta atol=1e-5
        @test exp.(coef(fit, :resd)) ≈ sd atol=1e-5
        @test fitted(fit)[1:3] ≈ first3 atol=1e-5
    end

    for provider in ((; K), (; Q))
        @testset "dense V with $(first(keys(provider)))" begin
            fit = drm(f, Gaussian(); data=d, ids, V, provider...)
            check(fit, -41.9255975405277, [0.5710226823, -0.6570508512, -1.1885591884, 0.4701102806],
                  [0.9352641439], [1.3772173149, 0.8159340477, 0.4923265226])
            @test ranef(fit)[:id][1:2] ≈ [0.9381315536, -1.3539329362] atol=1e-5
            @test length(ranef(fit)[:id]) == 10
            check(drm(f0, Gaussian(); data=d, ids, V, method=:REML, provider...),
                  -45.0489082338354, [0.5798592762, -0.6444725505, -1.0463794330],
                  [0.9958650114], [1.3525257786, 0.7637092524, 0.4606306977])
        end
    end

    @testset "no sampling error" begin
        check(drm(f, Gaussian(); data=d, ids, Q), -40.7465927205004,
              [0.5765860392, -0.6570224126, -0.9909874092, 0.2984274081],
              [0.9418410154], [1.3719807554, 0.8419738771, 0.4929576306])
    end

    @testset "independent relmat intercept and slope" begin
        fs = bf(@formula(y ~ x + relmat(1 + x | id)), @formula(sigma ~ 1))
        ds = merge(d, (; y = d.y .+ 1.4 .* x .* cos.(1.4 .* g)))
        check(drm(fs, Gaussian(); data=ds, ids, V, Q), -59.6887834243327,
              [0.5824099870, -0.7114318412, -0.9652839064], [0.9290873179, 0.9061866174],
              [1.0983616501, 0.4381069685, -0.2488142609])
        check(drm(fs, Gaussian(); data=ds, ids, V, K, method=:REML), -58.9603200821203,
              [0.5827029544, -0.7109158623, -0.9682938379], [0.9914821803, 0.9716685296],
              [1.0975934849, 0.4386068157, -0.2505953978])
    end

    @testset "ordinary plus relmat intercept" begin
        fm = bf(@formula(y ~ x + relmat(1 | id) + (1 | h)), @formula(sigma ~ 1))
        dm = merge(d, (; y = d.y .+ sin.(h) .+ 0.7 .* x .* cos.(1.4 .* g)))
        check(drm(fm, Gaussian(); data=dm, ids, V, Q), -62.6359210211727,
              [0.5875494659, -0.7212969046, -0.7288266122], [0.8041328375, 0.9213968922],
              [1.9416048750, 1.2708306962, 0.8907878501])
    end
    @testset "matching mean and log-scale intercepts" begin
        fp = bf(@formula(y ~ x + relmat(1 | id)), @formula(sigma ~ 1 + relmat(1 | id)))
        yp = @. 0.4 - 0.6*x + sin(2.4*g) + 0.5*exp(0.68*cos(1.6*g))*(cos(0.63*i) + sin(1.34*i))
        dp = merge(d, (; y = ifelse.(ismissing.(d.y), missing, yp)))
        fit = drm(fp, Gaussian(); data=dp, ids, V, Q)
        check(fit, -44.8952562165511, [0.6716262637, -0.6409672965, -1.1021591219],
              [0.8752031527, 0.3655382088], [1.3897794800, 0.7746235258, 0.6058131324])
        @test 0.999999 * tanh(only(coef(fit, :cor))) ≈ 0.7311246805 atol=1e-5
        @test fit.scales[:sigma][1:3] ≈ [0.4213924942, 0.3604727638, 0.3194246593] atol=1e-5
        plain = drm(fp, Gaussian(); data=dp, ids, K)
        check(plain, -43.3703511434201, [0.6718990593, -0.6475272864, -0.9569597299],
              [0.8820876222, 0.2978411521], [1.4022556064, 0.7891748671, 0.6089225138])
        @test 0.999999 * tanh(only(coef(plain, :cor))) ≈ 0.7312687690 atol=1e-5
        @test_throws ArgumentError drm(fp, Gaussian(); data=dp, ids, V, Q, method=:REML)
    end

    @testset "paired joint derivatives away from the mode" begin
        M = [0.3 0.0; 0.0 0.5; 0.4 0.0]
        D = [0.2 0.1; -0.2 0.1; 0.0 0.3]
        at(z, deriv) = DRModels._relmat_pair_joint(z, deriv, y[1:3], x[1:3], M, D, V[1:3,1:3])
        z = [0.4, -0.1]
        _, grad, H = at(z, true)
        @test grad ≈ ForwardDiff.gradient(v -> first(at(v, false)), z) atol=1e-10
        @test H ≈ ForwardDiff.hessian(v -> first(at(v, false)), z) atol=1e-10
    end
    @testset "matrix validation and measured rows" begin
        # An unmeasured row of V does not enter the likelihood.
        omitted = copy(V)
        omitted[1,1] = -4
        perm = reverse(1:10)
        check(drm(f0, Gaussian(); data=d, ids=ids[perm], V=omitted, Q=Q[perm,perm]),
              -43.8153907550660, [0.5791773380, -0.6441992707, -1.0626066321],
              [0.9351046205], [1.3512521728, 0.7595077476, 0.4590561211])
        badV = copy(V)
        badV[2,3] = 0.2
        @test_throws ArgumentError drm(f, Gaussian(); data=d, ids, V=badV, K)
        @test_throws ArgumentError drm(f, Gaussian(); data=d, ids, V=-V, K)
        @test_throws ArgumentError drm(f, Gaussian(); data=d, ids, V, K, weights=fill(2.0,60))
        @test_throws ArgumentError drm(f, Gaussian(); data=d, ids=string.("wrong",1:10), V, K)
    end
    @test_throws ArgumentError drm(f, Gaussian(); data=d, ids, V, K, Q)
    @test_throws ArgumentError drm(f, Gaussian(); data=d, ids, V, Q, method=:REML)
    @test_throws ArgumentError drm(f, Gaussian(); data=d, ids, V, Q=-Q)
    @test_throws ArgumentError drm(f, Gaussian(); data=d, ids=fill("g1",10), V, K)
    @test_throws ArgumentError drm(f, Gaussian(); data=d, ids, V=V[2:end,2:end], K)
end
