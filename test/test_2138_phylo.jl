module TestPhylo2138

using DRModels, Test

# drmTMB main 58d51ecda9ef5fab266a06c7428e5373f7ddaa1b, pkgload::load_all()
# on Totoro. For each formula use phylo(1 | sp, tree = tree), meta_V(V = v)
# where present, and drmTMB(bf(...), data = d, REML = FALSE/TRUE).
# References are logLik, coef, sdpars$mu and fitted()[c(1,16,47,64)].
@testset "phylo with crossed study effects and varying sigma (#2138)" begin
    # Height two exposes a unit conversion that a unit-height tree would hide.
    # Study order is numeric, but the first species observed is tip e, not a.
    tree = "(((a:1,b:1):0.5,(c:1,d:1):0.5):0.5,((e:1,f:1):0.5,(g:1,h:1):0.5):0.5);"
    i = 1:64
    k = repeat([5, 2, 4, 8, 1, 3, 6, 7], 8)
    study = repeat(1:8; inner = 8)
    sp = string.(collect('a':'h')[k])
    x, z = sin.(1.8 .* i), cos.(1.33 .* i)
    v = 0.01 .+ 0.002 .* (i .% 5)
    a = [-1, -0.7, 0.4, 0.6, 1.1, 0.5, -0.2, -0.6]
    b = [0.3, -0.4, 0.5, -0.7, 0.2, 0.8, -0.5, -0.1]
    y = 0.4 .+ 0.6 .* x .+ a[k] .+ b[study] .+ 0.4 .* exp.(0.3 .* z) .* sin.(2.3 .* i .+ k)
    data = (; y, x, z, sp, study, v)

    function check(form, method, ll, beta, sds, conditional)
        fit = drm(form, Gaussian(); data, tree, method)
        @test is_converged(fit)
        @test estimation_method(fit) == method
        @test loglik(fit) ≈ ll atol = 1e-7
        @test vcat(coef(fit, :mu), coef(fit, :sigma)) ≈ beta atol = 1e-6
        @test fitted(fit)[[1, 16, 47, 64]] ≈ conditional atol = 1e-6
        got = re_sd(fit; scale = :drmtmb, tree)
        @test keys(got) == keys(sds)
        for (group, sd) in sds
            @test got[group] ≈ sd atol = 1e-6
        end
        native = re_sd(fit)
        @test got[:study] == native[:study]
        return native
    end

    @testset "known sampling variances" begin
        form = bf(@formula(y ~ x + phylo(1 | sp) + (1 | study) + meta_V(v)), @formula(sigma ~ z))
        native = check(form, :ML, -32.539041006543,
              [0.375403739515, 0.600895208482, -1.500169498798, 0.317445321521],
              Dict(:study => 0.514812888094, :sp => 0.777660598014),
              [2.219410650360, -0.747068196827, 2.021354768320, 0.558310554988])
        @test native[:sp] ≈ 0.777660598014 / sqrt(2) atol = 1e-6
        check(form, :REML, -34.620233815571,
              [0.375415696451, 0.600921891413, -1.486168508503, 0.311030485960],
              Dict(:study => 0.521646992100, :sp => 0.822965346349),
              [2.220462942546, -0.747379279687, 2.022769038285, 0.557464715402])
    end

    @testset "same intercepts without sampling variances" begin
        form = bf(@formula(y ~ x + phylo(1 | sp) + (1 | study)), @formula(sigma ~ z))
        native = check(form, :ML, -32.706203541004,
              [0.375182266156, 0.597883382757, -1.363238886042, 0.251828383003],
              Dict(:study => 0.515730547045, :sp => 0.777315938061),
              [2.209449293202, -0.744155315525, 2.022643489544, 0.557247857792])
        @test native[:sp] ≈ 0.777315938061 atol = 1e-6
        check(form, :REML, -34.775373387998,
              [0.375181899856, 0.598026114161, -1.352918092129, 0.248710321987],
              Dict(:study => 0.522588391250, :sp => 0.822591770302),
              [2.210806580265, -0.744527729402, 2.024044241917, 0.556502555679])
    end

    @testset "independent study intercept and slope" begin
        form = bf(@formula(y ~ x + phylo(1 | sp) + (1 | study) + (0 + x | study)), @formula(sigma ~ z))
        check(form, :ML, -31.796155704712,
              [0.377691902557, 0.598531746026, -1.435471666549, 0.272524608662],
              Dict(:study => 0.521035754294, Symbol("study:x") => 0.119353176903, :sp => 0.775927908938),
              [2.339741214531, -0.707041744015, 2.050332393145, 0.519667025127])
        check(form, :REML, -33.561075652335,
              [0.377903354921, 0.598874860590, -1.435522469307, 0.273696211392],
              Dict(:study => 0.528731174399, Symbol("study:x") => 0.136160894262, :sp => 0.820669623132),
              [2.357252413450, -0.702628839044, 2.054275904950, 0.515273589127])
    end
end

end
