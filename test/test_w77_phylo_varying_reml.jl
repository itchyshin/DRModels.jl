using DRModels, LinearAlgebra, Test

@testset "Phylogenetic mean with varying residual scale (#2121)" begin
    file = joinpath(@__DIR__, "fixtures", "w77_phylo_varying_reml", "reference.tsv")
    provenance, header, rows... = readlines(file)
    @test occursin("99bb72f653ab9517475752b94b8da2b4022c4bb3", provenance)
    columns = Tuple(Symbol.(split(header, '\t')[2:end]))
    reference = Dict(map(rows) do row
        name, fields... = split(row, '\t')
        name => NamedTuple{columns}(Tuple(field == "NA" ? NaN : parse(Float64, field)
                                          for field in fields))
    end)

    i = 1:96
    group = repeat(1:12; inner = 8)
    x = sin.(0.47 .* i)
    z = cos.(0.31 .* i)
    y = 0.2 .+ 0.35 .* x .+ 0.54 .* cos.(1.2 .* group) .+
        exp.(0.27 .* z) .* (0.21 .* cos.(1.87 .* i) .+ 0.20 .* sin.(0.72 .* i))
    data = (; y, x, z, g = string.("g", group))
    tree = "(((g1:.5,g2:.5):.5,(g3:.5,g4:.5):.5):1," *
           "((g5:.5,g6:.5):.5,(g7:.5,g8:.5):.5):1," *
           "((g9:.5,g10:.5):.5,(g11:.5,g12:.5):.5):1);"
    mean_formula = @formula(y ~ x + phylo(1 | g))
    scale_formula = @formula(sigma ~ z)

    @testset "Plain ML and constant-scale REML controls" begin
        ml = drm(bf(mean_formula, scale_formula), Gaussian(); data, tree)
        constant = drm(bf(mean_formula, @formula(sigma ~ 1)), Gaussian(); data, tree, method = :REML)
        for (fit, ref, method) in ((ml, reference["varying_ml"], :ML),
                                   (constant, reference["constant_reml"], :REML))
            @test estimation_method(fit) === method
            @test is_converged(fit)
            @test nobs(fit) == ref.nobs
            @test loglik(fit) ≈ ref.loglik atol = 1e-7
            @test coef(fit, :mu) ≈ [ref.mu_intercept, ref.mu_x] atol = 2e-5
            @test log(re_sd(fit)[:g]) ≈ ref.log_phylo_sd atol = 2e-5
        end
        @test coef(ml, :sigma) ≈ [reference["varying_ml"].log_sigma, reference["varying_ml"].sigma_z] atol = 2e-5
        @test only(coef(constant, :sigma)) ≈ reference["constant_reml"].log_sigma atol = 2e-5
    end

    # The test tree has height 2, with shared length 1 within each quartet and
    # 1.5 within each sister pair. Assemble correlations without the tree parser.
    quartet = (group .- 1) .÷ 4
    sister_pair = (group .- 1) .÷ 2
    relatedness = 0.5 .* (quartet .== quartet') +
                  0.25 .* (sister_pair .== sister_pair') + 0.25 .* (group .== group')
    X = hcat(ones(length(i)), x)
    contrasts = nullspace(X')
    projected_y = contrasts' * y
    function contrast_nll(log_sigma, sigma_z, log_phylo_sd)
        covariance = exp(2 * log_phylo_sd) .* relatedness +
                     Diagonal(exp.(2 .* (log_sigma .+ sigma_z .* z)))
        factor = cholesky(Symmetric(contrasts' * covariance * contrasts))
        return (logdet(factor) + sum(abs2, factor.L \ projected_y) +
                length(projected_y) * log(2π) + logdet(cholesky(Symmetric(X' * X)))) / 2
    end

    @testset "Explicit constant phylogenetic SD with varying residual scale" begin
        ref = reference["varying_reml"]
        displaced_z = ref.sigma_z + 0.2
        @test contrast_nll(ref.log_sigma, ref.sigma_z, ref.log_phylo_sd) ≈ -ref.loglik atol = 1e-7
        @test contrast_nll(ref.log_sigma, displaced_z, ref.log_phylo_sd) ≈ ref.displaced_nll atol = 1e-7
        @test ref.displaced_nll + ref.loglik > 1

        model = bf(mean_formula, scale_formula, @formula(sd(g, phylogenetic) ~ 1))
        # Visit tips in a different order in the sparse fit. Their correlation
        # must follow labels, rather than the order in which rows are read.
        perm = sortperm(mod.(17 .* i, length(i)))
        for (algorithm, indices) in ((:lbfgs, i), (:sparse_lbfgs, perm))
            @testset "$algorithm" begin
                table = map(column -> column[indices], data)
                fit = drm(model, Gaussian(); data = table, tree, method = :REML, algorithm)
                @test estimation_method(fit) === :REML
                @test is_converged(fit)
                @test nobs(fit) == ref.nobs
                @test loglik(fit) ≈ ref.loglik atol = 1e-7
                @test coef(fit, :mu) ≈ [ref.mu_intercept, ref.mu_x] atol = 2e-5
                @test coef(fit, :sigma) ≈ [ref.log_sigma, ref.sigma_z] atol = 2e-5
                @test only(coef(fit, :sd_phylo)) ≈ ref.log_phylo_sd atol = 2e-5
                @test sigma(fit) ≈ exp.(ref.log_sigma .+ ref.sigma_z .* table.z) atol = 2e-5
                at = Dict("fixef:sigma:(Intercept)" => ref.log_sigma,
                          "fixef:sigma:z" => displaced_z,
                          "fixef:sd_phylo:(Intercept)" => ref.log_phylo_sd)
                @test objective_at(fit, at) ≈ ref.displaced_nll atol = 1e-7
            end
        end
    end
end
