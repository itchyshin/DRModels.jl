module StructuredEffectsTableTests

using DRModels, Test, Tables
using LinearAlgebra: I

# Totoro, drmTMB main 58d51ecda9ef5fab266a06c7428e5373f7ddaa1b, pkgload::load_all.
# structured_effects(drmTMB(bf(y ~ x + phylo(1 | species, tree = tree),
#   sigma ~ phylo(1 | species, tree = tree)), data = d, family = gaussian()))
# Also replace the mean marker with relmat(1 | id, K = M), animal(1 | id, A = M)
# animal(1 | id, Ainv = M) or spatial(1 | site, coords = xy), with sigma ~ 1.
# Counts have zero tolerance. The digest prints 12 significant digits.
const columns = (:marker, :provider, :grouping_variable, :matrix_attachment, :matrix_id,
    :matrix_slot, :matrix_source, :matrix_role, :matrix_digest, :input_scale,
    :level_alignment, :missing_level_policy, :bridge_marshalling, :provenance_contract,
    :structure, :group1, :group2, :label, :block, :block_label, :covariance_layout,
    :endpoint_set, :coefficient_set, :endpoint_member_set, :endpoint_member_count,
    :q, :n_re, :member_count, :provider_level_count, :observed_level_count,
    :random_effect_block, :correlation_level, :dpars, :coef_names, :endpoint_members,
    :member_levels, :provider_levels, :observed_levels, :endpoint_blocks,
    :endpoint_covariance_labels, :args)

function check_digest(digest, shape, nnzero, total, diagonal, ld)
    parts = split(digest, ';')
    @test parts[1:2] == ["precision:$shape", "nnzero=$nnzero"]
    values = [parse(Float64, last(split(part, '='))) for part in parts[3:5]]
    @test values ≈ [total, diagonal, ld] atol = 1e-9 rtol = 0
end

@testset "structured_effects block table (Refs #2138)" begin
    i = repeat(1:8, inner = 8)
    x = repeat([-2, 1, 0, -1, 2, 1, 0, 2], 8)
    y = 0.4 .* x .+ sin.(i) .+ exp.(0.3 .* cos.(i)) .* sin.(1:64)
    data = (; y, x, id = string.(i), species = "sp" .* string.(i), site = string.(i))
    tree = "(((sp1:1,sp2:1):1,(sp3:1,sp4:1):1):1,((sp5:1,sp6:1):1,(sp7:1,sp8:1):1):1);"
    M = Matrix{Float64}(I, 8, 8)
    xy = hcat(1:8, sin.(1:8))
    fixed = drm(bf(@formula(y ~ x)), Gaussian(); data)
    empty_table = structured_effects(fixed; format = :table)
    @test isempty(empty_table)
    @test Tables.schema(empty_table).names == columns
    ordinary = drm(bf(@formula(y ~ x + (1 | id))), Gaussian(); data)
    @test isempty(structured_effects(ordinary; format = :table))
    @test_throws ArgumentError structured_effects(fixed; format = :unknown)

    f = bf(@formula(y ~ x + phylo(1 | species)), @formula(sigma ~ phylo(1 | species)))
    fit = drm(f, Gaussian(); data, tree)
    row = only(structured_effects(fit; format = :table))
    @test keys(row) == columns
    @test structured_effects(fit) == [(dpar = p, kind = :phylo, grouping = :species)
                                      for p in (:mu, :sigma)]
    @test row.marker == row.provider == row.block == row.block_label == "phylo"
    @test row.grouping_variable == "species"
    @test row.label == "phylo(1 | species)"
    @test row.dpars == ["mu", "sigma"]
    @test row.coef_names == ["(Intercept)", "(Intercept)"]
    @test row.endpoint_members == ["mu:(Intercept)", "sigma:(Intercept)"]
    @test row.endpoint_blocks == ["phylo", "phylo"]
    @test all(ismissing, row.endpoint_covariance_labels)
    @test row.endpoint_set == "mu+sigma"
    @test row.covariance_layout == "scalar"
    @test row.coefficient_set == "(Intercept)+(Intercept)"
    @test row.endpoint_member_set == "mu:(Intercept)+sigma:(Intercept)"
    @test row.endpoint_member_count == row.q == 2
    @test row.n_re == 14
    @test row.member_count == row.provider_level_count == row.observed_level_count == 8
    @test row.member_levels == row.provider_levels == row.observed_levels == unique(data.species)
    @test row.level_alignment == "observed_levels_equal_provider_levels"
    @test row.random_effect_block == "phylo_mu"
    @test row.correlation_level == "phylogenetic"
    @test row.matrix_slot == row.structure == "tree"
    @test row.matrix_role == "tree_precision"
    check_digest(row.matrix_digest, "14x14", 38, 6, 78, 15.3805720414)
    @test ismissing(row.args.tree)
    @test all(ismissing, (row.matrix_attachment, row.matrix_id, row.matrix_source))

    # Exercise formula metadata in isolation, without fitting a q=4 model.
    split = bf(mu1 = @formula(y ~ x + phylo(1 | loc | species)),
               mu2 = @formula(y2 ~ x + phylo(1 | loc | species)),
               sigma1 = @formula(sigma1 ~ 1 + phylo(1 | scl | species)),
               sigma2 = @formula(sigma2 ~ 1 + phylo(1 | scl | species)),
               rho12 = @formula(rho12 ~ 1))
    split_row = only(structured_effects(DRModels._withformula(fixed, split); format = :table))
    @test split_row.covariance_layout == "block_diagonal"
    @test split_row.endpoint_blocks == ["loc", "loc", "scl", "scl"]
    @test split_row.endpoint_covariance_labels == split_row.endpoint_blocks
    @test ismissing(split_row.n_re)

    # drmTMB reference: d[64:9, ], same tree, with sigma ~ 1.
    subset = map(v -> v[64:-1:9], data)
    meanfit = drm(bf(@formula(y ~ x + phylo(1 | species))), Gaussian();
                  data = subset, tree = augmented_phy(tree))
    m = only(structured_effects(meanfit; format = :table))
    @test m.n_re == 14
    @test m.provider_level_count == 8
    @test m.member_count == m.observed_level_count == 7
    @test m.member_levels == m.observed_levels == unique(subset.species)
    @test m.provider_levels == unique(data.species)
    @test m.level_alignment == "observed_levels_subset_of_provider_levels"

    for (formula, kwargs, marker, slot, role) in (
        (bf(@formula(y ~ x + relmat(1 | id))), (; K = M), "relmat", :K, "covariance"),
        (bf(@formula(y ~ x + animal(1 | id))), (; A = M, ids = string.(1:8)), "animal", :A, "covariance"),
        (bf(@formula(y ~ x + animal(1 | id))), (; Ainv = M), "animal", :Ainv, "precision"),
        (bf(@formula(y ~ x + spatial(1 | site))), (; coords = xy, ids = string.(1:8)), "spatial", :coords, "coordinate_covariance"))
        model = drm(formula, Gaussian(); data, kwargs...)
        r = only(structured_effects(model; format = :table))
        @test r.marker == r.provider == marker
        @test r.matrix_slot == r.structure == string(slot)
        @test r.matrix_role == role
        @test ismissing(r.args[slot])
        @test all(ismissing, (r.matrix_source, r.matrix_attachment, r.matrix_id))
        @test r.q == r.endpoint_member_count == 1
        @test r.n_re == r.member_count == r.provider_level_count == r.observed_level_count == 8
        @test r.observed_levels == string.(1:8)
        if slot === :coords
            check_digest(r.matrix_digest, "8x8", 64, 2.18397633659, 20.7356541946, 4.5771210689)
        else
            check_digest(r.matrix_digest, "8x8", 8, 8, 8, 0.0)
        end
    end

    slope = drm(bf(@formula(y ~ x + relmat(1 + x | id))), Gaussian(); data, K = M)
    s = only(structured_effects(slope; format = :table))
    @test s.dpars == ["mu"]
    @test s.endpoint_members == ["mu:(Intercept)", "mu:x"]
    @test s.q == 2
    @test s.label == "relmat(1 + x | id)"

    # temporal(1 | id, time = tt, structure = "ou"), with fractional occasions.
    panel = merge(data, (tt = repeat(0.5:0.5:4, 8),))
    ou = drm(bf(@formula(y ~ x + temporal(1 | id, tt, ou))), Gaussian(); data = panel)
    t = only(structured_effects(ou; format = :table))
    @test t.structure == "ou"
    @test t.n_re == t.member_count == t.provider_level_count == 64
    @test t.observed_level_count == t.endpoint_member_count == 0
    @test t.member_levels[1:3] == ["1:0.5", "1:1", "1:1.5"]
end

end
