using Test
using DRModels

@testset "Random-effect grouping follows drmTMB for signed zero" begin
    # factor(c(-0, 1, 0, 1, -0)) has two levels in R.
    for T in (Float32, Float64)
        labels = T[-0.0, 1, 0.0, 1, -0.0]
        idx, groups = DRModels._group_index(labels)
        @test groups == 2
        @test idx == [1, 2, 1, 2, 1]
        @test signbit(labels[1])
    end
    @test DRModels._group_index(["-0", "0", "-0"]) == ([1, 2, 1], 2)
end

# Every level list built beside `_group_index` must merge the signed zeros too, or a
# relatedness matrix is silently paired with the wrong groups (#2016).
@testset "Signed zero: relatedness levels follow the grouping index" begin
    mk() = bf(@formula(y ~ 1 + relmat(1 | id)), @formula(sigma ~ 1))
    K2 = [2.0 0.3; 0.3 0.5]
    id4 = [1.0, -0.0, 1.0, 0.0]

    # The reviewer's four rows, first response missing.
    Kr = DRModels._relatedness_for_observed_rows(mk(), (; y = zeros(4), id = id4),
        (; y = zeros(3), id = id4[2:4]), K2, nothing, nothing, nothing)[1]
    @test Kr == K2[[2, 1], [2, 1]]

    # Gaussian observed-rows fit: the sign of a zero label must not change the likelihood.
    K = [2.0 0.9 0.0; 0.9 1.0 0.1; 0.0 0.1 0.5]
    id = [1.0; fill(0.0, 6); fill(2.0, 6); fill(1.0, 5)]
    mixed = copy(id)
    mixed[[3, 5, 7]] .= -0.0
    y = Vector{Union{Missing,Float64}}([missing; -1.0 .+ 0.1 .* (1:6);
                                        0.4 .- 0.1 .* (1:6); 2.0 .+ 0.1 .* (1:5)])
    fit_mixed = drm(mk(), Gaussian(); data = (; y, id = mixed), K = K)
    fit_plain = drm(mk(), Gaussian(); data = (; y, id), K = K)
    @test loglik(fit_mixed) ≈ loglik(fit_plain) atol = 1e-8

    # Labels given with `ids = …` match either sign of zero.
    data4 = (; y = zeros(4), id = id4)
    @test DRModels._resolve_relatedness_labels(mk(), data4, K2, [-0.0, 1.0]) == K2[[2, 1], [2, 1]]

    # `Ainv` is sized by the merged levels.
    animal = bf(@formula(y ~ 1 + animal(1 | id)), @formula(sigma ~ 1))
    A, levels = DRModels._ainv_as_labelled_A(animal, data4, nothing, [2.0 0.0; 0.0 4.0], nothing)
    @test levels == [1.0, 0.0]
    @test A ≈ [0.5 0.0; 0.0 0.25]

    # Dropping the first of two zero rows keeps the level sequence.
    @test DRModels._check_drop_keeps_levels(mk(), (; y = zeros(3), id = [0.0, -0.0, 1.0]),
                                            [false, true, true]) === nothing

    # Both signs of zero are one group, too few for `sd(g) ~ …`.
    sdf = bf(@formula(y ~ 1 + (1 | g)), @formula(sigma ~ 1), @formula(sd(g) ~ 1))
    @test_throws ArgumentError DRModels._require_sd_group_levels(sdf, (; g = [-0.0, 0.0, -0.0]))
end
