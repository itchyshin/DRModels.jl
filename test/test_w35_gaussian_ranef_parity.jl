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
    ped = bf(@formula(y ~ 1 + animal(1 | id)), @formula(sigma ~ 1))
    @test DRModels._resolve_relatedness_labels(ped, data4, K2, [-0.0, 1.0]) == K2[[2, 1], [2, 1]]

    # `Ainv` is sized by the merged levels.
    A, levels = DRModels._ainv_as_labelled_A(ped, data4, nothing, [2.0 0.0; 0.0 4.0], nothing)
    @test levels == [1.0, 0.0]
    @test A ≈ [0.5 0.0; 0.0 0.25]

    # Dropping the first of two zero rows keeps the level sequence.
    @test DRModels._check_drop_keeps_levels(mk(), (; y = zeros(3), id = [0.0, -0.0, 1.0]),
                                            [false, true, true]) === nothing

    # Both signs of zero are one group, too few for `sd(g) ~ …`.
    sdf = bf(@formula(y ~ 1 + (1 | g)), @formula(sigma ~ 1), @formula(sd(g) ~ 1))
    @test_throws ArgumentError DRModels._require_sd_group_levels(sdf, (; g = [-0.0, 0.0, -0.0]))
end

# `_temporal_layout` indexes series with `_group_index`, so its level list must merge the
# signed zeros too, or every later series is named after its neighbour (#2016).
@testset "Signed zero: temporal series levels follow the grouping index" begin
    layout(ids, occ, structure; paired = false) = DRModels._temporal_layout(
        (group = :id, time = :occ, structure = structure), (; id = ids, occ = occ);
        has_ordinary = false, paired = paired)
    message(f) = try
        f(); ""
    catch err
        err isa ArgumentError ? err.msg : rethrow()
    end

    # One series written with both signs of zero, at disjoint times.
    ids = [-0.0, -0.0, -0.0, 0.0, 1, 1, 1, 1, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4]
    occ = [1, 2, 3, 4, 1, 2, 3, 4, 1, 2, 3, 1, 2, 3, 4, 1, 2, 3, 4]
    lay = layout(ids, occ, :ar1)
    @test lay.nseries == 5
    @test isequal(lay.levels, [0.0, 1.0, 2.0, 3.0, 4.0])

    # The homtoep refusal names the only incomplete series, 2.0.
    @test occursin("incomplete series: 2.0. ", message(() -> layout(ids, occ, :homtoep)))

    # So does the paired phylo() + OU refusal.
    short = message(() -> layout([-0.0, 0.0, 1, 1, 2, 3, 3], [1, 2, 1, 2, 1, 1, 2], :ou;
                                 paired = true))
    @test occursin("insufficient time variation for 2.0.", short)

    # The sign of a zero id must not change the fit.
    f = bf(@formula(y ~ 1 + temporal(1 | id, occ, ar1)), @formula(sigma ~ 1))
    y = [sin(1.7i) + 0.3 * cos(0.4i) for i in eachindex(ids)]
    plain = [iszero(v) ? 0.0 : v for v in ids]
    fit_mixed = drm(f, Gaussian(); data = (; y, id = ids, occ))
    fit_plain = drm(f, Gaussian(); data = (; y, id = plain, occ))
    @test loglik(fit_mixed) ≈ loglik(fit_plain) atol = 1e-8
end

@testset "Signed zero: refusal for unfitted groups lists each fitted level once" begin
    data = (; y = [0.1, 0.4, -0.2, 0.3, 0.9, 0.5], g = [-0.0, -0.0, 0.0, 1.0, 1.0, 1.0])
    fit = drm(bf(@formula(y ~ 1 + (1 | g)), @formula(sigma ~ 1)), Gaussian(); data)
    msg = try
        predict(fit, (; g = [7.0])); ""
    catch err
        err isa ArgumentError ? err.msg : rethrow()
    end
    @test occursin("(fitted levels: 0.0, 1.0).", msg)
    @test predict(fit, (; g = [-0.0])) == predict(fit, (; g = [0.0]))
end
