using DRModels, Test

@testset "PairAssociation has no emmeans methods (#2120)" begin
    # Allow either generic to exist for other fit types.
    for name in (:emm_basis, :recover_data)
        @test !isdefined(DRModels, name) ||
              isempty(methods(getfield(DRModels, name), Tuple{PairAssociation, Vararg{Any}}))
    end
end
