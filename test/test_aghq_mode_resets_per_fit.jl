# The AGHQ mode-reset count belongs to the fit being recorded, not to the process.
# `_record_cond_fit_aghq!` evaluates the objective once and asks whether any group mode was reset
# to 0. Another fit's resets, or another fit's own record step, must not change that answer.
using DRModels
using Test

_mr_record(nll, bcache = zeros(1, 3)) =
    (sc = Dict{Symbol,Vector{Float64}}();
     DRModels._record_cond_fit_aghq!(sc, nll, nothing, bcache, [1, 2, 3], ones(3, 1)); sc)

@testset "mode-reset count is per fit" begin
    @testset "a reset in the fit's own cache survives a nested record step (same task)" begin
        mine = zeros(1, 3)
        sc = _mr_record(θ -> (DRModels._aghq_update_cache!(mine, 1, [NaN]);
                              _mr_record(θ2 -> 1.0);       # another fit's record step zeroes its count
                              1.0), mine)
        @test haskey(sc, :cond_fit_failed) && !haskey(sc, :cond_fit_eta_re)
    end
    @testset "two concurrent tasks do not see each other's resets" begin
        # A is valid; B resets a mode in its own cache while A's objective is running.
        a_in = Base.Event(); b_done = Base.Event()
        other = zeros(1, 3)
        A = Threads.@spawn _mr_record(θ -> (notify(a_in); wait(b_done); 1.0))
        B = Threads.@spawn (wait(a_in);
                            r = _mr_record(θ -> (DRModels._aghq_update_cache!(other, 1, [NaN]); 1.0), other);
                            notify(b_done); r)
        scA = fetch(A); scB = fetch(B)
        @test haskey(scA, :cond_fit_eta_re) && !haskey(scA, :cond_fit_failed)   # no false failure
        @test haskey(scB, :cond_fit_failed) && !haskey(scB, :cond_fit_eta_re)   # B's own reset is B's
        # C resets its own mode; D's record step (which used to zero the shared count) runs meanwhile.
        c_in = Base.Event(); d_done = Base.Event()
        mine = zeros(1, 3)
        C = Threads.@spawn _mr_record(θ -> (DRModels._aghq_update_cache!(mine, 1, [NaN]);
                                            notify(c_in); wait(d_done); 1.0), mine)
        D = Threads.@spawn (wait(c_in); r = _mr_record(θ -> 1.0); notify(d_done); r)
        scC = fetch(C); fetch(D)
        @test haskey(scC, :cond_fit_failed) && !haskey(scC, :cond_fit_eta_re)   # real reset not missed
    end
    @testset "outside a record step the process-wide count still works" begin
        c = DRModels._AGHQ_MODE_RESETS
        before = c[]
        DRModels._aghq_update_cache!(zeros(1, 1), 1, [NaN])
        @test c[] == before + 1
        DRModels._aghq_update_cache!(zeros(1, 1), 1, [NaN]; count_resets = false)
        @test c[] == before + 1
    end
end
