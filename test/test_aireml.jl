# AI-REML for Gaussian models with one structured effect (issue 2065).
# The judge is a dense restricted likelihood built from V directly; it shares no code with src/aireml.jl.
# AIREML_GATE=G1 (etc.) runs one gate and prints its success line; without it, everything runs.
using DRModels, Test, Random, LinearAlgebra, SparseArrays, ForwardDiff

const _AIREML_GATE = get(ENV, "AIREML_GATE", "")
_aireml_run(g) = _AIREML_GATE == "" || _AIREML_GATE == g

# phi = (log-Cholesky of Lambda, log residual SDs, eta for q = 2)
function _aireml_dense_LD(phi, q)
    if q == 1
        return fill(exp(phi[1]), 1, 1), fill(exp(2phi[2]), 1, 1)
    end
    L = [exp(phi[1]) zero(phi[1]); phi[2] exp(phi[3])]
    s1, s2 = exp(phi[4]), exp(phi[5])
    r = DRModels.RHO_GUARD * tanh(phi[6])
    return L, [s1^2 r*s1*s2; r*s1*s2 s2^2]
end

# Stacked with the q responses of a row adjacent.
function _aireml_dense_V(phi, d)
    L, D = _aireml_dense_LD(phi, d.q)
    Zq = kron(d.Z, Matrix(1.0I, d.q, d.q))
    return Zq * kron(d.K, L * L') * Zq' + kron(Matrix(1.0I, d.n, d.n), D)
end

function _aireml_dense_nll(phi, d)
    V = _aireml_dense_V(phi, d)
    X = kron(d.X, Matrix(1.0I, d.q, d.q)); y = vec(permutedims(d.Y))
    ch = cholesky(Symmetric(V)); A = X' * (ch \ X)
    r = y - X * (A \ (X' * (ch \ y)))
    return 0.5 * ((length(y) - size(X, 2)) * log(2pi) + logdet(ch) +
                  logdet(cholesky(Symmetric(A))) + dot(r, ch \ r))
end

# 1/2 y'P V_k P V_l P y. use_P = false puts V^-1 in the middle: the wrong matrix, kept as a control.
function _aireml_dense_ai(phi, d; use_P = true)
    V = _aireml_dense_V(phi, d); m = length(phi)
    X = kron(d.X, Matrix(1.0I, d.q, d.q)); y = vec(permutedims(d.Y))
    Vi = inv(V); P = Vi - Vi * X * ((X' * Vi * X) \ (X' * Vi))
    J = reshape(ForwardDiff.jacobian(p -> vec(_aireml_dense_V(p, d)), phi), length(y), length(y), m)
    H = reduce(hcat, [J[:, :, k] * (P * y) for k in 1:m])
    return 0.5 * H' * (use_P ? P : Vi) * H
end

function _aireml_toy(q; G = 7, m = 3, seed = 1)
    rng = MersenneTwister(seed)
    A = randn(rng, G, G + 3); K = A * A' / (G + 3) + 0.3I
    n = G * m; group = repeat(1:G, m)
    group[end] = 1                                      # unbalanced on purpose
    return _aireml_data(rng, q, Matrix(Symmetric(K)), sparse(inv(Symmetric(K))), group)
end

# A tree: internal nodes and one tip carry no data, and three tips have a single row.
function _aireml_tree_toy(q; seed = 2)
    phy = random_balanced_tree(8)
    Q, leaf, _ = DRModels.augmented_tree_precision(phy)
    group = leaf[[1, 1, 1, 2, 2, 3, 3, 3, 4, 5, 6, 7, 7, 7, 7, 2, 3, 1]]
    return _aireml_data(MersenneTwister(seed), q, Matrix(Symmetric(inv(Matrix(Q)))), Q, group)
end

function _aireml_data(rng, q, K, Q, group)
    n = length(group); G = size(K, 1)
    Z = zeros(n, G); for i in 1:n; Z[i, group[i]] = 1; end
    X = hcat(ones(n), randn(rng, n))
    Y = X * randn(rng, 2, q) + Z * cholesky(Symmetric(K)).L * randn(rng, G, q) + 0.7randn(rng, n, q)
    return (; q, n, G, K, Q, group, Z, X, Y)
end

_aireml_points(q) = q == 1 ? [[0.1, -0.4], [-1.5, 0.3], [0.8, -1.2]] :
    [[0.1, 0.3, -0.2, -0.4, -0.1, 0.4], [-1.0, -0.5, 0.2, 0.3, -0.8, -0.9],
     [0.4, 0.0, -1.3, -0.6, 0.2, 0.0]]
# group variance near 0, residual variance small, group correlation near 1, rho12 near 1
_aireml_edge_points(q) = q == 1 ? [[-5.0, 0.0], [0.2, -3.5]] :
    [[-5.0, 0.01, -5.0, 0.0, 0.1, 0.2], [0.1, 0.8, -5.0, -0.2, 0.0, 0.3],
     [0.0, 0.2, -0.1, -0.2, 0.1, 2.5]]
_aireml_cases(q) = [(d, phi) for d in (_aireml_toy(q), _aireml_tree_toy(q))
                    for phi in vcat(_aireml_points(q), _aireml_edge_points(q))]

_aireml_relerr(a, b) = norm(a - b) / max(norm(b), 1e-300)
# Largest error over components, each against its own size with a floor at 1e-3 of the largest,
# so a wrong small component cannot hide behind a large one.
_aireml_comperr(a, b) = maximum(abs.(a .- b) ./ max.(abs.(b), 1e-3 * maximum(abs, b)))
_aireml_state_at(d, phi) = (p = DRModels._aireml_problem(d.Q, d.group, d.Y, d.X);
                            (p, DRModels._aireml_state(p, phi)))

if _aireml_run("G1")
    @testset "REML objective and score match dense AD" begin
        for q in 1:2, (d, phi) in _aireml_cases(q)
            prob, st = _aireml_state_at(d, phi)
            @test st.nll ≈ _aireml_dense_nll(phi, d) rtol = 1e-10
            g = DRModels._aireml_score(prob, st)
            ref = ForwardDiff.gradient(p -> _aireml_dense_nll(p, d), phi)
            @test _aireml_comperr(g, ref) < 1e-6
            # control: one flipped sign must be caught
            k = argmax(abs.(g)); bad = copy(g); bad[k] = -bad[k]
            @test !(_aireml_comperr(bad, ref) < 1e-6)
        end
    end
    println("AIREML G1 PASSED")
end

if _aireml_run("G2")
    @testset "AI matrix matches the dense formula" begin
        for q in 1:2, (d, phi) in _aireml_cases(q)
            prob, st = _aireml_state_at(d, phi)
            AI = DRModels._aireml_information(prob, st)
            ref = _aireml_dense_ai(phi, d)
            @test _aireml_relerr(AI, ref) < 1e-8
            # controls: V^-1 in place of P (at interior points only: near an edge the two matrices
            # can agree to 1e-10, so there is nothing to reject), and one diagonal entry with the wrong sign
            phi in _aireml_points(q) &&
                @test !(_aireml_relerr(AI, _aireml_dense_ai(phi, d; use_P = false)) < 1e-8)
            k = argmax(abs.(diag(ref))); bad = Matrix(AI); bad[k, k] = -bad[k, k]
            @test !(_aireml_relerr(bad, ref) < 1e-8)
        end
    end
    println("AIREML G2 PASSED")
end

# ---- Relatedness models (relmat, animal, spatial), one response: one decomposition of K ----

# The present and the new engine on the same call; `finished` names the engine whose answer was kept.
_relmat_fit(d, algorithm) = DRModels._fit_structured_gaussian(Gaussian(), d.y, d.X, ones(length(d.y), 1), d.g, size(d.K, 1), d.K,
    ["x$j" for j in 1:size(d.X, 2)], ["(Intercept)"], :id, 1e-8; reml = true, algorithm)
_relmat_now(d) = _relmat_fit(d, :lbfgs)                      # the L-BFGS search
function _relmat_new(d; request = :fast)
    e = DRModels._REMLEngine(request)
    f = DRModels._with_reml_engine(() -> _relmat_fit(d, :auto), e)
    return f, e.finished
end

function _relmat_data(rng, G, m; sg = 0.8, se = 1.0, p = 2, group = repeat(1:G, inner = m), ridge = 0.0)
    A = randn(rng, G, 2G); C = A * A' / 2G + ridge * I; s = sqrt.(diag(C)); K = Matrix(Symmetric(C ./ (s * s')))
    n = length(group); X = hcat(ones(n), randn(rng, n, p - 1))
    y = X * fill(0.5, p) + sg * (cholesky(Symmetric(K)).L * randn(rng, G))[group] + se * randn(rng, n)
    return (; y, X, g = group, K)
end

# Dense judge: REML log-likelihood at (log residual SD, log group SD), from V itself.
function _relmat_dense(d, v)
    V = Symmetric(exp(2v[2]) .* d.K[d.g, d.g] + exp(2v[1]) * I)
    ch = cholesky(V; check = false); issuccess(ch) || return oftype(v[1], -Inf)
    A = cholesky(Symmetric(d.X' * (ch \ d.X)); check = false); issuccess(A) || return oftype(v[1], -Inf)
    r = d.y - d.X * (A \ (d.X' * (ch \ d.y)))
    return -0.5 * ((length(d.y) - size(d.X, 2)) * log(2pi) + logdet(ch) + logdet(A) + dot(r, ch \ r))
end

# Best of 20 dense searches from a wide grid of starts.
function _relmat_dense_best(d)
    Opt = DRModels.Optim; l = log(DRModels.std(d.y - d.X * (d.X \ d.y))); best = -Inf
    f(v) = (x = -_relmat_dense(d, v); isfinite(x) ? x : oftype(x, 1e18))
    for a in (-4.0, -2.0, -1.0, 0.0), b in (-4.0, -2.0, -1.0, 0.0, 1.0)
        r = Opt.optimize(f, l .+ [a, b], Opt.LBFGS(), Opt.Options(iterations = 200); autodiff = :forward)
        best = max(best, -f(Opt.minimizer(r)))
    end
    return best
end
_relmat_loglik_at(d, f) = _relmat_dense(d, f.theta[end-1:end])

if _aireml_run("G3R")
    @testset "relatedness models: same answer as the present engine" begin
        rng = MersenneTwister(31)
        G = 12; id = repeat(1:G, inner = 4); base = _relmat_data(rng, G, 4)
        tab = (; y = base.y, x = base.X[:, 2], id); xy = randn(rng, G, 2)
        calls = (relmat = alg -> drm(bf(@formula(y ~ x + relmat(1 | id)), @formula(sigma ~ 1)), Gaussian(); data = tab, K = base.K, method = :REML, algorithm = alg),
                 animal = alg -> drm(bf(@formula(y ~ x + animal(1 | id)), @formula(sigma ~ 1)), Gaussian(); data = tab, A = base.K, method = :REML, algorithm = alg),
                 spatial = alg -> drm(bf(@formula(y ~ x + spatial(1 | id)), @formula(sigma ~ 1)), Gaussian(); data = tab, coords = xy, method = :REML, algorithm = alg))
        for call in calls
            old = call(:lbfgs); e = DRModels._REMLEngine(:fast); new = DRModels._with_reml_engine(() -> call(:auto), e)
            @test e.finished === :decomposed                    # no silent fallback
            @test new.converged && old.converged
            @test new.reml_loglik ≈ old.reml_loglik atol = 1e-8
            @test new.ml_loglik ≈ old.ml_loglik atol = 1e-6
            @test new.loglik ≈ old.loglik atol = 1e-6
            @test maximum(abs, new.theta - old.theta) < 1e-5
            @test sqrt.(diag(new.vcov)) ≈ sqrt.(diag(old.vcov)) rtol = 1e-3
            @test fitted(new) ≈ fitted(old) rtol = 1e-5
            @test new.estim_method === :REML
            @test new.coefnames == old.coefnames && new.blocks == old.blocks
            t = new.theta .+ 0.1                                # the stored objective, away from the optimum
            @test new.nll(t) ≈ old.nll(t) rtol = 1e-9
            @test ForwardDiff.gradient(new.nll, t) ≈ ForwardDiff.gradient(old.nll, t) rtol = 1e-7
        end
        @test !haskey(task_local_storage(), DRModels._REML_ENGINE_KEY)   # the test record does not leak
        # interior cases against 20 dense searches
        for seed in 1:20, (G, m, p) in ((8, 3, 2), (15, 4, 4))
            d = _relmat_data(MersenneTwister(seed), G, m; p)
            f, fin = _relmat_new(d); best = _relmat_dense_best(d)
            @test fin === :decomposed
            @test _relmat_loglik_at(d, f) > best - 1e-6
            @test f.reml_loglik ≈ _relmat_loglik_at(d, f) atol = 1e-7
        end
    end
    println("AIREML G3R PASSED")
end

# Mrode (2005) chapter 3, as in HSquared.jl#412: 8 animals, 5 records, best residual variance is 0.
function _mrode3()
    A = zeros(8, 8); s = [0, 0, 0, 1, 3, 1, 4, 3]; m = [0, 0, 0, 0, 2, 2, 5, 6]
    for i in 1:8
        for j in 1:i-1
            A[i, j] = A[j, i] = 0.5 * ((s[i] > 0 ? A[j, s[i]] : 0.0) + (m[i] > 0 ? A[j, m[i]] : 0.0))
        end
        A[i, i] = 1 + (s[i] > 0 && m[i] > 0 ? 0.5 * A[s[i], m[i]] : 0.0)
    end
    return (; y = [4.5, 2.9, 3.9, 3.5, 5.0], X = hcat(ones(5), [1.0, 0, 0, 1, 1]), g = collect(4:8), K = A)
end

# Hard cases, by name. Each makes a data set from a seed.
const _RELMAT_HARD = [
    "group SD 0"          => s -> _relmat_data(MersenneTwister(s), 12, 4; sg = 0.0),
    "one row per level"   => s -> _relmat_data(MersenneTwister(s), 30, 1),
    "one row, small resid" => s -> _relmat_data(MersenneTwister(s), 30, 1; se = 0.01),
    "small resid"         => s -> _relmat_data(MersenneTwister(s), 12, 4; se = 1e-3),
    "4 levels"            => s -> _relmat_data(MersenneTwister(s), 4, 5),
    "8 levels"            => s -> _relmat_data(MersenneTwister(s), 8, 5),
    "unbalanced, unseen levels" => s -> _relmat_data(MersenneTwister(s), 15, 1; group = [1, 1, 1, 1, 1, 1, 1, 2, 3, 3, 4, 5, 5, 5, 7, 8, 9, 9, 11, 12, 12, 12]),
    "response x 1e-3"     => s -> (d = _relmat_data(MersenneTwister(s), 12, 4); (; d..., y = 1e-3 .* d.y)),
    "response x 1e-7"     => s -> (d = _relmat_data(MersenneTwister(s), 12, 4); (; d..., y = 1e-7 .* d.y)),
    "response x 1e3"      => s -> (d = _relmat_data(MersenneTwister(s), 12, 4); (; d..., y = 1e3 .* d.y)),
    "predictor x 1e4"     => s -> (d = _relmat_data(MersenneTwister(s), 12, 4); (; d..., X = d.X .* [1.0 1e4])),
    "near-singular K"     => s -> begin
        d = _relmat_data(MersenneTwister(s), 12, 4); K = copy(d.K)
        K[2, :] = K[1, :]; K[:, 2] = K[:, 1]; K[2, 2] = K[1, 1]; (; d..., K = K + 1e-8I)
    end,
]

if _aireml_run("G4R")
    @testset "relatedness models: hard cases" begin
        for (name, make) in _RELMAT_HARD
            nfall = 0; nworse = 0; nfalse = 0; ngain = 0
            for seed in 1:50
                d = make(seed); old = _relmat_now(d); f, fin = _relmat_new(d)
                best = max(_relmat_dense_best(d), _relmat_loglik_at(d, old)); at = _relmat_loglik_at(d, f)
                nfall += fin !== :decomposed
                nworse += at < _relmat_loglik_at(d, old) - 1e-6
                nfalse += f.converged && at < best - 1e-6
                ngain += at > _relmat_loglik_at(d, old) + 1e-4
            end
            println(rpad(name, 28), " fallback ", nfall, "  worse than now ", nworse, "  falsely converged ", nfalse, "  better than now by > 1e-4: ", ngain)
            @test nworse == 0
            @test nfalse == 0
            @test nfall <= 2                                  # the fallback must not do the work
        end
        # two peaks of nearly equal height, where a search from one start can settle on the lower
        for (k, seed) in ((2, 13), (2, 1151), (3, 1107), (3, 1120), (7, 1334), (7, 1376))
            d = _RELMAT_HARD[k][2](seed); f, fin = _relmat_new(d)
            @test fin === :decomposed && f.converged
            @test _relmat_loglik_at(d, f) > _relmat_dense_best(d) - 1e-6
        end
        d = _mrode3(); f, fin = _relmat_new(d); old = _relmat_now(d)
        println("Mrode: finished by ", fin, ", converged ", f.converged, " (now ", old.converged, "), REML ", f.reml_loglik, " (now ", old.reml_loglik, "), dense best ", _relmat_dense_best(d))
        @test f.reml_loglik > old.reml_loglik - 1e-6
        @test exp(2f.theta[end]) ≈ 0.676 atol = 2e-3            # Va reported in HSquared.jl#412
        # a forced failure reaches the present engine, and the record says so
        d = _relmat_data(MersenneTwister(1), 12, 4); f, fin = _relmat_new(d; request = :fast_fail)
        @test fin === :lbfgs
        @test f.converged
        @test f.reml_loglik ≈ _relmat_now(d).reml_loglik atol = 1e-8
        # estimates do not depend on the units of y
        for u in (1e-9, 1e-6, 1e50)
            a, _ = _relmat_new(d); b, fin = _relmat_new((; d..., y = u .* d.y))
            @test fin === :decomposed && b.converged
            @test b.theta ≈ [u .* a.theta[1:2]; a.theta[3:4] .+ log(u)] rtol = 1e-7
            @test sqrt.(diag(b.vcov)) ≈ [u .* sqrt.(diag(a.vcov)[1:2]); sqrt.(diag(a.vcov)[3:4])] rtol = 1e-6
        end
        # where the new engine cannot run, the present one answers: two rows, two coefficients
        f, fin = _relmat_new((; y = [0.3, -0.7], X = [1.0 0.3; 1.0 -1.2], g = [1, 2], K = Matrix(1.0I, 2, 2)))
        @test fin === :lbfgs
        # the record is cleared when the object is used again
        e = DRModels._REMLEngine(:fast); DRModels._with_reml_engine(() -> _relmat_fit(d, :auto), e); @test e.finished === :decomposed
        DRModels._with_reml_engine(() -> nothing, e); @test e.finished === :none
        # sigma ~ 0 + x has one column but is not an intercept: never the new engine
        x = 1 .+ rand(MersenneTwister(2), length(d.y)); e = DRModels._REMLEngine(:fast)
        DRModels._with_reml_engine(e) do
            DRModels._fit_structured_gaussian(Gaussian(), d.y, d.X, reshape(x, :, 1), d.g, 12, d.K, ["a", "b"], ["x"], :id, 1e-8; reml = true)
        end
        @test e.finished === :none
    end
    println("AIREML G4R PASSED")
end

# ---- The general AI-REML loop ----

# T/2 from the identity Hessian = 2 AI - E + T, everything on the right from the dense likelihood.
function _aireml_dense_halfT(phi, d)
    V = _aireml_dense_V(phi, d); m = length(phi); N = size(V, 1)
    X = kron(d.X, Matrix(1.0I, d.q, d.q)); Vi = inv(V); P = Vi - Vi * X * ((X' * Vi * X) \ (X' * Vi))
    J = reshape(ForwardDiff.jacobian(p -> vec(_aireml_dense_V(p, d)), phi), N, N, m)
    E = [0.5 * tr(P * J[:, :, k] * P * J[:, :, l]) for k in 1:m, l in 1:m]
    return 0.5 * (ForwardDiff.hessian(p -> _aireml_dense_nll(p, d), phi) - 2 * _aireml_dense_ai(phi, d) + E)
end

if _aireml_run("G2T")
    @testset "correction term T/2 matches the dense Hessian" begin
        for q in 1:2, (d, phi) in _aireml_cases(q)
            prob, st = _aireml_state_at(d, phi)
            H = DRModels._aireml_halfT(prob, st); ref = _aireml_dense_halfT(phi, d)
            @test maximum(abs, H - ref) < 1e-7 * max(1, maximum(abs, ref))
            bad = copy(H); k = argmax(abs.(H)); bad[k] = -bad[k]
            @test !(maximum(abs, bad - ref) < 1e-7 * max(1, maximum(abs, ref)))
        end
    end
    println("AIREML G2T PASSED")
end

# Best of 20 dense searches from random starts, on data scaled to unit residual SD.
function _aireml_dense_best(d; starts = 20)
    best = Inf; rng = MersenneTwister(99); m = d.q == 1 ? 2 : 6
    f(p) = try v = _aireml_dense_nll(p, d); isfinite(v) ? v : 1e10 catch; 1e10 end
    for _ in 1:starts
        r = DRModels.Optim.optimize(f, 1.2 .* randn(rng, m), DRModels.Optim.LBFGS(linesearch = DRModels.Optim.LineSearches.BackTracking()), DRModels.Optim.Options(iterations = 400); autodiff = :forward)
        best = min(best, DRModels.Optim.minimum(r))
    end
    return best
end

if _aireml_run("GL")
    @testset "one loop, four kinds of model" begin
        # one or two responses; a relatedness matrix or a tree with nodes that carry no data
        for q in 1:2, make in (_aireml_toy, _aireml_tree_toy), seed in 1:3
            d = make(q; seed); prob = DRModels._aireml_problem(d.Q, d.group, d.Y, d.X)
            r = DRModels._aireml_search(prob, q == 1 ? [-0.7, 0.0] : [-0.7, 0.0, -0.7, 0.0, 0.0, 0.0])
            @test r.ok
            @test r.state.nll < _aireml_dense_best(d) + 1e-6
            @test r.steps < 60
        end
        # a stationary start that is not a minimum is left, not reported
        d = _aireml_toy(1); prob = DRModels._aireml_problem(d.Q, d.group, d.Y, d.X)
        r = DRModels._aireml_search(prob, [-9.0, 0.3])
        @test r.ok && r.state.nll < _aireml_dense_best(d) + 1e-6
        # a parameter that starts at an edge is released when its score points inward
        d = _aireml_toy(2); prob = DRModels._aireml_problem(d.Q, d.group, d.Y, d.X); best = _aireml_dense_best(d)
        lo = [-14.0, -Inf, -14.0, -Inf, -Inf, -7.5]; hi = [Inf, Inf, Inf, Inf, Inf, 7.5]
        for eta in (-7.5, 7.5)
            r = DRModels._aireml_search(prob, [-0.7, 0.0, -0.7, 0.0, 0.0, eta]; lo, hi)
            @test r.ok && abs(r.state.phi[6]) < 7 && r.state.nll < best + 1e-6
        end
    end
    println("AIREML GL PASSED")
end

# ---- Two responses through drm() ----

function _q2_data(seed; G = 16, m = 4, L = [0.8 0; 0.3 0.6], D = [0.7 0.2; 0.0 0.6], kind = :phylo, scale = (1.0, 1.0), xscale = 1.0, sizes = nothing)
    rng = MersenneTwister(seed)
    phy = kind === :phylo ? random_balanced_tree(G) : nothing
    K = if kind === :phylo
        Q, leaf, _ = DRModels.augmented_tree_precision(phy); Matrix(Symmetric(inv(Matrix(Q))))[leaf, leaf]
    elseif kind === :spatial
        nothing
    else
        A = randn(rng, G, 2G); C = A * A' / 2G; s = sqrt.(diag(C)); Matrix(Symmetric(C ./ (s * s')))
    end
    coords = kind === :spatial ? randn(rng, G, 2) : nothing
    kind === :spatial && (K = DRModels._spatial_covariance_from_coords(:id, G, coords, nothing))
    g = sizes === nothing ? repeat(1:G, inner = m) : reduce(vcat, [fill(i, sizes[mod1(i, length(sizes))]) for i in 1:G])
    n = length(g); x = randn(rng, n)
    U = cholesky(Symmetric(K)).L * randn(rng, G, 2) * L'
    Y = [0.5 .+ 0.3x -0.2 .+ 0.4x] + U[g, :] + randn(rng, n, 2) * D
    id = kind === :phylo ? phy.leaf_names[g] : g
    return (; kind, phy, K, coords, g, tab = (; y1 = scale[1] .* Y[:, 1], y2 = scale[2] .* Y[:, 2], x = xscale .* x, id))
end

function _q2_fit(d; request = nothing, method = :REML)
    t(k) = k === :phylo ? (@formula(y1 ~ x + phylo(1 | id)), @formula(y2 ~ x + phylo(1 | id))) :
        k === :relmat ? (@formula(y1 ~ x + relmat(1 | id)), @formula(y2 ~ x + relmat(1 | id))) :
        k === :animal ? (@formula(y1 ~ x + animal(1 | id)), @formula(y2 ~ x + animal(1 | id))) :
        (@formula(y1 ~ x + spatial(1 | id)), @formula(y2 ~ x + spatial(1 | id)))
    f1, f2 = t(d.kind)
    form = bf(mu1 = f1, mu2 = f2, sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1), rho12 = @formula(rho12 ~ 1))
    kw = d.kind === :phylo ? (; tree = d.phy) : d.kind === :relmat ? (; K = d.K) : d.kind === :animal ? (; A = d.K) : (; coords = d.coords)
    e = DRModels._REMLEngine(something(request, :fast)); algorithm = request === nothing ? :lbfgs : :auto
    f = DRModels._with_reml_engine(() -> drm(form, Gaussian(); data = d.tab, method, algorithm, kw...), e)
    return f, e.finished
end

# Highest REML value known for the data: the loop from 12 further random starts, on the raw scale.
# Its likelihood is the one G1 checks against the dense formula.
function _q2_best(d, fits...)
    best = maximum(f.reml_loglik for f in fits if isfinite(f.reml_loglik))
    re = fits[1].ranef; X = [ones(length(d.g)) d.tab.x]; Y = [d.tab.y1 d.tab.y2]; r = Y - X * (X \ Y)
    s = [sqrt(sum(abs2, r[:, j]) / size(r, 1)) for j in 1:2]
    p = DRModels._aireml_problem(re.Q_cond, re.prob.leaf_node, Y ./ s', X); shift = -(size(X, 1) - 2) * sum(log, s)
    rng = MersenneTwister(7)
    for _ in 1:12
        q = DRModels._aireml_search(p, 1.2 .* randn(rng, 6); lo = [-14.0, -Inf, -14.0, -Inf, -Inf, -7.5], hi = [Inf, Inf, Inf, Inf, Inf, 7.5])
        q.state === nothing || (best = max(best, shift - q.state.nll))
    end
    return best
end

if _aireml_run("G3Q")
    @testset "two responses: same answer through drm()" begin
        nedge = 0
        for kind in (:phylo, :relmat, :animal, :spatial), seed in 1:4
            d = _q2_data(seed; kind); old, _ = _q2_fit(d); new, fin = _q2_fit(d; request = :fast)
            @test fin === :aireml && new.converged
            @test new.reml_loglik > _q2_best(d, old, new) - 1e-6
            # same peak, so everything reported must agree
            @test abs(new.reml_loglik - old.reml_loglik) < 1e-6
            @test new.loglik ≈ old.loglik atol = 1e-3
            @test new.theta[1:7] ≈ old.theta[1:7] atol = 2e-3
            @test new.ranef.Sigma_a ≈ old.ranef.Sigma_a atol = 2e-3
            @test new.ranef.effects[:id] ≈ old.ranef.effects[:id] atol = 2e-3
            # `convergence_status` calls both not converged (issue 2025), so it would test nothing here
            @test new.converged && old.converged
            # standard errors of the means and residual parameters; all of them away from an edge
            edge = cond(old.ranef.Sigma_a) > 1e6; k = edge ? (1:7) : (1:10); nedge += edge
            a, b = sqrt.(max.(diag(new.vcov)[k], 0)), sqrt.(max.(diag(old.vcov)[k], 0))
            @test all(isfinite, a) == all(isfinite, b)
            all(isfinite, b) && @test maximum(abs, a - b) < 5e-3 * maximum(b)
            # the end point against the dense likelihood, which shares no code with the package
            n = length(d.g); Z = zeros(n, size(d.K, 1)); for i in 1:n; Z[i, d.g[i]] = 1; end
            dd = (; q = 2, n, K = d.K, Z, X = [ones(n) d.tab.x], Y = [d.tab.y1 d.tab.y2])
            phi = [new.theta[8:10]; new.theta[5:7]]
            @test -_aireml_dense_nll(phi, dd) ≈ new.reml_loglik atol = 1e-6
            @test maximum(abs, ForwardDiff.gradient(p -> _aireml_dense_nll(p, dd), phi)) < 1e-3
        end
        @test nedge <= 4                             # most of these data sets test every standard error
        # ML never uses the new engine; a forced failure reaches the present one, and the record says so
        d = _q2_data(1); old, _ = _q2_fit(d)
        @test _q2_fit(d; request = :fast, method = :ML)[2] === :none
        f, fin = _q2_fit(d; request = :fast_fail)
        @test fin === :lbfgs && f.reml_loglik > old.reml_loglik - 1e-8
    end
    println("AIREML G3Q PASSED")
end

const _Q2_HARD = [
    ("rank 1", s -> _q2_data(s; L = [0.8 0; 0.6 0.0])),
    ("one group SD 0", s -> _q2_data(s; L = [0.0 0; 0.0 0.7])),
    ("both group SDs 0", s -> _q2_data(s; L = zeros(2, 2))),
    ("one row per tip", s -> _q2_data(s; G = 32, m = 1)),
    ("rho12 near 1", s -> _q2_data(s; D = [0.7 0.6; 0.0 0.02])),
    ("4 tips", s -> _q2_data(s; G = 4)),
    ("8 tips", s -> _q2_data(s; G = 8)),
    ("unbalanced", s -> _q2_data(s; sizes = (1, 1, 2, 9))),
    ("small residual", s -> _q2_data(s; D = [0.02 0.01; 0.0 0.02])),
    ("responses x 1e-3, 1e3", s -> _q2_data(s; scale = (1e-3, 1e3))),
    ("predictor x 1e4", s -> _q2_data(s; xscale = 1e4)),
    ("relmat, one row", s -> _q2_data(s; kind = :relmat, G = 24, m = 1)),
    ("relmat, 6 levels", s -> _q2_data(s; kind = :relmat, G = 6)),
]

# Small random designs. In these a group SD often goes to 0, where a search on the log scale can stop at a
# point that is not a maximum.
function _q2_small(seed)
    rng = MersenneTwister(seed); G = rand(rng, 4:14); m = rand(rng, 1:3); kind = rand(rng, 1:4)
    K = kind == 1 ? Matrix(1.0I, G, G) :
        kind == 2 ? 0.98 .* [(i <= G ÷ 2) == (j <= G ÷ 2) for i in 1:G, j in 1:G] + 0.02I :
        kind == 3 ? (A = randn(rng, G, 2); C = A * A' + 1e-4I; s = sqrt.(diag(C)); Matrix(Symmetric(C ./ (s * s')))) :
        (z = 3 .* randn(rng, G); Matrix(Symmetric([exp(-abs(a - b)) for a in z, b in z] + 1e-6I)))
    g = repeat(1:G, m); n = length(g); L = [exp(randn(rng)) 0; randn(rng) exp(randn(rng) - 1)]; x = randn(rng, n)
    Y = [x -x] + (cholesky(Symmetric(K)).L * randn(rng, G, 2) * L')[g, :] + randn(rng, n, 2) * [1 randn(rng); 0 0.5]
    return (; kind = :relmat, K, g, tab = (; y1 = Y[:, 1], y2 = Y[:, 2], x, id = g))
end

# Three of these data sets, stored: `rand(rng, 4:14)` gives other numbers on other Julia versions. They are seeds
# 782, 1053 and 1101 on Julia 1.13. Lines: "row", level, x, y1, y2; or "K", row, column, value.
function _q2_false_edge(seed)
    L = [split(l, ",") for l in eachline(joinpath(@__DIR__, "fixtures", "aireml_false_edge.csv")) if startswith(l, "$seed,")]
    num(part, j) = [parse(Float64, l[j]) for l in L if l[2] == part]
    g, i, j, v = Int.(num("row", 3)), Int.(num("K", 3)), Int.(num("K", 4)), num("K", 5); K = zeros(maximum(j), maximum(j))
    for t in eachindex(v); K[i[t], j[t]] = K[j[t], i[t]] = v[t]; end
    return (; kind = :relmat, K, g, tab = (; y1 = num("row", 5), y2 = num("row", 6), x = num("row", 4), id = g))
end

if _aireml_run("G4Q")
    @testset "two responses: a false edge is left" begin
        # each of these stopped with a group SD of 0, up to 9e-4 below the maximum, and was called converged
        for seed in (782, 1053, 1101)
            d = _q2_false_edge(seed); new, fin = _q2_fit(d; request = :fast); old, _ = _q2_fit(d)
            @test fin === :aireml && new.converged
            @test new.reml_loglik > old.reml_loglik - 1e-6
        end
        low = 0; nfall = 0
        for seed in 1:60
            d = _q2_small(seed); length(d.g) >= 6 || continue
            new, fin = _q2_fit(d; request = :fast); old, _ = _q2_fit(d)
            low += new.reml_loglik < old.reml_loglik - 1e-6; nfall += fin !== :aireml
        end
        @test low == 0
        @test nfall <= 5
        # a predictor with a large mean
        d = _q2_data(1; kind = :relmat, G = 12); a, _ = _q2_fit(d; request = :fast)
        b, fin = _q2_fit(merge(d, (; tab = merge(d.tab, (; x = 1e4 .+ d.tab.x)))); request = :fast)
        @test fin === :aireml
        @test b.reml_loglik ≈ a.reml_loglik atol = 1e-6
        # 60 tips, with more than one peak under ML (fixture of test_q2_phylo_rank1_start.jl)
        dir = joinpath(@__DIR__, "fixtures", "q2_phylo_rank1"); rows = [split(l, ",") for l in eachline(joinpath(dir, "data.csv"))]
        col(nm) = [strip(r[findfirst(==(nm), strip.(rows[1], '"'))], '"') for r in rows[2:end]]
        num(nm) = parse.(Float64, col(nm)); sp = String.(col("species"))
        d = (; kind = :phylo, phy = augmented_phy(strip(read(joinpath(dir, "tree.nwk"), String))), tab = (; y1 = num("y"), y2 = num("y2"), x = num("x"), id = sp))
        f, fin = _q2_fit(d; request = :fast)
        @test fin === :aireml && f.converged
        @test f.reml_loglik ≈ -524.4687675097103 atol = 1e-6
    end
    @testset "two responses: hard cases" begin
        nfall = 0
        for (name, make) in _Q2_HARD
            c = zeros(Int, 6)
            for seed in 1:10
                d = make(seed); new, fin = _q2_fit(d; request = :fast)
                old = try _q2_fit(d)[1] catch; nothing end
                fits = old === nothing ? (new,) : (old, new); best = _q2_best(d, fits...)
                c .+= (fin !== :aireml, old === nothing, old !== nothing && old.reml_loglik < best - 1e-6,
                       old !== nothing && new.reml_loglik < old.reml_loglik - 1e-6,
                       new.reml_loglik < best - 1e-6, new.converged && new.reml_loglik < best - 1e-6)
            end
            println(rpad(name, 24), " of 10: fallback ", c[1], " | present: error ", c[2], ", short ", c[3],
                    " | new: worse than present ", c[4], ", short ", c[5], ", short but called converged ", c[6])
            @test c[4] == 0
            @test c[6] == 0
            nfall += c[1]
        end
        @test nfall <= 3
    end
    println("AIREML G4Q PASSED")
end

# drmTMB (R) as an outside judge: 7 models x 3 data sets, stored by fixtures/aireml_drmtmb/gen_ref.R.
const _DRMTMB_DIR = joinpath(@__DIR__, "fixtures", "aireml_drmtmb")
function _drmtmb_csv(f)
    rows = [split(l, ",") for l in eachline(joinpath(_DRMTMB_DIR, f)) if !isempty(l)]
    num(v) = all(x -> tryparse(Float64, x) !== nothing, v) ? parse.(Float64, v) : String.(v)
    return (; (Symbol(rows[1][j]) => num([r[j] for r in rows[2:end]]) for j in eachindex(rows[1]))...)
end
function _drmtmb_fit(kind, q, tab)
    lev = String.(split(readline(joinpath(_DRMTMB_DIR, "K.csv")), ",")); M(f) = reduce(hcat, collect(_drmtmb_csv(f)))
    kw = kind == "phylo" ? (; tree = augmented_phy(strip(read(joinpath(_DRMTMB_DIR, "tree.nwk"), String)))) :
        kind == "relmat" ? (; K = M("K.csv")) : kind == "animal" ? (; A = M("A.csv")) : (; coords = M("coords.csv"))
    kind == "phylo" || (tab = merge(tab, (; id = Int.(indexin(tab.id, lev)))))      # rows of the matrix
    form = if q == 1
        bf(kind == "relmat" ? @formula(y1 ~ x + relmat(1 | id)) : kind == "animal" ? @formula(y1 ~ x + animal(1 | id)) :
           @formula(y1 ~ x + spatial(1 | id)), @formula(sigma ~ 1))
    else
        f1, f2 = kind == "phylo" ? (@formula(y1 ~ x + phylo(1 | id)), @formula(y2 ~ x + phylo(1 | id))) :
            kind == "relmat" ? (@formula(y1 ~ x + relmat(1 | id)), @formula(y2 ~ x + relmat(1 | id))) :
            kind == "animal" ? (@formula(y1 ~ x + animal(1 | id)), @formula(y2 ~ x + animal(1 | id))) :
            (@formula(y1 ~ x + spatial(1 | id)), @formula(y2 ~ x + spatial(1 | id)))
        bf(mu1 = f1, mu2 = f2, sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1), rho12 = @formula(rho12 ~ 1))
    end
    e = DRModels._REMLEngine(:fast)
    f = DRModels._with_reml_engine(() -> drm(form, Gaussian(); data = tab, method = :REML, kw...), e)
    return f, e.finished
end

if _aireml_run("G5")
    @testset "same REML answer as drmTMB" begin
        ref = _drmtmb_csv("drmtmb_reference.csv")
        for q in 1:2, kind in ("phylo", "relmat", "animal", "spatial"), seed in 1:3
            (q == 1 && kind == "phylo") && continue
            at = (ref.kind .== kind) .& (ref.q .== q) .& (ref.seed .== seed)
            r = Dict(zip(ref.quantity[at], ref.value[at]))
            f, finished = _drmtmb_fit(kind, q, _drmtmb_csv("$(kind)_q$(q)_s$(seed).csv")); t = f.theta
            if q == 1
                @test f.reml_loglik ≈ r["loglik"] atol = 1e-4
                @test abs(t[1] - r["b0"]) < 0.02r["se0"] && abs(t[2] - r["b1"]) < 0.02r["se1"]
                @test exp(t[3]) ≈ r["sigma"] rtol = 0.01
                @test exp(t[4]) ≈ r["sd"] rtol = 0.01
                @test sqrt.(diag(f.vcov)[1:2]) ≈ [r["se0"], r["se1"]] rtol = 1e-4
            else
                S = f.ranef.Sigma_a; sd = sqrt.(diag(S))
                @test f.reml_loglik ≈ r["loglik"] atol = (kind == "phylo" ? 2e-4 : 1e-5)
                @test t[1:4] ≈ [r["b10"], r["b11"], r["b20"], r["b21"]] atol = 1e-4
                @test exp.(t[5:6]) ≈ [r["sigma1"], r["sigma2"]] atol = 1e-4
                @test tanh(t[7]) ≈ r["rho12"] atol = 1e-4
                @test sd ≈ [r["sd1"], r["sd2"]] atol = 1e-4
                @test S[1, 2] / prod(sd) ≈ r["cor"] atol = 1e-4
                # means, log residual SDs and atanh(rho12); the group covariance has another parameterisation there
                @test sqrt.(diag(f.vcov)[1:7]) ≈ [r["se$i"] for i in 1:7] rtol = 1e-4
            end
            @test finished === (q == 1 ? :decomposed : :aireml)          # the new engine, not the fallback
        end
    end
    println("AIREML G5 PASSED")
end

# The full restricted objective of a two-response fit from a dense V, in the order of `fit.theta`: the ML
# negative log-likelihood at the given means plus log|X'V^-1 X| / 2, normalised as the REML likelihood.
_q2_theta_phi(th) = (m = length(th) - 6; [th[m+4:m+6]; th[m+1:m+3]])
function _q2_dense_theta_nll(th, d)
    V = _aireml_dense_V(_q2_theta_phi(th), d); y = vec(permutedims(d.Y)); X = kron(d.X, Matrix(1.0I, 2, 2))
    ch = cholesky(Symmetric(V)); r = y - X * vec(permutedims(reshape(th[1:end-6], :, 2)))
    return 0.5 * ((length(y) - size(X, 2)) * log(2pi) + logdet(ch) + logdet(cholesky(Symmetric(X' * (ch \ X)))) + dot(r, ch \ r))
end

function _q2_dense_data(d)
    n = length(d.g); Z = zeros(n, size(d.K, 1)); for i in 1:n; Z[i, d.g[i]] = 1; end
    return (; q = 2, n, Z, d.K, X = [ones(n) d.tab.x], Y = [d.tab.y1 d.tab.y2])
end

if _aireml_run("GS")
    @testset "two responses: REML standard errors and stored objective" begin
        cases = [(; kind, seed, more...) for kind in (:phylo, :relmat, :animal, :spatial) for (seed, more) in
                 ((2, (;)), (3, (; sizes = [1, 2, 7])), (4, (; scale = (1e-3, 1e3), xscale = 50.0)))]
        inside = 0
        for c in cases
            d = _q2_data(c.seed; c.kind, Base.structdiff(c, (; kind = 0, seed = 0))...); f, _ = _q2_fit(d; request = :fast); th = f.theta
            j = _q2_dense_data(d)
            # one objective everywhere: `nll`, `loglik`, `gradient` and the dense restricted likelihood
            @test -f.nll(th) ≈ f.reml_loglik atol = 1e-7
            @test _q2_dense_theta_nll(th, j) ≈ f.nll(th) atol = 1e-6
            H = ForwardDiff.hessian(t -> _q2_dense_theta_nll(t, j), th); s = sqrt.(diag(H))
            @test maximum(abs, DRModels.gradient(f) ./ s) < 1e-3
            h = DRModels._q2_reml_hessian(f.ranef.prob, f.ranef.Q_cond, th)
            # a coordinate the data do not identify has no scale; the other fits check all of them
            on = convergence_status(f) === :boundary ? findall(>(1e-6), diag(H)) : (1:10)
            @test h == h' && maximum(abs, ((h - H) ./ (s * s'))[on, on]) < 1e-6
            convergence_status(f) === :converged || continue
            inside += 1; se = 1 ./ s; C = se .* inv(Symmetric(H ./ (s * s'))) .* se'
            @test maximum(abs, (f.vcov - C) ./ sqrt.(diag(C) * diag(C)')) < 1e-5
            # the old search gives the same standard errors at its own end point
            # (with the responses in very different units it can stop at a worse point, for example at a
            # correlation of 1, and which point depends on the Julia version)
            old, _ = _q2_fit(d); same = old.converged && f.nll(old.theta) < f.nll(th) + 1e-5
            @test same || c.seed == 4
            same && @test sqrt.(diag(old.vcov)) ≈ sqrt.(diag(C)) rtol = 1e-2
            # not the ML curvature at the same point, which these fits reported before
            ml = t -> _q2_dense_theta_nll(t, j) - 0.5 * logdet(Symmetric(let V = _aireml_dense_V(_q2_theta_phi(t), j), X = kron(j.X, Matrix(1.0I, 2, 2)); X' * (Symmetric(V) \ X) end))
            old_se = sqrt.(diag(inv(Symmetric(ForwardDiff.hessian(ml, th)))))
            @test maximum(abs, old_se ./ sqrt.(diag(C)) .- 1) > 1e-3
        end
        @test inside >= 6      # at least half; the data, and so the count, differ between Julia versions
        # a group correlation of 1: only the direction the data do not identify has no standard error
        f, _ = _drmtmb_fit("phylo", 2, _drmtmb_csv("phylo_q2_s3.csv"))
        @test convergence_status(f) === :boundary && all(isfinite, f.vcov[1:9, 1:9]) && isnan(f.vcov[10, 10])
        # a profile interval is built from the same objective, so it surrounds the estimate about evenly
        f, _ = _q2_fit(_q2_data(2; kind = :relmat); request = :fast)
        r = only(confint(f; method = :profile, parm = [:sigma1])); half = 1.959964 * sqrt(f.vcov[5, 5])
        @test 0.9 < (r.upper - r.estimate) / half < 1.2 && 0.8 < (r.estimate - r.lower) / half < 1.1
        # `objective_at` moves the means too, to their GLS values: the restricted likelihood of the variances alone
        for (seed, kw) in ((2, (;)), (3, (; sizes = [1, 2, 9])))
            d = _q2_data(seed; kind = :relmat, kw...); f, _ = _q2_fit(d; request = :fast); j = _q2_dense_data(d)
            for step in (0.0, 0.3, 1.0)
                th = copy(f.theta); th[5] += step
                at = Dict("fixef:sigma1:(Intercept)" => th[5])
                @test DRModels.objective_at(f; at) ≈ _aireml_dense_nll(_q2_theta_phi(th), j) atol = 1e-6
            end
        end
        # one and three coefficients per response
        d = _q2_data(2; kind = :relmat); z = abs2.(d.tab.x); rhs = @formula(rho12 ~ 1)
        for (f1, f2, X) in ((@formula(y1 ~ 1 + relmat(1 | id)), @formula(y2 ~ 1 + relmat(1 | id)), ones(length(z), 1)),
                            (@formula(y1 ~ x + z + relmat(1 | id)), @formula(y2 ~ x + z + relmat(1 | id)), [ones(length(z)) d.tab.x z]))
            f = drm(bf(mu1 = f1, mu2 = f2, sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1), rho12 = rhs), Gaussian();
                    data = merge(d.tab, (; z)), K = d.K, method = :REML)
            j = merge(_q2_dense_data(d), (; X)); H = ForwardDiff.hessian(t -> _q2_dense_theta_nll(t, j), f.theta)
            @test -f.nll(f.theta) ≈ f.reml_loglik atol = 1e-7
            @test _q2_dense_theta_nll(f.theta, j) ≈ f.nll(f.theta) atol = 1e-6
            @test sqrt.(diag(f.vcov)) ≈ sqrt.(diag(inv(Symmetric(H)))) rtol = 1e-6
        end
        # a residual SD far below the group SD, where rounding in the score is large
        for (s2, tol) in ((1e-2, 1e-5), (1e-3, 1e-4), (1e-4, 1e-2))
            d = _q2_data(2; kind = :relmat, D = [0.7 0.0; 0.0 s2]); f, _ = _q2_fit(d; request = :fast); j = _q2_dense_data(d)
            H = ForwardDiff.hessian(t -> _q2_dense_theta_nll(t, j), f.theta); s = sqrt.(diag(H))
            @test sqrt.(diag(f.vcov)) ≈ sqrt.(diag(inv(Symmetric(H ./ (s * s'))))) ./ s rtol = tol
        end
    end
    println("AIREML GS PASSED")
end

if _aireml_run("GD")
    @testset "default engines, and the way back" begin
        ran(f) = (e = DRModels._REMLEngine(:fast); r = DRModels._with_reml_engine(f, e); (r, e.finished))
        d = _relmat_data(MersenneTwister(5), 12, 4); tab = (; y = d.y, x = d.X[:, 2], id = d.g)
        q = _q2_data(3); qr2 = _q2_data(3; kind = :relmat, G = 12)
        biv(k) = bf(mu1 = k === :phylo ? @formula(y1 ~ x + phylo(1 | id)) : @formula(y1 ~ x + relmat(1 | id)),
                    mu2 = k === :phylo ? @formula(y2 ~ x + phylo(1 | id)) : @formula(y2 ~ x + relmat(1 | id)),
                    sigma1 = @formula(sigma1 ~ 1), sigma2 = @formula(sigma2 ~ 1), rho12 = @formula(rho12 ~ 1))
        sig = @formula(sigma ~ 1)
        cases = ((bf(@formula(y ~ x + relmat(1 | id)), sig), tab, (; K = d.K), :decomposed),
                 (bf(@formula(y ~ x + animal(1 | id)), sig), tab, (; A = d.K), :decomposed),
                 (bf(@formula(y ~ x + spatial(1 | id)), sig), tab, (; coords = hcat(1.0:12, abs2.(1.0:12) ./ 7)), :decomposed),
                 (biv(:phylo), q.tab, (; tree = q.phy), :aireml), (biv(:relmat), qr2.tab, (; K = qr2.K), :aireml))
        for (form, data, kw, engine) in cases
            go(; more...) = drm(form, Gaussian(); data, kw..., more...)
            old, fin = ran(() -> go(method = :REML, algorithm = :lbfgs)); @test fin === :none
            new = go(method = :REML)                                       # no switch: the default
            @test ran(() -> go(method = :REML))[2] === engine
            @test new.theta != old.theta                                   # it was a different search
            @test new.converged && old.converged && convergence_status(new) == convergence_status(old)
            @test estimation_method(new) === :REML
            @test new.reml_loglik ≈ old.reml_loglik atol = 1e-6
            @test isapprox(sqrt.(abs.(diag(new.vcov))), sqrt.(abs.(diag(old.vcov))); rtol = 1e-2, nans = true)
            @test ran(() -> go())[2] === :none                             # ML does not reach it
            @test go().theta == go(algorithm = :lbfgs).theta
            # a refit is the same fit
            @test update(new; data, method = :REML, kw...).theta == new.theta
            engine === :aireml && continue            # bootstrap_result does not support this model with any engine
            # bootstrap refits: the same draws give the same intervals from either search
            ci(f, alg) = bootstrap_result(f; data, B = 12, rng = MersenneTwister(1), algorithm = alg, kw...)
            a = ci(new, :auto); b = ci(old, :lbfgs)
            @test a.used == b.used >= 11
            near(u, v) = isapprox(u, v; atol = 0.02 * (1 + abs(v)), nans = true) || max(u, v) < -8   # a log SD of zero
            for (u, v) in zip(a.summary, b.summary)
                @test near(u.lower, v.lower) && near(u.upper, v.upper)
            end
        end
        # missing responses that also remove a whole level
        y = convert(Vector{Union{Missing,Float64}}, d.y); y[[2, 9]] .= missing; y[d.g .== 5] .= missing
        gappy(alg) = drm(cases[1][1], Gaussian(); data = merge(tab, (; y)), K = d.K, method = :REML, algorithm = alg)
        new, fin = ran(() -> gappy(:auto)); old = gappy(:lbfgs)
        @test fin === :decomposed && new.converged && old.converged
        @test new.reml_loglik ≈ old.reml_loglik atol = 1e-6
        @test new.theta ≈ old.theta rtol = 1e-3
        @test_throws "algorithm" drm(biv(:phylo), Gaussian(); data = q.tab, tree = q.phy, method = :REML, algorithm = :gls)
    end
    println("AIREML GD PASSED")
end
