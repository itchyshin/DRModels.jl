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
_relmat_now(d) = DRModels._fit_structured_gaussian(Gaussian(), d.y, d.X, ones(length(d.y), 1), d.g, size(d.K, 1), d.K,
    ["b$j" for j in axes(d.X, 2)], ["(Intercept)"], :id, 1e-8; reml = true)
function _relmat_new(d; request = :decomposed)
    e = DRModels._REMLEngine(request)
    f = DRModels._with_reml_engine(() -> _relmat_now(d), e)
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
        calls = (relmat = () -> drm(bf(@formula(y ~ x + relmat(1 | id)), @formula(sigma ~ 1)), Gaussian(); data = tab, K = base.K, method = :REML),
                 animal = () -> drm(bf(@formula(y ~ x + animal(1 | id)), @formula(sigma ~ 1)), Gaussian(); data = tab, A = base.K, method = :REML),
                 spatial = () -> drm(bf(@formula(y ~ x + spatial(1 | id)), @formula(sigma ~ 1)), Gaussian(); data = tab, coords = xy, method = :REML))
        for call in calls
            old = call(); e = DRModels._REMLEngine(:decomposed); new = DRModels._with_reml_engine(call, e)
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
        @test DRModels._reml_engine_request() === nothing      # the switch does not leak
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
        d = _relmat_data(MersenneTwister(1), 12, 4); f, fin = _relmat_new(d; request = :decomposed_fail)
        @test fin === :lbfgs
        @test f.converged
        @test f.reml_loglik ≈ _relmat_now(d).reml_loglik atol = 1e-8
        # sigma ~ 0 + x has one column but is not an intercept: never the new engine
        x = 1 .+ rand(MersenneTwister(2), length(d.y)); e = DRModels._REMLEngine(:decomposed)
        DRModels._with_reml_engine(e) do
            DRModels._fit_structured_gaussian(Gaussian(), d.y, d.X, reshape(x, :, 1), d.g, 12, d.K, ["a", "b"], ["x"], :id, 1e-8; reml = true)
        end
        @test e.finished === :none
    end
    println("AIREML G4R PASSED")
end
