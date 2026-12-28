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
