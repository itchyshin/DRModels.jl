# fit_em_closed.jl — FAST correct EM using ONLY profiled-fast validated pieces.
# Root cause (profiled at p=100): finite-diff Λ gradient = 420ms = 2725× the
# 0.2ms closed-form Λ update. Fix: Λ update = closed-form direction (0.2ms,
# from current û + Takahashi) + WARM-started-E-step line search (1.2ms/eval),
# which prevents the closed-form's overshoot while staying ~50× faster than
# finite-diff and correct (line-searched on the TRUE Laplace marginal).
# Warm-start the E-step throughout. β by conditional Newton. No exact-gradient
# dependency, no Dual-through-sparse.
using LinearAlgebra, SparseArrays, ForwardDiff, Random, Statistics, Printf
if !isdefined(@__MODULE__, :mstep_Lambda)
    include(joinpath(@__DIR__, "..", "sparse_em_fit.jl"))
end

function _closed_count(name, value)
    value isa Integer && !(value isa Bool) && 1 <= value <= typemax(Int) ||
        throw(ArgumentError("$name must be a positive integer"))
    return Int(value)
end

function _closed_inputs(prob, Q, β, Λ)
    Λ isa AbstractMatrix{<:Real} && size(Λ) == (4, 4) && all(isfinite, Λ) &&
        issymmetric(Λ) && isposdef(Λ) ||
        throw(ArgumentError("Λ must be a finite symmetric positive-definite 4×4 matrix"))
    prob isa AugProblem || throw(ArgumentError("expected an AugProblem"))
    n = prob.n_total
    Q isa SparseMatrixCSC{<:Real} && size(Q) == (n, n) && all(isfinite, nonzeros(Q)) &&
        issymmetric(Q) || throw(ArgumentError("Q_cond must be finite, sparse, symmetric and $n×$n"))
    all(isfinite, prob.y1) && all(isfinite, prob.y2) ||
        throw(ArgumentError("stored responses must be finite"))
    for (name, X) in zip((:mu1, :mu2, :s1, :s2, :rho),
                         (prob.X1, prob.X2, prob.Xs1, prob.Xs2, prob.Xr))
        all(isfinite, X) || throw(ArgumentError("design for $name must be finite"))
        b = hasproperty(β, name) ? getproperty(β, name) : nothing
        b isa AbstractVector{<:Real} && length(b) == size(X, 2) && all(isfinite, b) ||
            throw(ArgumentError("β.$name must be a finite vector of length $(size(X, 2))"))
    end
end

function _closed_mode(prob, u)
    u isa AbstractVector{<:Real} && length(u) == 4 * prob.n_total && all(isfinite, u) ||
        throw(ArgumentError("mode must contain four finite values per node"))
    return convert(Vector{Float64}, u)
end

function _closed_marginal(prob, Q_cond, β, Λ, u0, nit)
    P = prior_precision(Q_cond, inv(Λ))
    all(isfinite, nonzeros(P)) || throw(DomainError(Λ, "non-finite prior precision"))
    u, ch, _ = estep_mode(prob, P, β; u0=u0, n_newton=nit)
    return laplace_ll(prob, P, β, u, ch), u, ch
end

"""Return the Laplace log likelihood, warm-started mode and Hessian factor."""
function marg_warm(prob, Q_cond, β, Λ, u0; nit=15)
    nit = _closed_count("nit", nit)
    _closed_inputs(prob, Q_cond, β, Λ)
    ll, u, ch = _closed_marginal(prob, Q_cond, β, Λ, _closed_mode(prob, u0), nit)
    isfinite(ll) && all(isfinite, u) || throw(DomainError(ll, "non-finite warm marginal or mode"))
    return ll, u, ch
end

# Keep the factor and mode paired with the best finite marginal.
function _closed_search(evaluate, Λem, start)
    Λ = first(start)
    best = start
    for α in (1.0, 0.6, 0.3, 0.15, 0.07, 0.03, 0.01)
        Λα = Matrix(Symmetric(Λ .+ α .* (Λem .- Λ)))
        all(isfinite, Λα) && isposdef(Λα) || continue
        trial = try
            evaluate(Λα)
        catch err
            err isa InterruptException && rethrow()
            err isa Union{DomainError, PosDefException, SingularException, OverflowError} || rethrow()
            continue
        end
        llα, uα, chα = trial
        if isfinite(llα) && llα > best[2] && all(isfinite, uα)
            best = (Λα, llα, uα, chα)
        end
    end
    return best
end

"""Search along the closed-form covariance update, retaining the incumbent on ties."""
function lambda_step(prob, Q_cond, β, Λ, u, ch, ll0)
    _closed_inputs(prob, Q_cond, β, Λ)
    u = _closed_mode(prob, u)
    ll0 isa Real && !(ll0 isa Bool) && isfinite(ll0) ||
        throw(ArgumentError("ll0 must be a finite log likelihood"))
    ch isa SparseArrays.CHOLMOD.Factor{Float64} && size(ch) == (length(u), length(u)) &&
        issuccess(ch) || throw(ArgumentError("expected a successful sparse Hessian factor matching the mode"))
    Λem = mstep_Lambda(prob, Q_cond, u, ch)
    return _closed_search(Λem, (Λ, ll0, u, ch)) do A
        _closed_marginal(prob, Q_cond, β, A, u, 15)
    end
end

"""Fit the four-axis model, recording the initial and each accepted iteration's marginal."""
function fit_em_closed(prob, Q_cond, β0, Λ0; max_em=150, tol=1e-6, verbose=true)
    max_em = _closed_count("max_em", max_em)
    tol isa Real && !(tol isa Bool) && isfinite(tol) && tol > 0 ||
        throw(ArgumentError("tol must be finite and positive"))
    verbose isa Bool || throw(ArgumentError("verbose must be a Bool"))
    _closed_inputs(prob, Q_cond, β0, Λ0)
    β = β0; Λ = Matrix(Λ0)
    ll, u, ch = _closed_marginal(prob, Q_cond, β, Λ, nothing, 60)
    isfinite(ll) && all(isfinite, u) || throw(DomainError(ll, "non-finite initial marginal or mode"))
    hist = [ll]
    verbose && @info "init" loglik=round(ll;digits=4)
    it_done = 0
    for it in 1:max_em
        it_done = it; ll0 = ll
        βn = mstep_beta(prob, u, β)
        if all(b -> all(isfinite, b), βn)
            lln, un, chn = _closed_marginal(prob, Q_cond, βn, Λ, u, 15)
            if isfinite(lln) && lln >= ll && all(isfinite, un)
                β, ll, u, ch = βn, lln, un, chn
            end
        end
        Λ, ll, u, ch = lambda_step(prob, Q_cond, β, Λ, u, ch, ll)
        push!(hist, ll)
        verbose && (it<=8 || it%10==0) && @info "it $it" loglik=round(ll;digits=4) Δ=round(ll-ll0;digits=6)
        if ll - ll0 < tol && it > 3; verbose && @info "converged" it loglik=round(ll;digits=4); break; end
    end
    @assert all(diff(hist) .>= -1e-6) "marginal decreased: $(round.(hist;digits=4))"
    return (β=β, Λ=Λ, loglik=ll, u=u, iters=it_done, hist=hist)
end

if abspath(PROGRAM_FILE) == @__FILE__
    Random.seed!(7); p=20; n=p
    phy=random_balanced_tree(p;branch_length=0.2); Σ_phy=sigma_phy_dense(phy;σ²_phy=1.0)
    βt=(mu1=[1.0,0.5],mu2=[-0.3,0.4],s1=[-0.4],s2=[-0.5],rho=[0.3])
    Λt=[0.25 0.10 0.05 0.0;0.10 0.25 0.0 0.04;0.05 0.0 0.09 0.02;0.0 0.04 0.02 0.09];Λt=(Λt+Λt')/2
    x1=randn(n);X1=hcat(ones(n),x1);X2=hcat(ones(n),x1);Xs1=reshape(ones(n),n,1);Xs2=reshape(ones(n),n,1);Xr=reshape(ones(n),n,1)
    U=cholesky(Λt).L*randn(4,p)*cholesky(Symmetric(Σ_phy)).U
    y1=zeros(n);y2=zeros(n)
    for i in 1:n
        m1=(X1[i,:]'βt.mu1)+U[1,i];m2=(X2[i,:]'βt.mu2)+U[2,i]
        s1=exp((Xs1[i,:]'βt.s1)+U[3,i]);s2=exp((Xs2[i,:]'βt.s2)+U[4,i]);ρ=RHO_GUARD*tanh(Xr[i,:]'βt.rho)
        e=cholesky([s1^2 ρ*s1*s2;ρ*s1*s2 s2^2]).L*randn(2);y1[i]=m1+e[1];y2[i]=m2+e[2]
    end
    prob,Q_cond=make_problem(phy,y1,y2,X1,X2,Xs1,Xs2,Xr)
    β0=(mu1=X1\y1,mu2=X2\y2,s1=[log(std(y1.-X1*(X1\y1)))],s2=[log(std(y2.-X2*(X2\y2)))],rho=[0.0])
    fit_em_closed(prob,Q_cond,β0,Matrix(0.3*I(4));max_em=3,verbose=false)  # warmup
    t=@elapsed r=fit_em_closed(prob,Q_cond,β0,Matrix(0.3*I(4));max_em=200,tol=1e-6)
    println("\n=== fast closed-form EM p=20 ===")
    @printf "wall=%.3fs iters=%d logLik=%.4f\n" t r.iters r.loglik
    @printf "β_mu1 %s->%s  β_s1 %s->%s  β_rho %s->%s\n" βt.mu1 round.(r.β.mu1;digits=2) βt.s1 round.(r.β.s1;digits=2) βt.rho round.(r.β.rho;digits=2)
    println("Λ diag truth ",round.(diag(Λt);digits=3)," -> ",round.(diag(r.Λ);digits=3))
    println("=== done ===")
end
