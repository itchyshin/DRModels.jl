# Coverage of 95% profile intervals under ML and REML, both fitted to the same data sets.
# One design and a range of replicates per call:
#   julia --project=<env> bench/reml_profile_coverage.jl DESIGN FIRST LAST OUT.csv
# Designs: ri = (1 | g), rm = relmat(1 | g), ph = phylo(1 | g) with 3 rows per group;
# bo = (1 | p | g) and br = relmat(1 | g) for two responses. The number is the count of groups.
# Truth: intercept 1, slope of x 0.5, slope of the group-level z 0, residual SD 0.8, group SD
# 0.5 (one response) or 0.7 (two), residual correlation 0.4, group correlation 0.5.
# Columns: design, replicate, method, status, coefficient, truth, estimate, lower, upper, seconds.
# A failed search is written as NaN. The seed depends on `hash`, so the data differ between
# Julia versions. The study in developer note section 12 ran on Julia 1.12.6.
using DRModels, Random, LinearAlgebra, Printf
const CELLS=Dict(
 "ri6"=>(:ri,6,5,0.5), "ri20"=>(:ri,20,5,0.5), "rm20"=>(:rm,20,5,0.5), "ph32"=>(:ph,32,3,0.5),
 "b12"=>(:bo,12,5,0.7), "b30"=>(:bo,30,5,0.7), "br20"=>(:br,20,5,0.7))
kind,G,m,sd=CELLS[ARGS[1]]; n=G*m; g=repeat(1:G,inner=m); σ=0.8; ρ=0.4; ρg=0.5
K=[0.6^abs(i-j) for i in 1:G, j in 1:G]; tree=kind===:ph ? random_balanced_tree(G;branch_length=1/log2(G)) : nothing
C= kind in (:rm,:br) ? K : kind===:ph ? Matrix(sigma_phy_dense(tree;σ²_phy=1.0)) : Matrix(1.0I,G,G)
L=cholesky(Symmetric(C)).L
s1=@formula(sigma1~1);s2=@formula(sigma2~1);r=@formula(rho12~1)
f= kind===:ri ? bf(@formula(y~x+z+(1|g)),@formula(sigma~1)) : kind===:rm ? bf(@formula(y~x+z+relmat(1|g)),@formula(sigma~1)) :
   kind===:ph ? bf(@formula(y~x+z+phylo(1|g)),@formula(sigma~1)) :
   kind===:bo ? bf(mu1=@formula(y1~x+z+(1|p|g)),mu2=@formula(y2~x+z+(1|p|g)),sigma1=s1,sigma2=s2,rho12=r) :
                bf(mu1=@formula(y1~x+z+relmat(1|g)),mu2=@formula(y2~x+z+relmat(1|g)),sigma1=s1,sigma2=s2,rho12=r)
kw= kind in (:rm,:br) ? (;K) : kind===:ph ? (;tree) : (;)
RG=isdefined(DRModels,:RHO_GUARD) ? DRModels.RHO_GUARD : 1.0
truth(p,c)= p in (:mu,:mu1,:mu2) ? (c=="(Intercept)" ? 1.0 : c=="x" ? 0.5 : 0.0) : p in (:sigma,:sigma1,:sigma2) ? log(σ) :
  p===:rho12 ? atanh(ρ/RG) : p===:resd ? log(sd) : endswith(c,":L11") ? log(sd) : NaN
open(ARGS[4],"w") do io
 for rep in parse(Int,ARGS[2]):parse(Int,ARGS[3])
  rng=MersenneTwister(hash((ARGS[1],rep))%UInt32); x=randn(rng,n); z=randn(rng,G)[g]
  a=sd*(L*randn(rng,G)); e=randn(rng,n); y=1 .+0.5x+a[g]+σ*e
  dat= kind in (:bo,:br) ? (b=ρg*a+sqrt(1-ρg^2)*sd*(L*randn(rng,G)); (;y1=y,y2=1 .+0.5x+b[g]+σ*(ρ*e+sqrt(1-ρ^2)*randn(rng,n)),x,z,g)) : (;y,x,z,g)
  for M in (:ML,:REML)
   t0=time()
   try
    fit=drm(f,Gaussian();data=dat,method=M,kw...); st=convergence_status(fit)
    pr=kind in (:bo,:br) ? [:mu1,:sigma1,:rho12] : nothing
    PR= pr===nothing ? [profile_result(fit)] : [profile_result(fit;parm=[p]) for p in pr]
    for z1 in PR, (q0,s) in zip(z1.ci,z1.stats)
     q=merge(q0,(lower=s.lower_endpoint_failed ? NaN : q0.lower, upper=s.upper_endpoint_failed ? NaN : q0.upper))
     tr=truth(q.param,q.coef); isnan(tr) && continue; q.scale===:sd && (tr=exp(tr))
     @printf(io,"%s,%d,%s,%s,%s:%s,%.6g,%.6g,%.6g,%.6g,%.3f\n",ARGS[1],rep,M,st,q.param,q.coef,tr,q.estimate,q.lower,q.upper,time()-t0)
    end
   catch err
    @printf(io,"%s,%d,%s,ERROR,%s,NaN,NaN,NaN,NaN,%.3f\n",ARGS[1],rep,M,replace(first(sprint(showerror,err),60),r"[,\n]"=>" "),time()-t0)
   end
  end
 end
end
