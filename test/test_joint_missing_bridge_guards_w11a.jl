module JointMissingBridgeGuardsW11A

using Test, DRModels, Random, LinearAlgebra

const prepare = DRModels._prepare_joint_bridge
const uncertainty = DRModels._joint_imputation_uncertainty
const huge = big(2)^1100

function payload(rng)
    n=12
    x=randn(rng,n)
    y=randn(rng,n)
    oy=trues(n);oy[4]=false
    ox=trues(n);ox[2]=false;ox[4]=false
    d=Dict{String,Any}("schema"=>"joint_missing_v1","predictor"=>"gaussian",
        "variable"=>"mass","x"=>x,"y"=>y,"observed_x"=>ox,"observed_y"=>oy,
        "X_mu"=>hcat(x,ones(n)),"X_sigma"=>ones(n,1),"X_predictor"=>ones(n,1),
        "mu_col"=>1,"mu_names"=>["mass","intercept"],"sigma_names"=>"intercept",
        "predictor_names"=>"intercept","original_row"=>collect(11:22),
        "options"=>Dict{String,Any}())
    d["x"][2]=NaN;d["x"][4]=Inf;d["y"][4]=-Inf
    return d
end

function two_payload(rng)
    d=payload(rng);n=length(d["y"])
    z=randn(rng,n)
    d["schema"]="joint_missing_two_gaussian_v1"
    d["variable"]=["mass","height"]
    d["X_mu"]=hcat(z,ones(n),d["X_mu"][:,1])
    d["mu_col"]=[3,1];d["mu_names"]=["height","intercept","mass"]
    d["x"]=hcat(d["x"],z);d["x"][3,2]=NaN
    d["observed_x"]=hcat(d["observed_x"],trues(n));d["observed_x"][3,2]=false
    d["X_predictor"]=(ones(n,1),ones(n,1))
    d["predictor_names"]=("intercept","intercept")
    return d
end

function finite_payload(rng)
    d=payload(rng);n=length(d["y"])
    d["schema"]="joint_missing_finite_v1";d["predictor"]="categorical"
    d["levels"]=["low","middle","high"];d["state_layout"]="row_then_state"
    codes=repeat([1,2,3],4)
    d["x"]=Float64.(codes);d["x"][2]=NaN;d["x"][4]=-Inf
    state=hcat(ones(3),[0.,1.,0.],[0.,0.,1.])
    d["X_mu_state"]=repeat(state,n,1);d["X_mu"]=state[codes,:]
    d["mu_names"]=["intercept","middle","high"]
    delete!(d,"mu_col")
    return d
end

function reject(d,key,value)
    bad=copy(d);bad[key]=value
    @test_throws ArgumentError prepare(bad)
end

@testset "joint bridge shared primitive validation" begin
    rng=Random.Xoshiro(110101)
    d=payload(rng);p=prepare(d)
    @test p.permutation==[2,1,3,4,5]
    @test p.g_tol===1e-8
    @test p.model.original_row==d["original_row"]
    @test ismissing(p.model.x[2]) && ismissing(p.model.x[4]) && ismissing(p.model.y[4])
    @test prepare(Dict{Symbol,Any}(Symbol(k)=>v for (k,v) in d)).permutation==p.permutation
    @test_throws ArgumentError prepare(nothing)
    @test_throws ArgumentError prepare(Dict{Any,Any}(:schema=>"a","schema"=>"b"))
    @test_throws ArgumentError prepare(Dict(1=>1))
    @test_throws ArgumentError prepare(Dict{String,Any}())
    @test_throws ArgumentError prepare(delete!(copy(d),"x"))
    reject(d,"unknown",1)
    for schema in (missing,nothing,1,"bad")
        reject(d,"schema",schema)
    end
    for name in ("",missing,"x\0y",:x)
        reject(d,"variable",name)
    end
    for col in (true,0,3,1.0,missing)
        reject(d,"mu_col",col)
    end
    for names in (["a","a"],["a",""],["a","b\0c"],["a"],Any["a",missing])
        reject(d,"mu_names",names)
    end
    reject(d,"x",zeros(11));reject(d,"y",zeros(12,1))
    reject(d,"observed_x",trues(11));reject(d,"observed_y",fill(2,12))
    reject(d,"observed_y",fill(missing,12))
    reject(d,"observed_x",fill(1.0,12))
    @test DRModels._joint_bridge_mask([0,1],2,"mask")==[false,true]
    @test_throws ArgumentError DRModels._joint_bridge_rows(Int[],0)
    @test DRModels._joint_bridge_rows([3.0,1.0],2)==[3,1]
    for ids in (nothing,Int[],fill(1,12),fill(true,12),fill(0,12),fill(-1,12),
                fill(1.5,12),fill(missing,12),fill(Inf,12),fill(NaN,12),fill(huge,12))
        reject(d,"original_row",ids)
    end
    for value in (true,false,0,-1,NaN,Inf,-Inf,missing,nothing,"1e-8",huge,inv(BigFloat(huge)))
        reject(d,"options",Dict("g_tol"=>value))
    end
    reject(d,"options",nothing);reject(d,"options",Dict("method"=>"REML"))
    reject(d,"options",Dict{Any,Any}(:g_tol=>0.1,"g_tol"=>0.2))
    good=copy(d);good["options"]=Dict(:g_tol=>1//100)
    @test prepare(good).g_tol===0.01
    for key in ("X_mu","X_sigma","X_predictor")
        reject(d,key,zeros(11,1));reject(d,key,zeros(12))
        for value in (NaN,Inf,-Inf,missing,huge,"1")
            A=Matrix{Any}(d[key]);A[2,1]=value
            reject(d,key,A)
        end
    end
    for key in ("x","y"),value in (NaN,Inf,-Inf,missing,huge,"1")
        a=Any[d[key]...];a[1]=value
        reject(d,key,a)
    end
    A=copy(d["X_mu"]);A[1,1]+=1
    reject(d,"X_mu",A)
    b=copy(d);b["predictor"]="bernoulli"
    b["x"]=repeat([0.,1.],6);b["X_mu"]=hcat(b["x"],ones(12))
    @test prepare(b).model.predictor===:bernoulli
    for value in (-1.,0.5,2.,1+eps(),1+inv(BigFloat(2)^100))
        bad=copy(b);bad["x"]=Any[b["x"]...];bad["x"][1]=value
        bad["X_mu"]=copy(b["X_mu"]);bad["X_mu"][1,1]=Float64(value)
        @test_throws ArgumentError prepare(bad)
    end
end

@testset "two-predictor and finite schema contracts" begin
    rng=Random.Xoshiro(110102)
    t=two_payload(rng);f=finite_payload(rng)
    tp=prepare(t);fp=prepare(f)
    @test tp.permutation[1:3]==[3,1,2]
    @test tp.variable==["mass","height"]
    @test tp.model.observed_x[2]==t["observed_x"][:,2]
    @test fp.model.levels==f["levels"]
    @test fp.model.observed_x==f["observed_x"]
    @test sort(fp.permutation)==collect(eachindex(fp.permutation))
    for d in (t,f)
        reject(d,"predictor",missing);reject(d,"predictor","bernoulli")
        reject(d,"options",Dict("g_tol"=>true))
        reject(d,"options",Dict("g_tol"=>huge))
        reject(d,"original_row",fill(1,12))
        reject(d,"X_sigma",fill(huge,12,1))
        reject(d,"y",fill(Inf,12))
        reject(d,"observed_y",trues(11))
        bad=copy(d);bad["schema"]=missing
        if d===t
            @test_throws ArgumentError DRModels._prepare_two_joint_bridge(bad)
        else
            @test_throws ArgumentError DRModels._prepare_finite_joint_bridge(bad)
        end
    end
    reject(t,"variable",["a","a"]);reject(t,"variable",["a","b\0c"])
    reject(t,"x",zeros(12));reject(t,"observed_x",trues(12,1))
    reject(t,"X_predictor",(ones(12,1),));reject(t,"X_predictor",(ones(12,1),ones(11,1)))
    reject(t,"predictor_names",("a",));reject(t,"predictor_names",("a",["a","b"]))
    for cols in ([1,1],[1,4],[1,0],[1],Any[true,2],[3.,1.])
        reject(t,"mu_col",cols)
    end
    for j in 1:2
        x=copy(t["x"]);x[1,j]=Inf;reject(t,"x",x)
        A=copy(t["X_mu"]);A[1,t["mu_col"][j]]+=1;reject(t,"X_mu",A)
    end
    reject(f,"variable","a\0b")
    for levels in (["a","b"],["a","b","b"],["a","b",""])
        reject(f,"levels",levels)
    end
    for value in (missing,0,4,1.5,true,Inf,-Inf,NaN,"1")
        x=Any[f["x"]...];x[1]=value;reject(f,"x",x)
    end
    reject(f,"state_layout",missing);reject(f,"state_layout","state_then_row")
    reject(f,"X_mu_state",zeros(35,3));reject(f,"X_mu_state",zeros(36,2))
    for v in (Inf,NaN,huge,missing)
        A=Matrix{Any}(f["X_mu_state"]);A[4,1]=v;reject(f,"X_mu_state",A)
    end
    A=copy(f["X_mu_state"]);A[1,1]+=1;reject(f,"X_mu_state",A)
    cuts=DRModels._joint_bridge_cutpoints
    @test cuts([-1.,log(2.),0.])≈[-1.,1.,2.]
    @test cuts([0.])==[0.]
    for raw in (Float64[],[Inf,0.],[0.,NaN],[0.,-Inf],[0.,1000.],[0.,-1000.],
                [1e20,0.],[floatmax(Float64),log(1e308)])
        @test_throws ArgumentError cuts(raw)
    end
end

@testset "conditional uncertainty status and stable quadratic forms" begin
    rng=Random.Xoshiro(110103)
    X=ones(4,1)
    y=Union{Missing,Float64}[1.7,-0.2,missing,missing]
    x=Union{Missing,Float64}[0.8,missing,1.0,missing]
    model=DRModels.prepared_joint_model(y,x,X,X,X;predictor=:gaussian)
    theta=[0.2,0.7,0.1,0.25,log(0.9)]
    R=randn(rng,5,5);V=R'R+I
    good=uncertainty(model,theta,V)
    @test all(==("ok"),good.uncertainty_status)
    @test all(isnan,good.std_error[[1,3]])
    @test good.parameter_variance[4]≈V[4,4]
    @test good.std_error[4]^2≈0.9^2+V[4,4]
    @test good.parameter_variance[2]>=0
    @test good.std_error[2]^2≈good.conditional_variance[2]+good.parameter_variance[2]
    @test V≈R'R+I
    for bad in (nothing,zeros(5),zeros(0,0),zeros(5,4),fill(NaN,5,5),fill(Inf,5,5),
                fill(missing,5,5),fill("1",5,5),fill(huge,5,5),complex.(V))
        out=uncertainty(model,theta,bad)
        @test all(==("sdreport_unavailable"),out.uncertainty_status)
        @test all(isnan,out.std_error)
        @test out.estimate==good.estimate
    end
    asym=Matrix{Float64}(I,5,5);asym[1,1]=1e25;asym[2,3]=0.25
    for bad in (-V,zeros(5,5),ones(5,5),asym)
        out=uncertainty(model,theta,bad)
        @test all(==("sdreport_non_pd_hessian"),out.uncertainty_status)
        @test all(isnan,out.std_error)
    end
    # A fixed absolute symmetry tolerance must not hide an off-diagonal
    # discrepancy much larger than the corresponding marginal variances.
    tiny=1e-20*Matrix{Float64}(I,5,5)
    tiny_good=uncertainty(model,theta,tiny)
    @test all(==("ok"),tiny_good.uncertainty_status)
    @test all(isfinite,tiny_good.std_error[[2,4]])
    @test tiny_good.parameter_variance[4]≈tiny[4,4]
    tiny_roundoff=copy(tiny);tiny_roundoff[2,1]=1e-34
    @test all(==("ok"),uncertainty(model,theta,tiny_roundoff).uncertainty_status)
    tiny_asym=copy(tiny);tiny_asym[2,1]=1e-13
    for bad in (tiny_asym,transpose(tiny_asym))
        out=uncertainty(model,theta,bad)
        @test all(==("sdreport_non_pd_hessian"),out.uncertainty_status)
        @test all(isnan,out.std_error)
        @test out.estimate==good.estimate
    end
    near=Matrix{Float64}(I,5,5);near[1,2]=near[2,1]=prevfloat(1.0)
    stable=uncertainty(model,theta,near)
    @test all(isfinite,stable.std_error[[2,4]])
    @test all(>=(0),stable.parameter_variance)
    for (status,label) in ((:hessian_unavailable,"sdreport_failed"),
                           (:hessian_not_positive_definite,"sdreport_non_pd_hessian"),
                           (:unknown,"sdreport_unavailable"))
        for se in (true,false)
            out=uncertainty(model,theta,nothing;se=se,covariance_status=status)
            @test all(==(label),out.uncertainty_status)
            @test all(isnan,out.std_error)
        end
    end
    disabled=uncertainty(model,theta,nothing;se=false)
    @test all(==("ok"),disabled.uncertainty_status)
    @test all(isnan,disabled.std_error)
    @test_throws TypeError uncertainty(model,theta,V;se=1)
    @test_throws TypeError uncertainty(model,theta,V;covariance_status="ok")
    # On a response-missing row the conditional mean is the predictor mean;
    # a large design can overflow its delta variance without affecting other rows.
    Z=copy(X);Z[4,1]=2.0
    large_model=DRModels.prepared_joint_model(y,x,X,X,Z;predictor=:gaussian)
    large=Matrix{Float64}(I,5,5);large[4,4]=floatmax(Float64)/2
    failed=uncertainty(large_model,theta,large)
    @test failed.uncertainty_status[4]=="route_conditional_se_unavailable"
    @test isnan(failed.std_error[4]) && isnan(failed.parameter_variance[4])
    @test failed.uncertainty_status[2]=="ok" && isfinite(failed.std_error[2])
    binary=DRModels.prepared_joint_model(y,[1.,missing,0.,missing],X,X,X;predictor=:bernoulli)
    b=uncertainty(binary,zeros(4),Matrix{Float64}(I,4,4))
    @test b.parameter_variance==zeros(4)
    @test b.std_error[4]≈0.5
    @test all(isnan,b.std_error[[1,3]])
end

end # module JointMissingBridgeGuardsW11A
