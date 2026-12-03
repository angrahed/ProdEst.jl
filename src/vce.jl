# Standard errors: an analytic variance clustered by firm, and a bootstrap over firms.

abstract type VarianceEstimator end

"""
    Cluster()

Analytic standard errors clustered by firm. The three steps are stacked into one set of
estimating equations, with the series terms treated as parameters, and the variance is the
sandwich for that system; the estimation error of the first step and of the exit equation is
carried into the state coefficients. Ackerberg, Chen and Hahn (2012) show that this parametric
formula is a valid variance for a semiparametric two-step estimator.

For [`BB`](@ref) the dynamic equation has the usual variance of GMM clustered by firm, with the
correction of Windmeijer (2005) under two steps, and the minimum-distance step carries it into
the coefficients of the production function.
"""
struct Cluster <: VarianceEstimator end

"""
    Bootstrap(; reps = 200, seed = 1234, threads = true)

Bootstrap standard errors, resampling firms with replacement. Replications run on all Julia
threads and give the same result for any number of threads. Firms are drawn in the order of their
identifiers, so a seed gives the same result whatever the order of the rows (as long as the
identifiers can be sorted). Every firm with a row in some step can be drawn, and every step is
repeated in each replication, for [`BB`](@ref) the minimum-distance step included.
"""
struct Bootstrap <: VarianceEstimator
    reps::Int
    seed::Int
    threads::Bool
    function Bootstrap(reps, seed, threads)
        reps >= 2 || throw(ArgumentError("reps must be at least 2"))
        return new(reps, seed, threads)
    end
end
Bootstrap(; reps::Int = 200, seed::Int = 1234, threads::Bool = true) = Bootstrap(reps, seed, threads)

# Reported coefficients: free inputs, states, translog terms, controls. The first step gives the
# free inputs' coefficients, unless the last step estimates them along with the rest.
function coefficients!(out::AbstractVector{Float64}, pb::Problem, f::Fit)
    k = pb.moments ? 0 : pb.nfree
    m = length(f.markov.β)
    out[1:k] .= view(f.θ, freecols(pb))
    out[k+1:k+m] .= f.markov.β
    out[k+m+1:end] .= view(f.θ, controlcols(pb))
    return out
end
coefficients(pb::Problem, f::Fit) = coefficients!(zeros(ncoef(pb)), pb, f)

"""
    clustervcov(pb, f) -> (V, nclusters, Ψ)

Variance of the reported coefficients: the sum over firms of the outer products of their
[`influence`](@ref), with the usual correction for the number of clusters. `Ψ` holds the
contributions scaled by that correction, so that `V = Ψ'Ψ`.
"""
function clustervcov(pb::Problem, f::Fit)
    Ψ = influence(pb, f)
    G = length(pb.firms)
    Ψ .*= sqrt(G / (G - 1))
    return Matrix(Symmetric(Ψ'Ψ)), G, Ψ
end

"""
    influence(pb, f)

Each firm's first-order contribution to the reported coefficients, one row per firm: the
derivative of the estimate with respect to that firm's weight.

The last step solves a set of equations in its coefficients β and the series coefficients `c`,
which [`lastequations`](@ref) describes. They are stacked with the normal equations of the first
step and the score of the exit equation, on which they depend through the fitted control function
and the propensity, and the stack is expanded to first order.
"""
function influence(pb::Problem, f::Fit)
    mk = f.markov
    m = size(mk.S, 2)
    K = ncoef1(pb)
    nf, nc = pb.nfree, pb.ncontrol
    objective = pb.spec.objective
    U, Uh, Ua, Ush, Uprop = lastequations(pb, f)

    # The first step, and how its coefficients move h (through the fit at t-1), a and shift.
    wcross!(f.G, nothing, pb.M, nothing, pb.in1, f.scratch)
    A1inv = psdinverse(f.G)
    mul!(f.fitted, pb.M, f.θ)
    ε = @. pb.in1 * (pb.y - f.fitted)
    Mlag = pb.M[pb.plag, :]
    TG31 = zeros(m, K)
    TG31[:, phicols(pb)] .= Uh' * view(Mlag, :, phicols(pb))
    if objective === :nls || objective === :gmmy    # a is output net of the first step's linear terms
        TG31[:, freecols(pb)] .= .-(Ua' * pb.F2)
        TG31[:, controlcols(pb)] .= .-(Ua' * pb.C2)
    elseif objective === :lp                        # a = φ(t) - s'β and shift = y - f'β_f - φ(t)
        TG31[:, freecols(pb)] .= .-(Ush' * pb.F2)
        TG31[:, controlcols(pb)] .= .-(Ush' * pb.C2)
        TG31[:, phicols(pb)] .+= (Ua .- Ush)' * view(pb.M, pb.pnow, phicols(pb))
    else                                            # :gmm, a = φ(t) - x'β
        TG31[:, phicols(pb)] .+= Ua' * view(pb.M, pb.pnow, phicols(pb))
    end
    L31 = TG31 * A1inv

    # Contributions of each row, in the order free, state, control. The last step gives the
    # states' coefficients, and the free inputs' too when it solves moment conditions.
    nfirst = pb.moments ? 0 : nf
    last = nfirst+1:nfirst+m
    nint = nfirst + m + nc
    Lz = zeros(nint, K)
    Lz[1:nfirst, :] .= view(A1inv, freecols(pb), :)
    Lz[last, :] .= L31
    Lz[nfirst+m+1:end, :] .= view(A1inv, controlcols(pb), :)
    Ψ = zeros(pb.panel.nfirms, nint)
    addbyfirm!(Ψ, 1:nint, (pb.M * Lz') .* ε, pb.firmz)
    if pb.attrition
        ksel = nselection(pb)
        link = pb.spec.link
        bw = f.binary
        X = view(pb.M, :, 1:ksel)
        likelihood!(bw, f.γ, X, pb.exits, pb.insel, link)
        wcross!(bw.H, nothing, X, nothing, bw.curv, f.scratch)
        dens = [pdf(link, bw.η[q]) for q in pb.plag]
        L32 = (Uprop' * (dens .* view(Mlag, :, 1:ksel))) * psdinverse(bw.H)
        addbyfirm!(Ψ, last, (X * L32') .* bw.score, pb.firmz)
    end
    addbyfirm!(Ψ, last, U, pb.firm2)
    return Ψ
end

"""
    lastequations(pb, f) -> (U, Uh, Ua, Ush, UP)

The equations that define the last step, expanded at the solution.

Write `e = r + shift` and `r = a - B'c`, with `B` the series in lagged productivity `h` and the
propensity `P`. The series coefficients `c` solve `ΣBr = 0` for each β. Under least squares β
minimises `Σe²`; with `Γ = ∂c/∂β'` and `t = ∂e/∂β`, the derivative that lets `c` move, the
solution satisfies

    Σ e t = 0,    Σ B r = 0,    Σ (B t_j - s_lag,j B_h r) = 0  for each j,

in the unknowns (β, c, Γ). When the residual is orthogonal to `B` (`objective = :nls`) the third
set drops out and the first two are the first-order conditions of non-linear least squares.
Under moment conditions there is one instrument `z` for each coefficient and the solution
satisfies

    Σ e z = 0,    Σ B r = 0,

in the unknowns (β, c).

With `T` the rows for β of minus the inverse Jacobian of these equations, the function returns,
for every pair of rows, `T` times its contribution to the equations (`U`) and `T` times the
derivative of that contribution in `h`, `a`, `shift` and `P`.
"""
function lastequations(pb::Problem, f::Fit)
    mk = f.markov
    bs = mk.basis
    n2, m = size(mk.S)
    p = length(bs)
    attrition = pb.attrition

    # The last step at the solution, unweighted: B, B_h, c, Γ, r, e, ∂g/∂h, and t in mk.J.
    weights!(f, pb, nothing)
    instruments!(mk)
    evaluate!(mk, mk.β; jacobian = true)
    B, Bh, c, Γ, r, e, gh, t = mk.B, mk.Bh, mk.c, mk.GT, mk.r, mk.e, mk.gh, mk.J
    S, Sl, UP, VP = mk.S, mk.Slag, mk.UP, mk.VP
    Bhh, BP, BhP = zeros(n2, p), zeros(n2, attrition ? p : 0), zeros(n2, attrition ? p : 0)
    @inbounds for k in 1:p
        a, b = bs.a[k], bs.b[k]
        if b >= 2
            scale = b * (b - 1) / mk.σh^2
            for i in 1:n2
                Bhh[i, k] = scale * VP[i, a+1] * UP[i, b-1]
            end
        end
        if attrition && a >= 1
            sP, shP = a / mk.σP, a * b / (mk.σP * mk.σh)
            for i in 1:n2
                BP[i, k] = sP * VP[i, a] * UP[i, b+1]
                BhP[i, k] = b >= 1 ? shP * VP[i, a] * UP[i, b] : 0.0
            end
        end
    end
    ic = m+1:m+p
    BtB = B'B
    # The equations for c, which both criteria share: ∂(Br)/∂β' and ∂(Br)/∂c'.
    E1β = .-(Bh' * (r .* Sl)) .+ B' * (gh .* Sl) .- B'S
    gP = attrition ? BP * c : zeros(0)

    if pb.moments
        Z = mk.Z
        G = zeros(m + p, m + p)
        G[1:m, 1:m] .= Z' * (Sl .* gh .- S)             # ∂(ze)/∂β' with c held fixed
        G[1:m, ic] .= .-(Z'B)
        G[ic, 1:m] .= E1β
        G[ic, ic] .= .-BtB
        T = -(scaledinverse(G)[1:m, :])
        T3, T1 = T[:, 1:m], T[:, ic]
        ZT3, BT1 = Z * T3', B * T1'
        U = e .* ZT3 .+ r .* BT1
        Uh = r .* (Bh * T1') .- gh .* (ZT3 .+ BT1)
        Ua = ZT3 .+ BT1
        Ush = ZT3
        Uprop = attrition ? r .* (BP * T1') .- gP .* (ZT3 .+ BT1) : zeros(n2, 0)
        return U, Uh, Ua, Ush, Uprop
    end

    ghh = Bhh * c
    th = Sl .* ghh .- Bh * Γ                        # ∂t/∂h
    E3h = e .* th .- gh .* t                        # ∂(e t)/∂h
    dim = m + p + p * m
    iΓ(j) = m+p+(j-1)*p+1:m+p+j*p
    G = zeros(dim, dim)
    G[1:m, 1:m] .= .-(E3h'Sl) .- t'S
    G[1:m, ic] .= .-(t'B) .+ (e .* Sl)'Bh
    G[ic, 1:m] .= E1β
    G[ic, ic] .= .-BtB
    Be = B'e
    for j in 1:m
        slj = view(Sl, :, j)
        G[j, iΓ(j)] .= .-Be
        G[iΓ(j), 1:m] .= Bhh' * (slj .* r .* Sl) .- Bh' * (slj .* gh .* Sl) .- Bh' * (view(t, :, j) .* Sl) .-
                         B' * (view(th, :, j) .* Sl) .+ Bh' * (slj .* S)
        cross = (slj .* Bh)'B
        G[iΓ(j), ic] .= cross .+ cross'
        G[iΓ(j), iΓ(j)] .= .-BtB
    end
    T = -(scaledinverse(G)[1:m, :])
    T3, T1 = T[:, 1:m], T[:, ic]
    BT1, BhT1 = B * T1', Bh * T1'
    U = (e .* t) * T3' .+ r .* BT1
    Uh = E3h * T3' .+ r .* BhT1 .- gh .* BT1
    Ua = t * T3' .+ BT1
    Ush = t * T3'
    Uprop = zeros(n2, attrition ? m : 0)
    if attrition
        ghP = BhP * c
        tP = Sl .* ghP .- BP * Γ
        Uprop .= (e .* tP .- gP .* t) * T3' .+ r .* (BP * T1') .- gP .* BT1
    end
    for j in 1:m
        T2 = T[:, iΓ(j)]
        slj, tj = view(Sl, :, j), view(t, :, j)
        BT2, BhT2, BhhT2 = B * T2', Bh * T2', Bhh * T2'
        U .+= tj .* BT2 .- (slj .* r) .* BhT2
        Uh .+= tj .* BhT2 .+ view(th, :, j) .* BT2 .- slj .* (r .* BhhT2 .- gh .* BhT2)
        Ua .-= slj .* BhT2
        if attrition
            Uprop .+= tj .* (BP * T2') .+ view(tP, :, j) .* BT2 .- slj .* (r .* (BhP * T2') .- gP .* BhT2)
        end
    end
    return U, Uh, Ua, Ush, Uprop
end

function addbyfirm!(Ψ::Matrix{Float64}, cols, contributions::Matrix{Float64}, firm::Vector{Int})
    @inbounds for (k, j) in enumerate(cols), i in axes(contributions, 1)
        Ψ[firm[i], j] += contributions[i, k]
    end
    return Ψ
end

"""
    bootstrap(replicate!, state, firms, nfirms, ncoef, vce) -> (V, draws, failed)

Draw `firms` with replacement `vce.reps` times. In each replication `counts` holds the number of
times each of the panel's `nfirms` firms was drawn, and `replicate!(out, s, counts)` fills `out`
with the `ncoef` estimates, leaving it untouched when the fit fails; `s = state()` is whatever a
task needs of its own. Returns the variance of the replications that succeeded, every draw and
the number that failed. No data are copied.
"""
function bootstrap(replicate!, state, firms::Vector{Int}, nfirms::Int, ncoef::Int, vce::Bootstrap)
    R = vce.reps
    G = length(firms)
    seeds = rand(Xoshiro(vce.seed), UInt64, R)
    draws = fill(NaN, ncoef, R)
    ntasks = vce.threads ? min(Threads.nthreads(), R) : 1
    chunks = [b:ntasks:R for b in 1:ntasks]
    blasthreads = BLAS.get_num_threads()
    ntasks > 1 && BLAS.set_num_threads(1)
    try
        @sync for chunk in chunks
            Threads.@spawn begin
                s = state()
                counts = zeros(nfirms)
                for b in chunk
                    rng = Xoshiro(seeds[b])
                    fill!(counts, 0.0)
                    for _ in 1:G
                        counts[firms[rand(rng, 1:G)]] += 1.0
                    end
                    replicate!(view(draws, :, b), s, counts)
                end
            end
        end
    finally
        BLAS.set_num_threads(blasthreads)
    end
    good = [b for b in 1:R if all(isfinite, view(draws, :, b))]
    length(good) >= 2 || error("the bootstrap produced fewer than two usable replications")
    kept = draws[:, good]
    centred = kept .- sum(kept; dims = 2) ./ length(good)
    V = Symmetric(centred * centred') / (length(good) - 1)
    return Matrix(V), draws, R - length(good)
end

"""
    bootstrapvcov(pb, f, vce) -> (V, nclusters, draws, failed)

Each replication refits the three steps with the firms' counts as weights, starting from the
estimate `f`.
"""
function bootstrapvcov(pb::Problem, f::Fit, vce::Bootstrap)
    V, draws, failed = bootstrap(() -> Fit(pb), pb.firms, pb.panel.nfirms, ncoef(pb), vce) do out, fit, counts
        estimate!(fit, pb, counts, f) === estimated && coefficients!(out, pb, fit)
    end
    return V, length(pb.firms), draws, failed
end
