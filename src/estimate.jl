# The estimation sample and one fit of the three steps, shared by the proxy-variable estimators.

"""
The estimation sample. `M` holds, for every row with the proxy, states and controls observed,
the columns `[1, polynomial, controls, free]`; its leading columns are the design of the exit
equation. The last step runs over pairs of consecutive rows of a firm, and estimates the
coefficients on the columns of `S2`: the states, preceded by the free inputs when the criterion is
a set of moment conditions (`moments`) and followed by the squares and products of the inputs
under a translog form. Under moment conditions the free inputs are part of the polynomial, `M` has
no separate columns for them, and `Zinst` holds the instruments.
"""
struct Problem
    spec::Spec
    panel::Panel
    moments::Bool
    nfree::Int
    nstate::Int
    nterm::Int                      # squares and products of the inputs, under a translog form
    ncontrol::Int
    npoly::Int
    attrition::Bool
    zrows::Vector{Int}              # panel positions of the rows of M
    M::Matrix{Float64}
    y::Vector{Float64}
    Sz::Matrix{Float64}             # the variables of the last step, for the rows of M
    in1::Vector{Float64}            # 1 for rows in the first step
    firmz::Vector{Int}
    insel::Vector{Float64}          # 1 for rows in the exit equation
    exits::Vector{Float64}
    y2::Vector{Float64}
    F2::Matrix{Float64}             # free inputs whose coefficients come from the first step
    C2::Matrix{Float64}
    S2::Matrix{Float64}
    S2lag::Matrix{Float64}
    Zinst::Matrix{Float64}
    plag::Vector{Int}               # row of M at t-1
    pnow::Vector{Int}               # row of M at t, 0 when the proxy is missing there
    firm2::Vector{Int}
    start::Vector{Float64}          # OLS coefficients on the variables of the last step
    startcd::Vector{Float64}        # the same from a regression without the translog terms
    firms::Vector{Int}              # firms with weight in some step: see `weightedfirms`
    Y::Vector{Float64}              # all panel rows, for the productivity series
    F::Matrix{Float64}
    S::Matrix{Float64}
    T::Matrix{Float64}              # translog terms
    C::Matrix{Float64}
end

# Squares and products of the columns of X, in the order (1,1), (1,2), ..., (1,k), (2,2), ...
function products(X::Matrix{Float64})
    n, k = size(X)
    out = Matrix{Float64}(undef, n, k * (k + 1) ÷ 2)
    c = 0
    for i in 1:k, j in i:k
        c += 1
        @views @. out[:, c] = X[:, i] * X[:, j]
    end
    return out
end

productnames(names) = [i == j ? "$(names[i])^2" : "$(names[i])*$(names[j])" for i in eachindex(names) for j in i:lastindex(names)]

# Column of `products` that holds the product of columns i and j of k.
function productindex(i::Int, j::Int, k::Int)
    i, j = minmax(i, j)
    return (i - 1) * k - (i - 1) * (i - 2) ÷ 2 + (j - i + 1)
end

rowsfinite(A::Matrix{Float64}, i::Int) = all(isfinite, view(A, i, :))

# 1 when the row is the firm's last among `mask` rows and falls before their final period.
# Rows of the final period cannot show survival: with `censor` they are left undetermined (NaN),
# otherwise they count as survivals, as in Stata's prodest.
function lastrow(panel::Panel, mask::AbstractVector{Bool}; censor::Bool)
    n = length(panel)
    out = fill(NaN, n)
    any(mask) || return out
    final = maximum(panel.time[i] for i in 1:n if mask[i])
    seen = falses(panel.nfirms)
    @inbounds for i in n:-1:1
        mask[i] || continue
        if panel.time[i] < final
            out[i] = seen[panel.firm[i]] ? 0.0 : 1.0
        elseif !censor
            out[i] = 0.0
        end
        seen[panel.firm[i]] = true
    end
    return out
end

function Problem(spec::Spec, @nospecialize(cols), output::Symbol, free::Vector{Symbol}, state::Vector{Symbol},
                 proxy::Vector{Symbol}, id::Symbol, time::Symbol, exit::Union{Nothing,Symbol}, controls::Vector{Symbol})
    isempty(free) && throw(ArgumentError("at least one free input is required"))
    isempty(state) && throw(ArgumentError("at least one state variable is required"))
    isempty(proxy) && throw(ArgumentError("a proxy variable is required"))
    # A proxy that is also a free input has a coefficient of its own: a gross-output function.
    gmm = usesmoments(spec)
    inputs = intersect(proxy, free)
    isempty(inputs) || gmm ||
        throw(ArgumentError("the proxy :$(inputs[1]) is also a free input; a proxy with a coefficient of its own needs ACF"))
    allunique(vcat(output, free, state, setdiff(proxy, free), controls)) && allunique(proxy) ||
        throw(ArgumentError("output, free, state, proxy and controls must name different columns; " *
                            "only a proxy may be named twice, as a free input of ACF"))
    proxy = setdiff(proxy, free)                    # the free inputs enter the polynomial once
    for name in (id, time)
        name in Tables.columnnames(cols) || throw(ArgumentError("the table has no column :$name"))
    end
    panel = Panel(Tables.getcolumn(cols, id), Tables.getcolumn(cols, time))
    n = length(panel)
    nf, ns, nc = length(free), length(state), length(controls)
    Y = numeric(cols, output, panel)
    F = reduce(hcat, [numeric(cols, v, panel) for v in free]; init = zeros(n, 0))
    S = reduce(hcat, [numeric(cols, v, panel) for v in state]; init = zeros(n, 0))
    C = reduce(hcat, [numeric(cols, v, panel) for v in controls]; init = zeros(n, 0))
    X = reduce(hcat, [numeric(cols, v, panel) for v in proxy]; init = zeros(n, 0))

    okz = [rowsfinite(X, i) && rowsfinite(S, i) && rowsfinite(C, i) && (!gmm || rowsfinite(F, i)) for i in 1:n]
    ok1 = [okz[i] && isfinite(Y[i]) && rowsfinite(F, i) &&
           (!spec.lagfirst || (panel.lag[i] > 0 && okz[panel.lag[i]])) for i in 1:n]
    okr = [isfinite(Y[i]) && rowsfinite(F, i) && rowsfinite(S, i) && rowsfinite(C, i) &&
           (!spec.restrict || ok1[i]) for i in 1:n]
    zrows = findall(okz)
    nz = length(zrows)
    posz = zeros(Int, n)
    posz[zrows] = 1:nz

    # The polynomial in standardised variables spans the same space and is better conditioned.
    Z = gmm ? hcat(S[zrows, :], X[zrows, :], F[zrows, :]) : hcat(S[zrows, :], X[zrows, :])
    for j in axes(Z, 2)
        lo, hi = extrema(view(Z, :, j); init = (Inf, -Inf))
        hi - lo > 1e-12 * max(abs(hi), abs(lo), 1.0) ||
            throw(ArgumentError(":$(vcat(state, proxy, free)[j]) does not vary in the estimation sample"))
        μ, σ = moments(view(Z, :, j))
        @. Z[:, j] = (Z[:, j] - μ) / σ
    end
    monos = monomials(size(Z, 2), spec.degree)
    np = length(monos)
    nf1 = gmm ? 0 : nf                          # free inputs with a coefficient of their own in the first step
    K = 1 + np + nc + nf1
    M = Matrix{Float64}(undef, nz, K)
    M[:, 1] .= 1.0
    polynomial!(M, 1, Z, monos)
    M[:, 2+np:1+np+nc] .= view(C, zrows, :)
    in1 = Float64[ok1[i] for i in zrows]
    for j in 1:nf1, (q, i) in enumerate(zrows)      # free inputs missing outside the first step: weight zero there
        M[q, 1+np+nc+j] = ok1[i] ? F[i, j] : 0.0
    end
    y = Float64[ok1[i] ? Y[i] : 0.0 for i in zrows]
    n1 = count(ok1)
    n1 > K || throw(ArgumentError("the first step has $n1 complete rows for $K coefficients"))

    # Exit equation, indexed by the row whose state explains exit.
    attrition = something(spec.attrition, exit !== nothing)
    insel, exits = zeros(nz), zeros(nz)
    selected = falses(n)                            # rows t-1 with a propensity
    if attrition
        indicator = if exit !== nothing
            numeric(cols, exit, panel)
        elseif spec.timing === :current
            lastrow(panel, trues(n); censor = true)
        else
            lastrow(panel, ok1; censor = false)
        end
        all(v -> isnan(v) || v == 0 || v == 1, indicator) ||
            throw(ArgumentError("the exit variable must be 0, 1 or missing"))
        if spec.timing === :current
            # Survival beyond the panel is not observed, so its final period is left out.
            final = maximum(panel.time)
            for (q, i) in enumerate(zrows)
                (isfinite(indicator[i]) && panel.time[i] < final) || continue
                insel[q], exits[q] = 1.0, indicator[i]
            end
            selected .= okz                         # the fitted propensity exists wherever the state does
        else
            for r in 1:n
                l = panel.lag[r]
                (l > 0 && okz[l] && isfinite(indicator[r]) && (!spec.restrict || ok1[r])) || continue
                insel[posz[l]], exits[posz[l]], selected[l] = 1.0, indicator[r], true
            end
        end
        nsel = Int(sum(insel))
        nexit = Int(sum(exits))
        0 < nexit < nsel || throw(ArgumentError("the exit equation needs both exits and survivals; " *
                                                "it has $nexit exits among $nsel rows"))
    end

    # With `lagfirst` the earlier row of a pair need not be in the first step: it only needs a fit.
    earlier = spec.lagfirst ? okz : ok1
    pairs = [r for r in 1:n if panel.lag[r] > 0 && earlier[panel.lag[r]] && okr[r] &&
                               (!attrition || selected[panel.lag[r]])]
    n2 = length(pairs)
    # The variables whose coefficients the last step estimates.
    T = spec.translog ? products(hcat(F, S)) : zeros(n, 0)
    last = gmm ? hcat(F, S, T) : S
    nlast = size(last, 2)
    p2 = length(MarkovBasis(spec.markov_degree, attrition))
    n2 > nlast + p2 || throw(ArgumentError("the last step has $n2 pairs of consecutive rows for $(nlast + p2) coefficients"))
    lags = panel.lag[pairs]
    # The series of the last step holds a constant. A variable that is a linear combination of the
    # others and the constant therefore leaves the criterion flat along a line of coefficients, at
    # an arbitrary point of which the search would stop.
    inputs = String.(vcat(free, state))
    lastnames = gmm ? vcat(inputs, spec.translog ? productnames(inputs) : String[]) : String.(state)
    j = dependent(last[pairs, :], last[lags, :])
    j == 0 || throw(ArgumentError("$(lastnames[j]) is a linear combination of the other $(gmm ? "inputs" : "states") and " *
                                  "the constant, so its coefficient is not identified"))
    # Moment conditions: the innovation is uncorrelated with the lagged free inputs and the states,
    # and under a translog form with their squares and products.
    Zinst = zeros(n2, 0)
    if gmm
        Zinst = hcat(F[lags, :], S[pairs, :])
        znames = vcat(String.(free) .* "(t-1)", String.(state))
        if spec.translog && spec.instruments === :products
            Zinst, znames = hcat(Zinst, products(Zinst)), vcat(znames, productnames(znames))
        elseif spec.translog                    # as Stata's prodest: l(t-1)², l(t-1)²·k(t), k(t-1)²
            nf == 1 && ns == 1 ||
                throw(ArgumentError("instruments = :prodest is defined for one free input and one state"))
            Zinst = hcat(Zinst, F[lags, 1] .^ 2, F[lags, 1] .^ 2 .* S[pairs, 1], S[lags, 1] .^ 2)
            znames = vcat(znames, "$(znames[1])^2", "$(znames[1])^2*$(znames[2])", "$(state[1])(t-1)^2")
        end
        # The innovation has mean zero by construction, so such an instrument repeats a moment condition.
        j = dependent(Zinst)
        j == 0 || throw(ArgumentError("the instrument $(znames[j]) is a linear combination of the other instruments and " *
                                      "the constant, so the moment conditions do not identify the coefficients"))
    end

    # Starting values: OLS of output on the inputs.
    ols(W) = cholesky!(Symmetric(W'W + 1e-10I)) \ (W'Y[ok1])
    b = ols(hcat(ones(n1), F[ok1, :], S[ok1, :], T[ok1, :], C[ok1, :]))
    start = gmm ? b[2:1+nlast] : b[2+nf:1+nf+ns]
    startcd = spec.translog ? ols(hcat(ones(n1), F[ok1, :], S[ok1, :], C[ok1, :]))[2:1+nf+ns] : start
    isempty(spec.start) || length(spec.start) == nlast ||
        throw(ArgumentError("start needs $nlast coefficients: the free inputs, the states, then any translog terms"))

    firmz, firm2 = panel.firm[zrows], panel.firm[pairs]
    firms = weightedfirms(panel.nfirms, firmz, in1, insel, firm2)
    return Problem(spec, panel, gmm, nf, ns, size(T, 2), nc, np, attrition, zrows, M, y, last[zrows, :], in1,
                   firmz, insel, exits, Y[pairs], gmm ? zeros(n2, 0) : F[pairs, :], C[pairs, :],
                   last[pairs, :], last[lags, :], Zinst, posz[lags], posz[pairs], firm2, start, startcd,
                   firms, Y, F, S, T, C)
end

"""
    dependent(X...) -> Int

A column that is a linear combination of the other columns and the constant in every one of the
matrices `X`, which share their columns; 0 when there is none.
"""
function dependent(X::Matrix{Float64}...)
    k = size(X[1], 2)
    k == 0 && return 0
    G = zeros(k, k)
    for x in X
        centred = x .- sum(x; dims = 1) ./ size(x, 1)
        mul!(G, centred', centred, 1.0, 1.0)
    end
    F = psdfactor!(G, zeros(k))
    return F.rank == k ? 0 : F.piv[F.rank+1]
end

"""
    weightedfirms(nfirms, firmz, in1, insel, firm2)

The firms that have weight in some step, in the order of their codes: those with a row in the
first step or in the exit equation (`in1` and `insel`, over the rows of `M`, whose firms are
`firmz`) or in a pair of the last step (whose firms are `firm2`). [`weights!`](@ref) reads the
same arrays, so these are the firms a bootstrap replication can count, and the bootstrap draws
from all of them and from no other.
"""
function weightedfirms(nfirms::Int, firmz::Vector{Int}, in1::Vector{Float64}, insel::Vector{Float64}, firm2::Vector{Int})
    reached = falses(nfirms)
    @inbounds for i in eachindex(firmz)
        (in1[i] > 0 || insel[i] > 0) && (reached[firmz[i]] = true)
    end
    reached[firm2] .= true
    return findall(reached)
end

ncoef1(pb::Problem) = size(pb.M, 2)
# Reported coefficients: the free inputs, the states, any translog terms, the controls.
ncoef(pb::Problem) = pb.nfree + pb.nstate + pb.nterm + pb.ncontrol
nselection(pb::Problem) = 1 + pb.npoly + pb.ncontrol
freecols(pb::Problem) = (2+pb.npoly+pb.ncontrol):ncoef1(pb)
controlcols(pb::Problem) = (2+pb.npoly):(1+pb.npoly+pb.ncontrol)
phicols(pb::Problem) = 1:(1+pb.npoly)

# Above about twice this many rows, the probit start and the exploratory searches of the last
# step use every k-th firm; the estimate itself always uses the full sample.
const EXPLORE = 20_000

"""
How a fit ended. [`estimate!`](@ref) returns it and records it in the [`Fit`](@ref);
[`failure`](@ref) turns every outcome but `estimated` into the error that `prodest` throws.
"""
@enum Outcome begin
    unestimated             # no fit has been run
    estimated               # every step converged
    exit_unconverged        # the probit or logit of the exit equation did not settle
    instruments_collinear   # an instrument of the moment conditions depends on the others
    search_unconverged      # the search over the coefficients of the last step did not settle
end

"The error that reports a fit which ended in `outcome`."
function failure(outcome::Outcome)
    outcome === exit_unconverged &&
        return ErrorException("the exit equation did not converge; exit may be perfectly predicted")
    outcome === instruments_collinear &&
        return ArgumentError("the instruments of the moment conditions are collinear, so they do not identify the coefficients")
    outcome === search_unconverged &&
        return ErrorException("the search over the coefficients of the last step did not converge")
    return ErrorException("the model was not estimated")
end

"Coefficients and buffers of one fit; each bootstrap thread owns one."
mutable struct Fit
    const θ::Vector{Float64}        # first step: [constant, polynomial, controls, free]
    const γ::Vector{Float64}        # exit equation
    const markov::Markov
    const G::Matrix{Float64}
    const b::Vector{Float64}
    const d::Vector{Float64}
    const scratch::Scratch
    const binary::BinaryWork
    const w1::Vector{Float64}
    const wsel::Vector{Float64}
    const φ::Vector{Float64}        # constant plus polynomial, for every row of M
    const fitted::Vector{Float64}
    const dep::Vector{Float64}
    const P::Vector{Float64}
    const roots::Vector{Vector{Float64}}        # roots of the moment conditions found by the search
    const responses::Vector{Vector{Float64}}    # at each, the correlation of the innovation with each free input
    Q::Float64
    outcome::Outcome
    chosen::Int                                 # the root reported; 0 when the last step is least squares or has no root
end

function Fit(pb::Problem)
    nz, K = size(pb.M)
    ksel = nselection(pb)
    n2 = length(pb.y2)
    markov = Markov(MarkovBasis(pb.spec.markov_degree, pb.attrition), pb.S2, pb.S2lag, pb.Zinst)
    return Fit(zeros(K), zeros(ksel), markov, zeros(K, K), zeros(K), zeros(K), Scratch(K),
               BinaryWork(nz, ksel), zeros(nz), zeros(nz), zeros(nz), zeros(nz), zeros(n2), zeros(n2),
               Vector{Float64}[], Vector{Float64}[], NaN, unestimated, 0)
end


"""
    weights!(f, pb, counts)

Give every row its firm's weight in the steps it enters: the first step and the exit equation
over the rows of `M`, the last step over the pairs. `counts` holds the weight of each firm, and is
`nothing` for the sample itself, where every firm counts once. No other code sets these weights,
and [`weightedfirms`](@ref) lists the firms they can reach.
"""
function weights!(f::Fit, pb::Problem, counts::Union{Nothing,Vector{Float64}})
    sw = f.markov.sw
    @inbounds for i in eachindex(f.w1)
        c = weight(counts, pb.firmz[i])
        f.w1[i] = pb.in1[i] * c
        f.wsel[i] = pb.insel[i] * c
    end
    @inbounds for r in eachindex(sw)
        sw[r] = sqrt(weight(counts, pb.firm2[r]))
    end
    return f
end

"""
    estimate!(f, pb, counts, warm) -> Outcome

Fit all three steps. `counts` gives each firm's weight (`nothing` for the sample itself); `warm`
is an earlier fit whose solution and scaling are reused, as in the bootstrap. Returns the
[`Outcome`](@ref), which is `estimated` when every step converged and otherwise names the step
that failed; `f.outcome` holds it too.
"""
function estimate!(f::Fit, pb::Problem, counts::Union{Nothing,Vector{Float64}}, warm::Union{Nothing,Fit})
    f.outcome = steps!(f, pb, counts, warm)
    return f.outcome
end

function steps!(f::Fit, pb::Problem, counts::Union{Nothing,Vector{Float64}}, warm::Union{Nothing,Fit})
    spec, mk = pb.spec, f.markov
    weights!(f, pb, counts)

    # First step: output on the free inputs, the controls and the polynomial.
    wcross!(f.G, f.b, pb.M, pb.y, f.w1, f.scratch)
    F = psdfactor!(f.G, f.d)
    psdsolve!(f.θ, F, f.d, f.b)
    cols = phicols(pb)
    mul!(f.φ, view(pb.M, :, cols), view(f.θ, cols))

    # Exit equation.
    if pb.attrition
        ksel = nselection(pb)
        X = view(pb.M, :, 1:ksel)
        if warm === nothing
            fill!(f.γ, 0.0)
            p = clamp(dot(f.wsel, pb.exits) / sum(f.wsel), 1e-6, 1 - 1e-6)
            f.γ[1] = spec.link === :probit ? norminvcdf(p) : logit(p)
            stride = length(f.wsel) ÷ EXPLORE
            if stride > 1                       # a subsample of firms gives a start near the solution
                @inbounds for i in eachindex(f.wsel)
                    f.fitted[i] = pb.firmz[i] % stride == 0 ? f.wsel[i] : 0.0
                end
                saved = copy(f.γ)
                fitbinary!(f.γ, X, pb.exits, f.fitted, spec.link, f.binary, f.scratch; tol = 1e-4) || copyto!(f.γ, saved)
            end
        else
            copyto!(f.γ, warm.γ)
        end
        # A replication stops at a looser tolerance: the step it ends on is taken, and what is left
        # after it is smaller than the step by orders of magnitude.
        tol = warm === nothing ? 1e-8 : 1e-6
        fitbinary!(f.γ, X, pb.exits, f.wsel, spec.link, f.binary, f.scratch; tol) || return exit_unconverged
        @inbounds for r in eachindex(f.P)
            f.P[r] = cdf(spec.link, f.binary.η[pb.plag[r]])
        end
    end

    # Last step: what is left of output once the free inputs and controls are taken out.
    βf, βc = view(f.θ, freecols(pb)), view(f.θ, controlcols(pb))
    mul!(f.dep, pb.F2, βf)
    pb.ncontrol > 0 && mul!(f.dep, pb.C2, βc, 1.0, 1.0)
    @. f.dep = pb.y2 - f.dep
    @inbounds for r in eachindex(f.dep)
        mk.φlag[r] = f.φ[pb.plag[r]]
    end
    objective = spec.objective
    if objective === :nls || objective === :gmmy    # the residual is measured on output
        copyto!(mk.base, f.dep)
    else                                            # on the fitted control function at t
        @inbounds for r in eachindex(f.dep)
            mk.base[r] = f.φ[pb.pnow[r]]
            mk.shift[r] = objective === :lp ? f.dep[r] - mk.base[r] : 0.0
        end
    end
    instruments!(mk) || return instruments_collinear
    P = pb.attrition ? f.P : nothing
    if warm === nothing
        standardise!(mk, pb.start, P)
        propensity!(mk, P)
        stride = length(f.dep) ÷ EXPLORE
        # explore on the full problem when the instruments are dependent on the subsample
        explorer = stride > 1 ? something(subsample(mk, findall(r -> pb.firm2[r] % stride == 0, eachindex(f.dep))), mk) : mk
        f.Q, converged = pb.moments ? findroots!(f, pb, explorer) : multistart!(mk, pb.start, explorer)
    else
        mk.μh, mk.σh, mk.μP, mk.σP = warm.markov.μh, warm.markov.σh, warm.markov.μP, warm.markov.σP
        copyto!(mk.curvature, warm.markov.curvature)
        propensity!(mk, P)
        f.Q, converged = search!(mk, warm.markov.β; xtol = 1e-8)
    end
    return converged ? estimated : search_unconverged
end

# Relative size of the criterion below which the moment conditions count as solved.
const ROOT = 1e-12

# Where the search for roots begins: multiples of the OLS coefficients on the free inputs and on
# the states. OLS tends to overstate the first and understate the second.
const STARTS = ((1.0, 1.0), (0.5, 1.0), (0.5, 2.0), (0.75, 1.5), (0.25, 3.0), (0.0, 0.0), (1.5, 0.5))

near(a, b, tol) = maximum(abs, a .- b) <= tol * (1 + maximum(abs, b))

# Loose searches on `mk` from each of `starts`: the distinct points where the criterion is near
# zero, added to `found`, and for each the response of the free inputs to the innovation.
function explore!(found::Vector{Vector{Float64}}, responses::Vector{Vector{Float64}}, mk::Markov, starts, nfree::Int)
    for β0 in starts
        fill!(mk.curvature, 0.0)
        Q, ok = search!(mk, β0; xtol = 1e-5, maxiter = 60)
        (ok && Q <= 1e-6 * mk.scale) || continue
        any(x -> near(x, mk.β, 1e-3), found) && continue
        push!(found, copy(mk.β)); push!(responses, response(mk, nfree))
    end
    return found
end

"""
    nearroots(mk, ols, nf, nx)

The points near which the Cobb–Douglas moment conditions of `mk` hold, from loose searches that
start at multiples of the OLS coefficients `ols`.

When none of them passes the sign rule, the search goes on from two further sets of starts. With
several free inputs, each root found tends to take the shock to one input for productivity and
to be about right on the coefficients of the others, so the first set takes each free input's
coefficient from the root at which that input responds most to the innovation. OLS can also put
a state's coefficient below zero, as it does for capital when materials are an input, and
multiples of it then never reach the positive values where the root lies; the second set turns
those coefficients positive.
"""
function nearroots(mk::Markov, ols::Vector{Float64}, nf::Int, nx::Int)
    found, responses = Vector{Float64}[], Vector{Float64}[]
    explore!(found, responses, mk, multiples(ols, nf, nx), nf)
    any(r -> all(>=(0), r), responses) && return found
    more = Vector{Float64}[]
    states = Vector{Float64}[abs.(ols[nf+1:nx]), ols[nf+1:nx], zeros(nx - nf)]
    append!(states, [x[nf+1:nx] for x in found])
    if nf > 1 && !isempty(found)
        free = [found[argmax([r[j] for r in responses])][j] for j in 1:nf]
        append!(more, [vcat(free, s) for s in states])
    end
    if any(<(0), view(ols, nf+1:nx))
        positive = vcat(ols[1:nf], abs.(ols[nf+1:nx]))
        append!(more, multiples(positive, nf, nx))
    end
    return explore!(found, responses, mk, more, nf)
end

# `STARTS` applied to OLS coefficients `b`, whose first `nf` belong to the free inputs.
function multiples(b::Vector{Float64}, nf::Int, nx::Int)
    return map(collect(STARTS)) do (a, c)
        β0 = copy(b)
        β0[1:nf] .*= a
        β0[nf+1:nx] .*= c
        β0
    end
end

"""
    findroots!(f, pb, explorer) -> (Q, converged)

Solve the moment conditions of the last step. They can hold at several points, so the search
starts from each of `STARTS` and, where those lead to no root that passes the sign rule, from the
further points of [`nearroots`](@ref) (on `explorer`, the problem or a subsample of it), polishes
every distinct solution on the full problem, and records those that are roots in `f.roots`. Under
a translog form it also starts from each root of the Cobb–Douglas conditions, with the added
terms at zero. The root reported is the one closest to OLS among those where no free input is
negatively correlated with the innovation in productivity; without such a root, the closest of
all. Distance is the standard deviation of the difference in the inputs' contribution to output,
x'(β - β_OLS). With `spec.start` there is one search, from that point.
"""
function findroots!(f::Fit, pb::Problem, explorer::Markov)
    mk = f.markov
    nf, nx = pb.nfree, pb.nfree + pb.nstate
    empty!(f.roots); empty!(f.responses)
    f.chosen = 0
    if !isempty(pb.spec.start)
        fill!(mk.curvature, 0.0)
        Q, ok = search!(mk, pb.spec.start)
        if ok && Q <= ROOT * mk.scale
            push!(f.roots, copy(mk.β)); push!(f.responses, response(mk, nf))
            f.chosen = 1
        end
        return Q, ok
    end
    candidates = if pb.nterm > 0
        # A Cobb–Douglas root with the added terms at zero is a start, not yet a near-root: the
        # loose search from it can stop short, so each is also handed to the full search below.
        nested = subsample(explorer, collect(axes(explorer.S, 1)), 1:nx)
        nestedroots = nested === nothing ? Vector{Float64}[] :
                      [vcat(root, zeros(pb.nterm)) for root in nearroots(nested, pb.startcd, nf, nx)]
        found = explore!(Vector{Float64}[], Vector{Float64}[], explorer, vcat(multiples(pb.start, nf, nx), nestedroots), nf)
        vcat(found, nestedroots)
    else
        nearroots(explorer, pb.start, nf, nx)
    end
    for candidate in candidates
        fill!(mk.curvature, 0.0)
        Q, ok = search!(mk, candidate)
        (ok && Q <= ROOT * mk.scale) || continue
        any(r -> near(r, mk.β, 1e-6), f.roots) && continue
        push!(f.roots, copy(mk.β)); push!(f.responses, response(mk, nf))
    end
    isempty(f.roots) && return multistart!(mk, pb.start, explorer)     # no root: the lowest minimum found
    distance = [moments(mk.S * (r .- pb.start))[2] for r in f.roots]
    admissible = [all(>=(0), resp) for resp in f.responses]
    pool = any(admissible) ? findall(admissible) : collect(eachindex(f.roots))
    f.chosen = pool[argmin(distance[pool])]
    fill!(mk.curvature, 0.0)
    Q, ok = search!(mk, f.roots[f.chosen])
    copyto!(f.roots[f.chosen], mk.β)                # the root as reported, to the last digit
    return Q, ok
end

# Correlation of the innovation with each free input, at the point the buffers were last evaluated.
function response(mk::Markov, nfree::Int)
    e = mk.e
    return map(1:nfree) do j
        x = view(mk.S, :, j)
        μ = sum(x) / length(x)
        sum(e[i] * (x[i] - μ) for i in eachindex(e)) / sqrt(sum(abs2, e) * sum(v -> abs2(v - μ), x))
    end
end
