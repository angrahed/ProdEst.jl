# The dynamic panel estimator of Blundell and Bond (2000).
#
# The production function y = x'β + γ(t) + α + v + m with v = ρ·v(t-1) + e has the dynamic form
#   y = x'π₁ + x(t-1)'π₂ + π₃·y(t-1) + γ*(t) + α* + w,    π₁ = β,  π₂ = -ρβ,  π₃ = ρ.
# Step 1 estimates π by system GMM: the equation in first differences, instrumented by lagged
# levels, stacked on the equation in levels, instrumented by lagged differences. Step 2 imposes
# the restrictions on π by minimum distance. The computations of step 1 and its tests follow
# Stata's xtabond2 (Roodman, 2009a), so that the two agree to rounding error.

const FIRMBLOCK = 512       # firms whose moments are passed to BLAS at a time

"""
The stacked system of step 1. A firm-period with output and the inputs observed, in that period
and the one before, gives a row of the levels equations; when the period before has such a row
too, it also gives a row of the differenced equations. Rows are ordered by firm and period, the
differenced row of a period ahead of its levels row.

The regressors are the inputs, their lags and lagged output, held in `Xt` with one column for
each row, followed by the period effects and the constant, which are implied by `effect`,
`effectlag` and `level`. An instrument is zero in most rows, so the instruments are stored by
row: row `r` has the values `zval[k]` in the columns `zcol[k]`, for `k` in `zptr[r]:zptr[r+1]-1`.
"""
struct System
    spec::BB
    panel::Panel
    ninput::Int
    K::Int                          # regressors
    q::Int                          # instrument columns
    y::Vector{Float64}
    Xt::Matrix{Float64}
    level::Vector{Bool}
    firm::Vector{Int}
    effect::Vector{Int}             # the row's period effect, 0 for the base period
    effectlag::Vector{Int}          # the effect of the period before, for a differenced row
    before::Vector{Int}             # the differenced row of the period before, 0 when there is none
    samelevel::Vector{Int}          # for a differenced row, the levels row of the same period
    lastlevel::Vector{Int}          # and of the period before
    zptr::Vector{Int}
    zcol::Vector{Int}
    zval::Vector{Float64}
    levelgmm::Vector{Bool}          # instrument columns that hold lagged differences for the levels equations
    firstrow::Vector{Int}           # rows firstrow[g]:firstrow[g+1]-1 belong to the g-th firm with rows
    firms::Vector{Int}              # that firm's code in the panel
    names::Vector{String}
end

function System(spec::BB, @nospecialize(cols), output::Symbol, free::Vector{Symbol}, state::Vector{Symbol},
                id::Symbol, time::Symbol)
    inputs = vcat(free, state)
    isempty(inputs) && throw(ArgumentError("at least one input is required"))
    allunique(vcat(output, inputs)) || throw(ArgumentError("output, free and state must name different columns"))
    for name in (id, time)
        name in Tables.columnnames(cols) || throw(ArgumentError("the table has no column :$name"))
    end
    panel = Panel(Tables.getcolumn(cols, id), Tables.getcolumn(cols, time))
    V = reduce(hcat, [numeric(cols, v, panel) for v in vcat(inputs, output)])::Matrix{Float64}
    return System(spec, panel, V, length(free), String.(inputs), String(output), String(time))
end

# `V` holds the inputs, free ones first, and output in its last column, in panel order.
function System(spec::BB, panel::Panel, V::Matrix{Float64}, nfree::Int, inputs::Vector{String}, output::String,
                time::String)
    n, nx = length(panel), length(inputs)
    nv = nx + 1
    lag = panel.lag
    observed = [rowsfinite(V, p) for p in 1:n]
    inlevels = [observed[p] && lag[p] > 0 && observed[lag[p]] for p in 1:n]
    indiff = [inlevels[p] && inlevels[lag[p]] for p in 1:n]
    any(indiff) || throw(ArgumentError("no firm has output and the inputs in three consecutive periods"))

    # Periods count from 1; `at` finds a firm's row in a period, across any gaps in its history.
    origin = minimum(panel.time) - 1
    T = maximum(panel.time) - origin
    at = zeros(Int, T, panel.nfirms)
    haslevel, hasdiff = falses(T), falses(T)
    for p in 1:n
        t = panel.time[p] - origin
        at[t, panel.firm[p]] = p
        haslevel[t] |= inlevels[p]
        hasdiff[t] |= indiff[p]
    end
    # A dummy for each period of the levels equations but the first, which the constant covers.
    effectof = zeros(Int, T)
    ne = 0
    if spec.timeeffects
        for t in findall(haslevel)[2:end]
            effectof[t] = (ne += 1)
        end
    end
    m = 2nx + 1
    K = m + ne + 1

    # Instrument columns: the constant, the period effects, lagged levels for the differenced
    # equations, lagged differences for the levels equations.
    nearest = vcat(fill(spec.lag[2], nfree), fill(spec.lag[3], nx - nfree), spec.lag[1])
    deepest = spec.maxlag == 0 ? T - 1 : spec.maxlag
    q = 1 + ne
    dcol, lcol = zeros(Int, nv, T), zeros(Int, nv, T)
    for v in 1:nv
        if spec.collapse                        # a column for each lag
            nlags = min(deepest, T - 1) - nearest[v] + 1
            if nlags > 0
                dcol[v, :] .= q + 1
                q += nlags
            end
            lcol[v, :] .= (q += 1)
        else                                    # a column for each lag and period
            for t in 1:T
                nlags = min(deepest, t - 1) - nearest[v] + 1
                if hasdiff[t] && nlags > 0
                    dcol[v, t] = q + 1
                    q += nlags
                end
            end
            for t in 1:T
                haslevel[t] && t - nearest[v] >= 1 && (lcol[v, t] = (q += 1))
            end
        end
    end
    levelgmm = falses(q)
    levelgmm[filter(>(0), unique(lcol))] .= true

    nrows = count(inlevels) + count(indiff)
    y, Xt = Vector{Float64}(undef, nrows), Matrix{Float64}(undef, m, nrows)
    level, firm = Vector{Bool}(undef, nrows), Vector{Int}(undef, nrows)
    effect, effectlag, before, samelevel, lastlevel = (zeros(Int, nrows) for _ in 1:5)
    zptr, zcol, zval = [1], Int[], Float64[]
    sizehint!(zcol, 3 * nv * nrows); sizehint!(zval, 3 * nv * nrows)
    drow, lrow = zeros(Int, n), zeros(Int, n)
    r = 0
    @inbounds for p in 1:n
        inlevels[p] || continue
        l, f, t = lag[p], panel.firm[p], panel.time[p] - origin
        if indiff[p]
            r += 1
            drow[p] = r
            ll = lag[l]
            y[r] = V[p, nv] - V[l, nv]
            for j in 1:nx
                Xt[j, r] = V[p, j] - V[l, j]
                Xt[nx+j, r] = V[l, j] - V[ll, j]
            end
            Xt[m, r] = V[l, nv] - V[ll, nv]
            level[r], firm[r] = false, f
            effect[r], effectlag[r] = effectof[t], effectof[t-1]
            before[r], samelevel[r], lastlevel[r] = drow[l], r + 1, lrow[l]
            for v in 1:nv
                c = dcol[v, t]
                c > 0 || continue
                for L in nearest[v]:min(deepest, t - 1)     # the level L periods back
                    s = at[t-L, f]
                    (s > 0 && isfinite(V[s, v])) || continue
                    push!(zcol, c + L - nearest[v]); push!(zval, V[s, v])
                end
            end
            push!(zptr, length(zcol) + 1)
        end
        r += 1
        lrow[p] = r
        y[r] = V[p, nv]
        for j in 1:nx
            Xt[j, r] = V[p, j]
            Xt[nx+j, r] = V[l, j]
        end
        Xt[m, r] = V[l, nv]
        level[r], firm[r], effect[r] = true, f, effectof[t]
        push!(zcol, 1); push!(zval, 1.0)
        effect[r] > 0 && (push!(zcol, 1 + effect[r]); push!(zval, 1.0))
        for v in 1:nv
            c = lcol[v, t]
            (c > 0 && t - nearest[v] >= 1) || continue
            s = at[t-nearest[v]+1, f]                        # the difference nearest[v] - 1 periods back
            (s > 0 && lag[s] > 0 && isfinite(V[s, v]) && isfinite(V[lag[s], v])) || continue
            push!(zcol, c); push!(zval, V[s, v] - V[lag[s], v])
        end
        push!(zptr, length(zcol) + 1)
    end

    firms, firstrow = Int[], Int[]
    for r in 1:nrows
        (r == 1 || firm[r] != firm[r-1]) && (push!(firms, firm[r]); push!(firstrow, r))
    end
    push!(firstrow, nrows + 1)
    q >= K || throw(ArgumentError("the dynamic equation has $K coefficients and $q instruments"))

    periods = [string(time, " = ", t + origin) for t in 1:T if effectof[t] > 0]
    names = vcat(inputs, inputs .* "(t-1)", string(output, "(t-1)"), periods, "constant")
    return System(spec, panel, nx, K, q, y, Xt, level, firm, effect, effectlag, before, samelevel, lastlevel,
                  zptr, zcol, zval, levelgmm, firstrow, firms, names)
end

# Add w times row r of the regressors to column c of `out`.
@inline function addx!(out::AbstractVecOrMat{Float64}, c::Int, sys::System, r::Int, w::Float64)
    m = size(sys.Xt, 1)
    @inbounds begin
        for j in 1:m
            out[j, c] += w * sys.Xt[j, r]
        end
        e = sys.effect[r]
        e > 0 && (out[m+e, c] += w)
        if sys.level[r]
            out[sys.K, c] += w
        else
            l = sys.effectlag[r]
            l > 0 && (out[m+l, c] -= w)
        end
    end
    return out
end

"Residuals of every row at the coefficients `b`."
function residuals!(e::Vector{Float64}, sys::System, b::Vector{Float64})
    m = size(sys.Xt, 1)
    mul!(e, transpose(sys.Xt), view(b, 1:m))
    @inbounds for r in eachindex(e)
        fit = e[r]
        sys.effect[r] > 0 && (fit += b[m+sys.effect[r]])
        if sys.level[r]
            fit += b[sys.K]
        elseif sys.effectlag[r] > 0
            fit -= b[m+sys.effectlag[r]]
        end
        e[r] = sys.y[r] - fit
    end
    return e
end

# Add h·z(r)z(s)' to W.
@inline function addouter!(W::Matrix{Float64}, sys::System, r::Int, s::Int, h::Float64)
    zptr, zcol, zval = sys.zptr, sys.zcol, sys.zval
    @inbounds for a in zptr[s]:zptr[s+1]-1
        ca, va = zcol[a], h * zval[a]
        for b in zptr[r]:zptr[r+1]-1
            W[zcol[b], ca] += va * zval[b]
        end
    end
    return W
end

function addcross!(W::Matrix{Float64}, sys::System, r::Int, s::Int, h::Float64)
    addouter!(W, sys, r, s, h)
    return addouter!(W, sys, s, r, h)
end

"""
The sum over firms of `Z'HZ`, whose inverse weights the moments in the first step. `H` is the
covariance matrix that the errors of a firm's rows would have if the errors in levels were
uncorrelated with a common variance; see `weights` in [`BB`](@ref).
"""
function initialweights(sys::System, counts)
    W = zeros(sys.q, sys.q)
    kind = sys.spec.weights
    for r in eachindex(sys.y)
        c = weight(counts, sys.firm[r])
        c == 0 && continue
        if sys.level[r] || kind === :identity
            addouter!(W, sys, r, r, c)
            continue
        end
        addouter!(W, sys, r, r, 2c)
        sys.before[r] > 0 && addcross!(W, sys, r, sys.before[r], -c)
        if kind === :joint          # a differenced error is the levels error less the one before
            addcross!(W, sys, r, sys.samelevel[r], c)
            sys.lastlevel[r] > 0 && addcross!(W, sys, r, sys.lastlevel[r], -c)
        end
    end
    return W
end

"`X'Z` and `Z'y`."
function crossproducts(sys::System, counts)
    XZ, Zy = zeros(sys.K, sys.q), zeros(sys.q)
    @inbounds for r in eachindex(sys.y)
        c = weight(counts, sys.firm[r])
        c == 0 && continue
        for a in sys.zptr[r]:sys.zptr[r+1]-1
            col, w = sys.zcol[a], c * sys.zval[a]
            Zy[col] += w * sys.y[r]
            addx!(XZ, col, sys, r, w)
        end
    end
    return XZ, Zy
end

"The sum over firms of `ss'`, with `s = Z'e` the firm's moments: their variance, clustered by firm."
function momentcov(sys::System, e::Vector{Float64}, counts)
    q = sys.q
    S, B = zeros(q, q), zeros(q, FIRMBLOCK)
    k = 0
    @inbounds for g in eachindex(sys.firms)
        c = weight(counts, sys.firms[g])
        c == 0 && continue
        k += 1
        w = sqrt(c)
        for r in sys.firstrow[g]:sys.firstrow[g+1]-1, a in sys.zptr[r]:sys.zptr[r+1]-1
            B[sys.zcol[a], k] += w * sys.zval[a] * e[r]
        end
        if k == FIRMBLOCK
            BLAS.syrk!('U', 'N', 1.0, B, 1.0, S)
            fill!(B, 0.0)
            k = 0
        end
    end
    k > 0 && BLAS.syrk!('U', 'N', 1.0, view(B, :, 1:k), 1.0, S)
    return Matrix(Symmetric(S, :U))
end

"""
The transpose of the sum over firms of `(s'a)Z'X + s(a'Z'X)`, with `s = Z'e` the firm's moments.
It is the derivative of the second step's weight matrix in the first step's coefficients, applied
to `a`, which the correction of Windmeijer (2005) needs.
"""
function weightderivative(sys::System, e::Vector{Float64}, a::Vector{Float64}, counts)
    D, v = zeros(sys.K, sys.q), zeros(sys.K)
    zptr, zcol, zval = sys.zptr, sys.zcol, sys.zval
    @inbounds for g in eachindex(sys.firms)
        c = weight(counts, sys.firms[g])
        c == 0 && continue
        rows = sys.firstrow[g]:sys.firstrow[g+1]-1
        fill!(v, 0.0)
        α = 0.0
        for r in rows
            ζ = 0.0
            for k in zptr[r]:zptr[r+1]-1
                ζ += zval[k] * a[zcol[k]]
            end
            α += e[r] * ζ
            addx!(v, 1, sys, r, ζ)
        end
        for r in rows, k in zptr[r]:zptr[r+1]-1
            col = zcol[k]
            addx!(D, col, sys, r, c * α * zval[k])
            w = c * e[r] * zval[k]
            for j in eachindex(v)
                D[j, col] += w * v[j]
            end
        end
    end
    return D
end

# The inverse of a positive definite matrix, or `nothing` when a column depends on the others.
function fullinverse(G::Matrix{Float64})
    d = zeros(size(G, 1))
    psdfactor!(Matrix(Symmetric(G)), d).rank == size(G, 1) || return nothing
    return psdinverse(G)
end

symmetric(A::Matrix{Float64}) = (A .+ A') ./ 2

"""
    fitsystem(sys, counts; tests = false)

Step 1: the coefficients of the dynamic equation and their variance, clustered by firm. `counts`
gives each firm's weight (`nothing` for the sample itself). With `tests` the result also carries
the specification tests. Returns `nothing` when the instruments do not identify the equation.
"""
function fitsystem(sys::System, counts::Union{Nothing,Vector{Float64}}; tests::Bool = false)
    K, twostep = sys.K, sys.spec.twostep
    XZ, Zy = crossproducts(sys, counts)
    A1 = psdinverse(initialweights(sys, counts))
    XZA1 = XZ * A1
    V1 = fullinverse(XZA1 * XZ')
    V1 === nothing && return nothing
    P1 = V1 * XZA1
    b1 = P1 * Zy
    e1 = residuals!(similar(sys.y), sys, b1)
    S = momentcov(sys, e1, counts)
    V1r = symmetric(P1 * S * P1')
    twostep || tests || return (; b = b1, V = V1r)

    # The second step weights the moments by the inverse of their variance at the first step's
    # residuals. Its criterion is Hansen's test, whichever step is reported.
    A2 = psdinverse(S)
    XZA2 = XZ * A2
    V2 = fullinverse(XZA2 * XZ')
    V2 === nothing && twostep && return nothing
    b, V, e, P = b1, V1r, e1, P1
    scoremap = P1                           # times a firm's moments at e1: its part of the estimate
    hansen = NaN
    if V2 !== nothing
        P2 = V2 * XZA2
        b2 = P2 * Zy
        a = A2 * (Zy .- XZ' * b2)
        hansen = dot(Zy .- XZ' * b2, a)
        if twostep
            D = P2 * weightderivative(sys, e1, a, counts)'
            b, V, P = b2, symmetric(V2 .+ D * V2 .+ V2 * D' .+ D * V1r * D'), P2
            scoremap = P2 .+ D * P1         # Windmeijer's variance is that of these contributions
            e = residuals!(similar(sys.y), sys, b2)
        end
    end
    tests || return (; b, V)

    # Sargan's test is the first step's criterion over the error variance; a collinear
    # instrument does not count towards the degrees of freedom.
    rank = count(!iszero, diag(A1))
    df = rank - K
    Ze1 = Zy .- XZ' * b1
    scored = sys.spec.weights === :identity ? sys.level : .!sys.level
    σ² = sum(abs2, view(e1, scored)) / (sys.spec.weights === :identity ? 1 : 2) / count(scored)
    sargan = dot(Ze1, A1 * Ze1) / σ²
    # The lagged differences in the levels equations: Hansen's test less the same test without them.
    levels = (; statistic = NaN, df = 0, p = NaN)
    keep = .!sys.levelgmm
    others = count(i -> keep[i] && A1[i, i] != 0, 1:sys.q)
    if K <= others < rank && isfinite(hansen)
        Ap = psdinverse(S[keep, keep])
        XZp, Zyp = XZ[:, keep], Zy[keep]
        Vp = fullinverse(XZp * Ap * XZp')
        if Vp !== nothing
            Zep = Zyp .- XZp' * (Vp * (XZp * (Ap * Zyp)))
            statistic = hansen - dot(Zep, Ap * Zep)
            levels = (; statistic, df = rank - others, p = chisqccdf(rank - others, max(statistic, 0.0)))
        end
    end
    m1, m2 = serialcorrelation(sys, e, V, P, 1), serialcorrelation(sys, e, V, P, 2)
    return (; b, V, rank, m1, m2, levels, scoremap, e1,
              hansen = (; statistic = hansen, df, p = df > 0 ? chisqccdf(df, hansen) : NaN),
              sargan = (; statistic = sargan, df, p = df > 0 ? chisqccdf(df, sargan) : NaN))
end

"""
    influence(sys, e, P)

Each firm's first-order contribution to the coefficients that `P` maps the moments into, one row
per firm of the panel: `P` times the firm's moments `Z'e`. The sum of their outer products is the
variance clustered by firm.
"""
function influence(sys::System, e::Vector{Float64}, P::AbstractMatrix{Float64})
    Ψ = zeros(sys.panel.nfirms, size(P, 1))
    @inbounds for g in eachindex(sys.firms)
        firm = sys.firms[g]
        for r in sys.firstrow[g]:sys.firstrow[g+1]-1, a in sys.zptr[r]:sys.zptr[r+1]-1
            w, col = sys.zval[a] * e[r], sys.zcol[a]
            for j in axes(P, 1)
                Ψ[firm, j] += w * P[j, col]
            end
        end
    end
    return Ψ
end

"""
The test of Arellano and Bond (1991) for serial correlation of order `order` in the differenced
residuals, asymptotically standard normal when there is none. `P` maps the moments into the
coefficients, and corrects the statistic for their estimation.
"""
function serialcorrelation(sys::System, e::Vector{Float64}, V::Matrix{Float64}, P::Matrix{Float64}, order::Int)
    total, squares = 0.0, 0.0
    Zd, Xl = zeros(sys.q), zeros(sys.K)
    @inbounds for g in eachindex(sys.firms)
        rows = sys.firstrow[g]:sys.firstrow[g+1]-1
        d = 0.0                             # the firm's sum of residual times lagged residual
        for r in rows
            sys.level[r] && continue
            s = r
            for _ in 1:order
                s = s > 0 ? sys.before[s] : 0
            end
            s > 0 || continue
            d += e[r] * e[s]
            addx!(Xl, 1, sys, r, e[s])
        end
        total += d
        squares += d^2
        d == 0 && continue
        for r in rows, k in sys.zptr[r]:sys.zptr[r+1]-1
            Zd[sys.zcol[k]] += d * sys.zval[k] * e[r]
        end
    end
    variance = squares - 2 * dot(Xl, P * Zd) + dot(Xl, V, Xl)
    statistic = variance > 0 ? total / sqrt(variance) : NaN
    return (; statistic, p = 2 * normccdf(abs(statistic)))
end

"""
The minimum-distance problem of step 2: the coefficients `π` of the dynamic equation on the `n`
inputs, their lags and lagged output, the weight `W` (the inverse of their variance), and the
buffers in which the criterion is evaluated.
"""
struct CommonFactor
    π::Vector{Float64}
    W::Matrix{Float64}
    n::Int
    d::Vector{Float64}              # π - g(θ)
    Wd::Vector{Float64}
    A::Matrix{Float64}              # normal equations of β given ρ
    θ::Vector{Float64}
end

CommonFactor(π::Vector{Float64}, W::Matrix{Float64}, n::Int) =
    CommonFactor(π, W, n, zeros(2n + 1), zeros(2n + 1), zeros(n, n), zeros(n + 1))

# The criterion (π - g(θ))'W(π - g(θ)) with g(β, ρ) = (β, -ρβ, ρ). It leaves W(π - g) in `c.Wd`.
function distance!(c::CommonFactor, θ::AbstractVector{Float64})
    n, π, d = c.n, c.π, c.d
    ρ = θ[n+1]
    @inbounds for j in 1:n
        d[j] = π[j] - θ[j]
        d[n+j] = π[n+j] + ρ * θ[j]
    end
    d[2n+1] = π[2n+1] - ρ
    mul!(c.Wd, c.W, d)
    return dot(d, c.Wd)
end

# The β that minimises the criterion at ρ, written with ρ into `θ`. g is linear in β, with the
# derivative D = (I, -ρI, 0), so β solves the normal equations D'WD β = D'W (π - (0, 0, ρ)).
function given!(θ::Vector{Float64}, c::CommonFactor, ρ::Float64)
    n, π, W, A = c.n, c.π, c.W, c.A
    @inbounds for j in 1:n
        b = (W[j, 2n+1] - ρ * W[n+j, 2n+1]) * (π[2n+1] - ρ)
        for k in 1:2n
            b += (W[j, k] - ρ * W[n+j, k]) * π[k]
        end
        θ[j] = b
        for i in 1:n
            A[i, j] = W[i, j] - ρ * (W[i, n+j] + W[n+i, j]) + ρ^2 * W[n+i, n+j]
        end
    end
    ldiv!(lu!(A), view(θ, 1:n))
    θ[n+1] = ρ
    return θ
end

# The criterion at ρ, with β at its best.
profile!(c::CommonFactor, ρ::Float64) = distance!(c, given!(c.θ, c, ρ))

# The ρ at which the profile is lowest between a and b, by golden-section search.
function golden(c::CommonFactor, a::Float64, b::Float64)
    φ = (sqrt(5) - 1) / 2
    lo, hi = b - φ * (b - a), a + φ * (b - a)
    flo, fhi = profile!(c, lo), profile!(c, hi)
    while b - a > 1e-10
        if flo < fhi
            b, hi, fhi = hi, lo, flo
            lo = b - φ * (b - a)
            flo = profile!(c, lo)
        else
            a, lo, flo = lo, hi, fhi
            hi = a + φ * (b - a)
            fhi = profile!(c, hi)
        end
    end
    return (a + b) / 2
end

# Newton's method in (β, ρ) from `θ`, which it overwrites; steps are kept unless they raise the
# criterion. Returns the criterion reached.
function newton!(θ::Vector{Float64}, c::CommonFactor)
    n, W = c.n, c.W
    Q = distance!(c, θ)
    trial = similar(θ)
    for _ in 1:20
        G = restrictionjacobian(θ, n)
        distance!(c, θ)
        u = c.Wd                                # W(π - g(θ))
        H = G' * W * G                          # half the Hessian: the Gauss–Newton term,
        for j in 1:n                            # and the curvature of g, which is in ρ·β alone
            H[j, n+1] += u[n+j]
            H[n+1, j] += u[n+j]
        end
        isposdef(Symmetric(H)) || break
        step = Symmetric(H) \ (G' * u)
        @. trial = θ + step
        Qtrial = distance!(c, trial)
        Qtrial <= Q + 1e-12 * (1 + Q) || break  # rounding can raise it by this much at the minimum
        copyto!(θ, trial)
        Q = Qtrial
        maximum(abs, step) <= 1e-13 * (1 + maximum(abs, θ)) && break
    end
    return Q
end

"""
    mindistance(π, Ω, n) -> (θ, V, Q, converged)

Step 2. `π` holds the coefficients on the `n` inputs, on their lags and on lagged output, and `Ω`
their variance. Under the common factor restrictions π = g(β, ρ) = (β, -ρβ, ρ). The estimate
θ = (β, ρ) minimises `Q = (π - g)'Ω⁻¹(π - g)`, its variance is `(G'Ω⁻¹G)⁻¹` with `G` the
derivative of `g`, and `Q` is a test of the `n` restrictions, chi-squared when they hold.
`converged` is false when `Ω` has no inverse.

Given ρ the best β is a least-squares fit, which leaves a criterion in ρ alone. It can have more
than one minimum, so it is evaluated on a grid of ρ from -1.2 to 1.2. Each minimum on the grid is
bracketed by its neighbours and located by golden-section search, then polished by Newton's
method in (β, ρ); the lowest is the estimate.
"""
function mindistance(π::Vector{Float64}, Ω::Matrix{Float64}, n::Int)
    W = fullinverse(Ω)
    W === nothing && return fill(NaN, n + 1), fill(NaN, n + 1, n + 1), NaN, false
    c = CommonFactor(π, W, n)
    grid = range(-1.2, 1.2; length = 241)
    values = [profile!(c, ρ) for ρ in grid]
    best, Qbest, θ = fill(NaN, n + 1), Inf, zeros(n + 1)
    for i in eachindex(grid)
        (i == 1 || values[i] <= values[i-1]) && (i == lastindex(grid) || values[i] <= values[i+1]) || continue
        lo = i == 1 ? grid[1] - 2 : grid[i-1]       # a minimum at an end of the grid may lie beyond it
        hi = i == lastindex(grid) ? grid[end] + 2 : grid[i+1]
        Q = newton!(given!(θ, c, golden(c, lo, hi)), c)
        Q < Qbest && (copyto!(best, θ); Qbest = Q)
    end
    G = restrictionjacobian(best, n)
    return best, Matrix(inv(Symmetric(G' * W * G))), Qbest, true
end

# The derivative of g(β, ρ) = (β, -ρβ, ρ) in θ = (β, ρ).
function restrictionjacobian(θ::Vector{Float64}, n::Int)
    G = zeros(2n + 1, n + 1)
    for j in 1:n
        G[j, j] = 1.0
        G[n+j, j] = -θ[n+1]
        G[n+j, n+1] = -θ[j]
    end
    G[2n+1, n+1] = 1.0
    return G
end

"""
    influence(sys, fit, θ, V)

Each firm's contribution to (β, ρ): its contribution to the coefficients of the dynamic equation
that enter step 2, carried through the minimum-distance step, which to first order is the linear
map `V G'Ω⁻¹`.
"""
function influence(sys::System, fit, θ::Vector{Float64}, V::Matrix{Float64})
    k = 2sys.ninput + 1
    G = restrictionjacobian(θ, sys.ninput)
    H = V * G' * fullinverse(fit.V[1:k, 1:k])
    return influence(sys, fit.e1, view(fit.scoremap, 1:k, :)) * H'
end

# Step 2 for one fit of step 1.
restrict(sys::System, fit) = mindistance(fit.b[1:2sys.ninput+1], fit.V[1:2sys.ninput+1, 1:2sys.ninput+1], sys.ninput)

# One bootstrap replication: both steps, with the firms weighted by `counts`.
function replicate!(out::AbstractVector{Float64}, sys::System, counts::Vector{Float64})
    fit = fitsystem(sys, counts)
    fit === nothing && return false
    θ, _, _, converged = restrict(sys, fit)
    converged && (out .= θ)
    return converged
end

# Output less the contribution of the inputs, in the order of the input rows.
function series(sys::System, @nospecialize(cols), output::Symbol, inputs::Vector{Symbol}, β::AbstractVector{Float64})
    panel = sys.panel
    r = numeric(cols, output, panel)
    for (j, v) in enumerate(inputs)
        r .-= β[j] .* numeric(cols, v, panel)
    end
    out = fill(NaN, panel.ninput)
    out[panel.rows] .= r
    return out
end
