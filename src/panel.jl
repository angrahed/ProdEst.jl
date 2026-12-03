# The rows of the table in firm-period order, and the link from each row to the previous period.

"""
    Panel(id, time)

Rows ordered by firm and period. `rows[p]` is the input row at panel position `p`, and `lag[p]`
the position of the same firm one period earlier (0 when that period is absent). Rows with a
missing firm or period are left out.

Firms are numbered in the order of their identifiers, so the panel, and every result computed
from it, is the same whatever the order of the input rows. Identifiers that cannot be sorted are
numbered in order of first appearance.
"""
struct Panel
    rows::Vector{Int}
    firm::Vector{Int}       # firm codes 1:nfirms, in the order of the firms' identifiers
    time::Vector{Int}
    lag::Vector{Int}
    nfirms::Int
    ninput::Int
end

period(t::Integer) = Int(t)
function period(t::Real)
    isinteger(t) || throw(ArgumentError("the time variable must take integer values, found $t"))
    return Int(t)
end
period(t) = throw(ArgumentError("the time variable must be numeric, found a value of type $(typeof(t))"))

absent(x) = ismissing(x) || (x isa AbstractFloat && isnan(x))

function encode!(codes::Vector{Int}, periods::Vector{Int}, id::AbstractVector{T}, time::AbstractVector) where {T}
    seen = Dict{nonmissingtype(T),Int}()
    @inbounds for i in eachindex(codes)
        (absent(id[i]) || absent(time[i])) && continue
        codes[i] = get!(seen, id[i], length(seen) + 1)
        periods[i] = period(time[i])
    end
    renumber!(codes, seen)
    return length(seen)
end

# Codes handed out in order of first appearance depend on the order of the rows, and so would
# everything that goes through the firms in turn: which firms a bootstrap seed draws, and which
# an exploratory search samples. Renumber the firms in the order of their identifiers.
function renumber!(codes::Vector{Int}, seen::Dict)
    ids = collect(keys(seen))
    order = try
        sortperm(ids)
    catch                                   # identifiers of mixed or unordered types stay as they are
        return codes
    end
    rank = Vector{Int}(undef, length(ids))
    for (k, j) in enumerate(order)
        rank[seen[ids[j]]] = k
    end
    @inbounds for i in eachindex(codes)
        codes[i] > 0 && (codes[i] = rank[codes[i]])
    end
    return codes
end

# A firm's weight in a fit: the number of times a bootstrap replication drew it, or one in the sample itself.
weight(::Nothing, firm::Int) = 1.0
weight(counts::Vector{Float64}, firm::Int) = @inbounds counts[firm]

function Panel(id::AbstractVector, time::AbstractVector)
    n = length(id)
    length(time) == n || throw(DimensionMismatch("id and time differ in length"))
    codes = zeros(Int, n)
    periods = zeros(Int, n)
    nfirms = encode!(codes, periods, id, time)
    rows = findall(!iszero, codes)
    isempty(rows) && throw(ArgumentError("no row has both a firm and a period"))
    first, last = extrema(view(periods, rows))
    span = last - first + 1
    order = sortperm([(codes[i] - 1) * span + (periods[i] - first) for i in rows])
    rows = rows[order]
    firm = codes[rows]
    t = periods[rows]
    lag = zeros(Int, length(rows))
    @inbounds for p in 2:length(rows)
        firm[p] == firm[p-1] || continue
        if t[p] == t[p-1]
            throw(ArgumentError("firm $(id[rows[p]]) has more than one row in period $(t[p])"))
        elseif t[p] == t[p-1] + 1
            lag[p] = p - 1
        end
    end
    return Panel(rows, firm, t, lag, nfirms, n)
end

Base.length(p::Panel) = length(p.rows)

# A column as Float64 in panel order; missing and non-finite values (the log of zero) become NaN.
function numeric(@nospecialize(cols), name::Symbol, panel::Panel)
    name in Tables.columnnames(cols) || throw(ArgumentError("the table has no column :$name"))
    v = Tables.getcolumn(cols, name)
    nonmissingtype(eltype(v)) <: Real ||
        throw(ArgumentError("column :$name must be numeric, found eltype $(eltype(v))"))
    return tofloat(v, panel.rows)
end

function tofloat(v::AbstractVector, rows::Vector{Int})
    out = Vector{Float64}(undef, length(rows))
    @inbounds for (p, i) in enumerate(rows)
        x = v[i]
        out[p] = ismissing(x) ? NaN : (isfinite(x) ? Float64(x) : NaN)
    end
    return out
end

symbols(x::Symbol) = [x]
symbols(x::AbstractString) = [Symbol(x)]
symbols(::Nothing) = Symbol[]
symbols(x) = Symbol[Symbol(s) for s in x]
