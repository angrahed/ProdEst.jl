# Polynomial series: the control function in (states, proxy), and the Markov function g(P, h).

"""
    monomials(nvars, degree)

Exponents of every monomial of total degree 1 to `degree` in `nvars` variables, by degree.
"""
function monomials(nvars::Int, degree::Int)
    terms = Vector{Vector{Int}}()
    level = [zeros(Int, nvars)]
    for _ in 1:degree
        next = Vector{Vector{Int}}()
        for e in level
            last = something(findlast(!iszero, e), 1)
            for j in last:nvars             # non-decreasing variable index: each monomial once
                t = copy(e)
                t[j] += 1
                push!(next, t)
            end
        end
        append!(terms, next)
        level = next
    end
    return terms
end

"""
    polynomial!(M, offset, Z, terms)

Fill columns `offset+1:offset+length(terms)` of `M` with the monomials `terms` of the columns of
`Z`. Each term is the product of an earlier one and a single variable.
"""
function polynomial!(M::Matrix{Float64}, offset::Int, Z::Matrix{Float64}, terms::Vector{Vector{Int}})
    column = Dict{Vector{Int},Int}()
    for (k, e) in enumerate(terms)
        j = findlast(!iszero, e)
        parent = copy(e)
        parent[j] -= 1
        dest = view(M, :, offset + k)
        if iszero(parent)
            copyto!(dest, view(Z, :, j))
        else
            dest .= view(M, :, column[parent]) .* view(Z, :, j)
        end
        column[e] = offset + k
    end
    return M
end

function termname(e::Vector{Int}, names::Vector{String})
    parts = String[]
    for (j, p) in enumerate(e)
        p == 0 && continue
        push!(parts, p == 1 ? names[j] : string(names[j], "^", p))
    end
    return join(parts, "*")
end

"""
    MarkovBasis(degree, attrition)

The series for expected productivity: monomials `P^a h^b` with `a + b ≤ degree` when the
propensity `P` enters, powers of `h` alone otherwise. The constant comes first.
"""
struct MarkovBasis
    a::Vector{Int}
    b::Vector{Int}
    degree::Int
end

function MarkovBasis(degree::Int, attrition::Bool)
    a, b = Int[], Int[]
    for total in 0:degree, pa in (attrition ? (0:total) : (0:0))
        push!(a, pa)
        push!(b, total - pa)
    end
    return MarkovBasis(a, b, degree)
end

Base.length(m::MarkovBasis) = length(m.a)

# Powers 0:degree of a vector, one per column.
function powers!(P::Matrix{Float64}, x::AbstractVector{Float64})
    n = length(x)
    @inbounds for i in 1:n
        P[i, 1] = 1.0
    end
    @inbounds for k in 2:size(P, 2), i in 1:n
        P[i, k] = P[i, k-1] * x[i]
    end
    return P
end
